# Distilling a classifier’s predictions into one network

Geoffrey Hinton, Oriol Vinyals and Jeff Dean, *Distilling the Knowledge in a Neural Network*, arXiv:1503.02531v1, 9 March 2015. Sources checked 12 November 2026.

## Conclusion and scope

A teacher can tell a student which *other* classes an example resembles. For a classifier that must run alone, train it to match the teacher’s distribution across the whole class list. Raising the temperature makes small probabilities easier to learn from. At deployment the student returns to its ordinary temperature and needs only its own weights. In the paper’s speech experiment, one student recovered 1.9 of the ten-model ensemble’s 2.2 percentage points of improvement in frame accuracy. Both displayed a word error rate of 10.7%. The cost of building and querying the teacher still belongs to training. [Paper, §§2 and 4](https://arxiv.org/pdf/1503.02531v1)

The paper also trains a general classifier and many specialists for frequently confused image classes. It routes an image to relevant specialists and reconciles their predictions on each request. That ensemble improved overall top-one accuracy from 25.0% to 26.1%. The authors explicitly left transferring those specialists into one network for future work. Use the first method for single-model deployment and the second when serving several networks and solving a small optimization problem per input is affordable. [Paper, §§5–8](https://arxiv.org/pdf/1503.02531v1)

## How the method developed

- **Transfer the function.** Buciluă, Caruana and Niculescu-Mizil used an ensemble to label additional inputs, including synthetic examples, and trained a compact predictor on the resulting outputs. Access to inputs resembling those seen in use matters because they determine where the student observes the teacher. Ba and Caruana later trained a shallow network to regress a deep teacher’s raw class scores, called logits, with squared error. That objective can penalize a common shift of all scores for one input even when it leaves every class probability unchanged. [Buciluă et al., §§2–3](https://www.cs.cornell.edu/~caruana/compression.kdd06.pdf) · [Ba and Caruana, §2.2, Eq. 1](https://papers.nips.cc/paper/5484-do-deep-nets-really-need-to-be-deep.pdf)
- **Choose the softness and keep the label.** Li et al. trained a smaller acoustic model from the output distribution of a larger one, including on unlabeled speech. Hinton et al. use the same adjustable temperature in both models during transfer, combine soft and hard supervision at different temperatures, and derive the connection to centered logit regression. Model compression, ensembles, softmax and cross-entropy predate this combination. Teacher and student need matching input examples and class meanings. Their internal layers and widths can differ. [Li et al., §§3.1 and 4.1](https://www.isca-archive.org/interspeech_2014/li14h_interspeech.pdf) · [Paper, §§1–2.1 and 4.1](https://arxiv.org/pdf/1503.02531v1)
- **Make specialist training independent.** A classical mixture of experts learns a gate and experts together. Here a trained generalist first identifies likely confusions. Fixed class groups then determine each specialist’s training set. At inference the generalist activates specialists by class membership, and a probability-matching objective combines their answers. The implementation below groups discovery with training because discovery must carry class identities into the output head and the sampler. [Jacobs et al., §§1–2](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf) · [Paper, §§5.2–5.4 and 7](https://arxiv.org/pdf/1503.02531v1)
- **A later comparison.** Furlanello et al. trained a fresh student with the same architecture as its teacher and also tested perturbations to the teacher targets. Their non-argmax permutation keeps the largest probability and scrambles the identities of alternatives. This is a way to test how much the specific alternatives matter in a new setting. Their results do not isolate the cause of the 2015 results. [Born Again Neural Networks, §§2–3 and Fig. 2](https://proceedings.mlr.press/v80/furlanello18a/furlanello18a.pdf)

## Teach one network with a distribution over classes

Let $C$ be the number of mutually exclusive classes. A teacher emits a logit vector $v$ and a student emits $z$ for the same input. Softmax at temperature $T>0$ converts a score into a class probability,

$$
p_i(T)=\frac{\exp(v_i/T)}{\sum_{j=1}^C \exp(v_j/T)},\qquad
q_i(T)=\frac{\exp(z_i/T)}{\sum_{j=1}^C \exp(z_j/T)}.
$$

Fix the teacher after its own training. For an ensemble, apply each teacher’s class permutation into a shared ordering. An arithmetic mean averages its members’ softened probabilities. A normalized geometric mean averages their log probabilities and normalizes the result. With a common temperature and equal weights, the latter equals softmax of the mean logits divided by temperature. Averaging ordinary probabilities first and then softening the result generally differs from softening each teacher first for the arithmetic mean. Section 1 allows both means. The speech experiment says it averaged predictions but does not publish the detailed construction order. [Paper, §§1–2 and 4.1](https://arxiv.org/pdf/1503.02531v1)

For a batch of $B>0$ rows, let $I$ be its labeled rows, $s,h\ge0$ the soft and hard weights, $e_y$ the one-hot target and $H(a,b)=-\sum_i a_i\log b_i$. This reconstruction uses a separate mean per observed target type. If $I$ is empty, omit the hard term. The paper specifies two losses and permits partial labels but leaves the mixed-batch denominator open.

$$
L=\frac{sT^2}{B}\sum_{b=1}^{B} H(p_b(T),q_b(T))
  +\frac{h}{|I|}\sum_{b\in I}H(e_{y_b},q_b(1)).
$$

The exact soft gradient per example before weighting is $(q_i(T)-p_i(T))/T$. If $T$ is large relative to the centered logits of both networks, softmax is nearly uniform. For a single teacher, the gradient then approaches $[(z_i-\bar z)-(v_i-\bar v)]/(CT^2)$ to first order in the probabilities. Multiplying by $T^2$ roughly preserves the balance with the hard loss as $T$ changes. It does not make gradients invariant at every temperature. The limiting scaled gradient matches squared error of **separately centered logits**, with a mean over classes and the conventional factor of one half. Adding five to every student logit gives the same soft probabilities and zero matching gradient when its starting logits equal the teacher’s. Raw logit regression would push all five-unit offsets back down. A very high temperature can give scarcely supported tail scores undue influence for a small student. [Paper, Eqs. 1–4 and §3](https://arxiv.org/pdf/1503.02531v1)

**Algorithm inputs.** All logits are finite. Stable log-softmax, log-sum-exp, gradients and matrix products are standard primitives. Each teacher has a bijection `slot[c]` from canonical class identifier to its output column. The student already uses canonical order. Inputs to all models describe the same row and realized view. The student training and evaluation modes belong to its architecture. An optimizer step stages parameter, optimizer and mutable model state together and commits only a finite result. An aborted step restores the preceding state and reports failure. Inference breaks ties by lowest canonical class identifier.

```text
teacher_target(x, teachers, T, mode):
    require len(teachers) >= 1, T > 0, mode in {arithmetic, geometric}
    for each teacher m in immutable checkpoint order:
        u = teacher[m].eval_logits(x)                 # no gradient or state updates
        log_p[m, :] = log_softmax([u[slot[m,c]] / T for c in 0..C-1])
    if mode == arithmetic:
        target[c] = exp(logsumexp(log_p[:,c]) - log(len(teachers))) for each c
    else:
        target = softmax(mean(log_p, axis=teachers))
    return stop_gradient(target)

train_student(student, teachers, batches, T, mode, s, h, optimizer):
    require s >= 0, h >= 0 and s + h > 0
    for batch in batches:                           # finite training schedule
        B = len(batch)
        I = indices with an observed class label
        if B == 0 or (s == 0 and len(I) == 0): continue
        begin staged training step
        z = student.train_logits(batch.views)       # [B,C], one shared forward
        loss = 0
        if s > 0:
            for b in 0..B-1:
                p = teacher_target(batch.views[b], teachers, T, mode)
                loss -= s*T*T * dot(p, log_softmax(z[b,:]/T)) / B
        if h > 0 and len(I) > 0:
            for b in I:
                loss -= h * log_softmax(z[b,:])[batch.label[b]] / len(I)
        g = gradient(loss, student.trainable_parameters)
        stage optimizer.step(student, g)
        if staged outputs, loss, gradients or updated state are nonfinite:
            discard step and return failure
        commit staged state
    return student

trained = train_student(student, teachers, batches, T, mode, s, h, optimizer)
if training succeeded:
    z = trained.eval_logits(new_batch)
    probability = softmax(z, axis=classes)          # T = 1
    return probability, rowwise_argmax(probability, tie=lowest_id)
```

A hand calculation shows where the choice of mean reaches the optimizer. Suppose aligned teacher probabilities at $T=2$ for one row are $(0.9,0.1)$ and $(0.5,0.5)$. Arithmetic pooling gives $(0.7,0.3)$, geometric pooling $(0.75,0.25)$. A student with zero logits gives $(0.5,0.5)$ at both temperatures. With $s=1$, the scaled soft gradients for its first logit are $-0.4$ and $-0.5$. A label for the second class and $h=0.5$ add $0.25$ in each case. A unit gradient-descent step on those logits increases the first logit by $0.15$ or $0.25$ respectively. On a second, unlabeled row the hard loss never indexes a missing label. If a class disappears from the *inputs* used for transfer, keep its output column. Its soft mass on other examples still contributes to the gradient. If the teacher never exposes that column or predicts only class identifiers, this information cannot be recovered from those outputs.

To match the objective on a larger logical batch, sum the soft losses and labeled losses separately across workers or microbatches, use the **global** row and label counts, and update once. Averaging local hard means over workers with unequal label counts changes the result. Exact equivalence of the model forward also requires batch-independent features or synchronized statistics and matched stochastic views. A cache of targets must bind each row to its realized input, teacher snapshot, class order, pooling and temperature. A cached arithmetic mixture at one temperature generally cannot recover the mixture at another. Checkpoint the student, optimizer, schedule, sampler position and random state for a repeatable restart.

## Train specialists on classes the generalist confuses

The generalist predicts all $C$ classes. Its average and covariance over **predicted probabilities** describe which class scores vary together without using a ground-truth confusion matrix. The paper applies online $k$-means to columns of this covariance, yet reports overlapping groups of 300 classes. It does not give the rule turning clusters into overlapping fixed-size groups. The portable completion below selects the nearest class columns for each center. A class can therefore belong to several groups. It also specifies a compact affine dustbin initialization, a detail missing from the paper. A dustbin is one output representing *every class outside* its specialist’s group. [Paper, §§5.2–5.5 and Table 2](https://arxiv.org/pdf/1503.02531v1)

**Algorithm inputs.** A frozen generalist has feature extractor $F$ and final affine classifier $Wh+b$. Discovery views need no labels. The training records below each have one class identifier. $M$ is the number of centers, $R$ is the size of each group, and the update and discovery pass counts are positive integers. Each specialist uses plain stochastic gradient descent at the supplied positive rate, with no momentum or weight decay in this reconstruction. Sampling is uniform with replacement within each stratum. A fixed random seed and class order make the reconstruction reproducible. A specialist owns its copied parameters and training state.

```text
build_specialists(generalist, discovery_views, records, M, R, passes, steps, B, rate):
    require C >= 2, 1 <= M <= C, 1 <= R < C, len(discovery_views) >= 2
    require even B >= 2, passes >= 1, steps >= 1, finite(rate), rate > 0
    for n, view in enumerate(discovery_views):
        P[n,:] = softmax(generalist.eval_logits(view))
    D = P - mean(P, axis=rows)
    V = transpose(D) @ D / (number_of_rows(P)-1)     # class c has descriptor V[:,c]
    choose M distinct class IDs by seeded sampling without replacement
    center[m] = copy(V[:,chosen[m]]); count[m] = 0
    for pass in 1..passes:
        for c in seeded permutation of 0..C-1:
            m = lowest_index_argmin(squared_distance(V[:,c], center[j]) for each j)
            count[m] += 1
            center[m] += (V[:,c] - center[m]) / count[m]
    specialists = []
    for m in 0..M-1:
        ranked = sort class IDs by (squared_distance(V[:,c],center[m]), c)
        S = sort_by_canonical_id(ranked[0:R]); outside = all_IDs minus S
        in_rows = records with label in S; out_rows = remaining records
        require both strata nonempty
        net = independent_copy(generalist.feature_extractor_and_state)
        # Retain rows in S. Linearize pooled outside logits at feature vector zero.
        w = softmax(generalist.b[outside])
        net.W = stack(generalist.W[S], sum(w[j]*generalist.W[outside[j]] for j))
        net.b = concatenate(generalist.b[S], [logsumexp(generalist.b[outside])])
        for step in 1..steps:
            rows = sample(B/2,in_rows) concatenated with sample(B/2,out_rows)
            y_local[i] = position(rows[i].label,S) if rows[i].label in S else R
            begin staged step for this specialist only
            logits = net.train_affine_logits(rows.views)      # F then new W and b
            loss = mean(-log_softmax(logits[i,:])[y_local[i]] over i)
            for each trainable parameter j: g[j] = gradient(loss, net.parameter[j])
            trial[j] = net.parameter[j] - rate*g[j] for each j
            if not finite(logits, loss, g, trial, staged feature state):
                discard step and return failure
            commit trial and staged feature state together
        r = len(out_rows) / len(in_rows)             # training odds 1 / original in:out odds
        append (S, net, log(r)) to specialists
    return specialists
```

The compact last row matches the generalist’s summed outside probability at zero features, before enrichment and correction. Away from zero, a single affine row generally cannot equal log-sum-exp of several affine rows. For a hand check of the first update, take three equally scored classes, keep class zero, and use two training examples with zero features. The compact head initially has logits $(0,\log 2)$. One in-group label and one outside label give an in-group bias gradient of $1/3-1/2=-1/6$. A rate of $0.3$ raises that bias by $0.05$ and lowers the dustbin bias by the same amount. The stored generalist biases stay fixed. Copied feature statistics and weights can change during fine-tuning in each specialist. If the original group probability is $1/4$, half-and-half training changes its odds from $1/3$ to $1$. The odds multiplier is $3$. Add $\log 3$ to the trained dustbin logit at inference under sampling that changes group priors but preserves each stratum’s conditional distribution. An enriched prediction with equal group and dustbin probabilities then maps back to one quarter versus three quarters. Retraining the generalist is unnecessary. The published setup used 61 specialists with 300 explicit classes each plus the dustbin. Its private training data and procedures leave exact reconstruction of membership and weights unresolved. [Paper, §§5.1–5.5](https://arxiv.org/pdf/1503.02531v1)

## Reconcile the active specialists for one input

Take the generalist’s top $n$ predicted classes and activate every specialist whose group intersects them. The experiments used $n=1$. For specialist $m$, define $A_m q$ to copy the entries in $S_m$ from the full distribution $q$ and sum its other entries into the final slot. The specialist supplies corrected probabilities $p^m$. The generalist supplies $p^g$. With forward Kullback–Leibler divergence $D(a\Vert b)=\sum_i a_i\log(a_i/b_i)$, find

$$
q^*=\arg\min_q\left[D(p^g\Vert q)+\sum_{m\ \mathrm{active}}D(p^m\Vert A_m q)\right].
$$

The paper optimizes logits at temperature one separately for each image. Removing the constant entropies gives the cross-entropy objective below. A class inside a dustbin receives its share of that bin’s gradient through its current probability. Spreading the dustbin uniformly across its classes would create information the specialist never provided. [Paper, §5.4, Eq. 5 and p. 7](https://arxiv.org/pdf/1503.02531v1)

**Algorithm inputs.** Each `S` is the same ordered list used in training. Scores and solver settings are finite. The step cap and tolerance control an approximation. Backtracking, initialization and the generalist fallback are explicit engineering choices. The per-image solver has no effect on network weights.

```text
specialist_prediction(x, generalist, specialists, n, cap, eta, tolerance):
    require 1 <= n <= C, cap >= 1, eta > 0, tolerance > 0
    lg = log_softmax(generalist.eval_logits(x)); pg = exp(lg)
    top = first n IDs sorted by (-lg[c], c)
    active = []
    for S, net, log_r in specialists:
        if intersection(S,top) is empty: continue
        u = net.eval_logits(x); u[last] += log_r
        append (S, softmax(u)) to active
    if active is empty: return pg, lowest_index_argmax(lg), "generalist"

    function objective(t):
        lq = log_softmax(t)
        cost = -dot(pg, lq)
        for S, p in active:
            outside = all_IDs minus S
            cost -= dot(p[0:len(S)], lq[S]) + p[last]*logsumexp(lq[outside])
        return cost

    t = copy(lg)
    for k in 0..cap:                                 # at most cap updates
        cost = objective(t); g = gradient(cost, t)
        if finite(cost, g) and max(abs(g)) <= tolerance:
            return softmax(t), lowest_index_argmax(t), "reconciled"
        if k == cap or not finite(cost,g): break
        a = eta; accepted = false
        for attempt in 1..24:
            u = t - a*g; u = u - mean(u)
            if finite(u,objective(u)) and objective(u) <= cost - 0.0001*a*dot(g,g):
                t = u; accepted = true; break
            a = a/2
        if not accepted: break
    return pg, lowest_index_argmax(lg), "solver fallback"

bank = build_specialists(frozen_generalist, views, labeled_records, M,R,passes,steps,B,rate)
if building succeeded:
    for original_row, x in evaluation_rows:
        probabilities[original_row], prediction[original_row], status[original_row] =
            specialist_prediction(x, frozen_generalist, bank, n, cap, eta, tolerance)
    return probabilities, prediction, status
```

For three classes, take $p^g=(0.5,0.3,0.2)$ and an active specialist for class zero with corrected group/dustbin probabilities $(0.1,0.9)$. For fixed dustbin mass, only the generalist distinguishes the two outside classes, so they retain the ratio $3:2$. Matching the two equal-weight opinions on class zero gives $(0.5+0.1)/2=0.3$. The optimum is $(0.3,0.42,0.28)$ and the winning class changes from zero to one. A uniform split of the dustbin would wrongly erase the generalist’s preference. With no group containing the generalist’s winner and $n=1$, the caller returns the unchanged generalist prediction. With overlapping groups a specialist runs once even if it covers several top classes. Table 4 counts coverage of the *true* class for analysis. Labels never enter the routing decision.

## What the comparisons establish

The supplied version has five tables and no architecture, algorithm or result figures. Their cells, captions and surrounding qualifications were inspected in the rendered paper. The comparisons below preserve the paper’s reported precision. The paper does not give seed-to-seed variation or uncertainty intervals for these results. Source inspection

| Setting | Published comparison | What the comparison can support |
| --- | --- | --- |
| Handwritten digits, §3 | A regularized teacher with two 1,200-unit layers and translated examples made 67 test errors. A student with two 800-unit layers made 146 errors from ordinary training and 74 with distillation at temperature 20. The transfer set omitted translations. For width 30, temperatures 2.5–4 worked better than either extreme. | Soft supervision carried information from a teacher with stronger training. Augmentation, dropout, capacity, target confidence and the identity of unlikely alternatives are not separately isolated. A temperature from the wide student is a weak starting assumption for the narrow student. |
| Missing digits, §3 | Omitting all threes from transfer gave 206 errors, including 133 of 1,010 threes. Adding 3.5 to the “three” bias reduced this to 109 overall and 14 on threes. With only sevens and eights in transfer, lowering their biases by 7.6 reduced test error from 47.3% to 13.2%. | Both offsets were chosen on the **test set**. The unadjusted results show some transfer to absent classes. The adjusted counts illustrate a bias problem, with no held-out estimate of a procedure that chooses the bias. |
| Acoustic model, §§4–4.1, Table 1 | About 2,000 hours of English speech, 700 million training frames, 14,000 possible acoustic states. Ten independently initialized networks, each the same architecture as the roughly 85-million-parameter baseline, attained 61.1% frame accuracy. Baseline and distilled student scored 58.9% and 60.8%. Word error rates were 10.9%, 10.7% and 10.7% for baseline, ensemble and student. The selected temperature was **2** out of 1, 2, 5 and 10. The paper gives a relative hard-loss weight of 0.5 without specifying a normalized two-weight parameterization. | A single deployed acoustic model recovered about 86% of the frame gain. Word errors depend also on the decoder and language model; the word-error comparison used a 23,000-word test set. Table 1 labels frame accuracy “Test”; §4 calls the baseline numbers development results. The split naming remains ambiguous. Equal rounded word error rates supply neither a latency measurement nor a statistical equivalence test. |
| Small speech transfer set, §6, Table 5 | With all examples, hard training scored 63.4% training and 58.9% test frame accuracy. With 3%, hard training scored 67.3% and 44.5% with early stopping. With 3% and targets from a model trained on the full set, scores were 65.4% and 57.0%. | The teacher had already seen the full training set. The student could use fewer transfer examples; the experiment retained the full-data cost of teacher training. Extra regularization and access to predictions learned from more data are both plausible contributors. |
| Internal image dataset JFT, §§5.1–5.5, Tables 2–4 | Table 2 gives examples of related categories. With roughly 100 million images and 15,000 labels, 61 specialists raised overall accuracy from 25.0% to 26.1%, a 4.4% relative gain. Conditional accuracy went from 43.1% to 45.9% on the restricted examples and candidate classes. Table 4 reports a net change of zero for 350,037 examples with zero specialists covering the true class and a 16.6% relative gain at nine, versus 14.1% at ten or more. | The coverage trend is observational and nonmonotonic. True-class coverage differs from the number of models actually invoked. Class difficulty, training frequency and membership overlap could affect it. The Table 3 caption calls the split development while its columns say test. The authors describe specialist training in days after an expensive generalist, without reporting total computation or per-request latency. |

The speech example predicts a distribution over the hidden states at a specific frame and sends it to an existing sequence decoder. A top-one frame classification is enough for the frame accuracy metric. Word error requires decoded transcriptions and reference words. For a different speech system, measure that downstream score alongside frame accuracy. A smoother target could help through its confidence alone. Match the label budget, student updates, views and teacher temperature, and permute each example’s non-argmax teacher masses as a control. A gap relative to unpermuted targets tests whether assigning individual masses to particular wrong classes mattered under that recipe. [Paper, §4](https://arxiv.org/pdf/1503.02531v1) · [Furlanello et al., §3.2](https://proceedings.mlr.press/v80/furlanello18a/furlanello18a.pdf)

## Adapt a distilled student when class frequencies differ

A useful transfer set may underrepresent a class. After ordinary distillation, spend a small, representative set of **labeled calibration examples** on a separate class-bias vector. Freeze the trained student, including its normalization statistics. Add one scalar per class immediately before the deployed softmax. A zero vector preserves every original logit, probability and decision on conversion. This proposal looks for a common offset across inputs; it cannot teach a missing class boundary. If within-class inputs have changed, inspect errors by subgroup before choosing an offset. A known change of class priors with fixed class-conditional input distributions and calibrated source probabilities has a related analytic solution: add the logarithm of the new prior divided by the old prior to each logit. A class absent from the sampling pool makes a direct frequency ratio unusable. A learned offset instead requires representative target labels. [Paper, §3](https://arxiv.org/pdf/1503.02531v1) · [Saerens et al., §2](https://www.isys.ucl.ac.be/staff/marco/Publications/Saerens2002a.pdf)

**Algorithm inputs.** Split the data into mutually disjoint transfer, bias-fit, selection and final-test sets by the unit on which performance is assessed, such as a speaker with all associated frames. Check that the sets share no such units before fitting. Fit and selection use the deployment label order and represent deployment frequencies. Choose a predeclared minimum support for reporting each protected class on the selection set. Set the maximum permitted recall drop before comparing candidates. The original classifier has finite affine output bias $b$. Fit the offsets on frozen evaluation logits. Plain gradient descent below has no momentum or weight decay beyond the explicit squared penalty. The output is a copy of the chosen deployment model.

```text
select_calibration(trained, fit, select, transfer_unit_IDs, test_unit_IDs,
                   penalties, cap, eta, recall_margin, protected, min_count):
    require pairwise_disjoint(transfer_unit_IDs, fit.unit_IDs, select.unit_IDs, test_unit_IDs)
    require cap >= 1, eta > 0, min_count >= 1
    require recall_margin >= 0 and penalties contain only positive finite values
    base = frozen_evaluation_copy(trained)
    if fit or select has no rows, fit lacks a class, or any protected class has
       fewer than min_count labeled selection rows: return base, "insufficient support"
    require all fit and select labels are observed class IDs
    A = base.eval_logits(fit.views); V = base.eval_logits(select.views)
    function metrics(V, y, d):
        l = rowwise_log_softmax(V+d)
        pred = rowwise_argmax(l, tie=lowest_id)
        recall[c] = count(pred[i]==c and y[i]==c) / count(y==c) for c in protected
        return mean(-l[i,y[i]] over i), recall
    zero = zeros(C)
    best = copy(zero); best_loss, ref_recall = metrics(V,select.labels,zero)
    for lambda in penalties:                        # equal fit schedule for each candidate
        d = zeros(C); valid = true
        for k in 1..cap:
            prob = rowwise_softmax(A+d)
            g = mean(prob - one_hot(fit.labels,C), axis=rows) + lambda*d
            trial = d - eta*g; trial = trial - mean(trial)
            if not finite(g, trial): valid = false; break
            d = trial
        if not valid: continue
        value, recall = metrics(V,select.labels,d)
        if finite(value,recall) and value < best_loss and
           all(recall[c] >= ref_recall[c] - recall_margin for c in protected):
            best_loss = value; best = copy(d)
    installed = independent_copy(base)
    trial_bias = installed.b + best
    if not finite(trial_bias): return base, "base fallback"
    installed.b = trial_bias                         # fold in once, keep all other state
    return installed, best

deployed, selection = select_calibration(trained, fit, select, transfer_unit_IDs, test_unit_IDs,
                                        penalties, cap, eta, recall_margin, protected, min_count)
prob = rowwise_softmax(deployed.eval_logits(new_views))
return prob, rowwise_argmax(prob, tie=lowest_id), selection
```

At initialization the first gradient for class $c$ equals its mean predicted probability minus its observed frequency. The quadratic penalty contributes zero. Mean subtraction removes the unidentifiable common shift. With two classes, two fit rows, one label for each and mean predicted probabilities $(0.75,0.25)$, unit step size changes the offsets to $(-0.25,0.25)$. All original model parameters remain frozen during fitting. If the candidate qualifies, folding into the copied bias gives the same forward map as an explicit offset, including for unseen inputs. Without a qualifying candidate the zero offset leaves the deployed model unchanged. Remove a previously installed correction by returning to the recorded base checkpoint. Restart fitting from that base and store candidate, step, split and class map if interrupted.

**A bounded test.** First compare the unmodified student to the zero-offset conversion on the same logits, probabilities and ties. Next measure the original hard-only and distilled students under the same student training schedule. Then allow each student the same calibration budget. As one concrete proposal, use two positive penalty levels and at most 50 full-batch offset steps per level, with no warmup or decay and only the offset trainable. For the mean cross-entropy plus $\lambda\lVert d\rVert^2/2$, the curvature norm is at most $1+\lambda$, so a conservative constant step of $1/(1+\lambda)$ is available. Choose the penalties in advance to compare weak and stronger shrinkage on the expected offset scale. For the pseudocode’s shared step size, use the bound for the **largest** penalty. Hold the main student’s peak learning rate, warmup, decay, examples and update count fixed for the unchanged-recipe comparison. If gradients from hard and soft supervision disrupt the original schedule, compare the baseline peak and one smaller peak under equal warmup, duration and validation budgets for both arms. A failed grid establishes the budgeted result only.

Reject an offset if validation log loss fails to fall or a protected class loses more recall than the prespecified allowance. Reserve a separate test split for one check after selection and report calibration-set support, per-class recall, final task metric and any degradation. A near-absent class with too few representative examples leaves the bias estimate unreliable. Use the original student until a representative calibration set is available. Input-dependent mistakes call for better transfer coverage or a different model; adding more class-bias parameters cannot correct their shape.

## Where use is practical

| Situation | Required mapping and decision |
| --- | --- |
| A digit teacher runs on a server and a small image classifier must run offline | Give both networks the same digit vocabulary and corresponding image views. Train on full soft targets at matching temperature and optionally on observed labels. Ship one student. Internal teacher weights need no conversion. Compare rare-class recall and the actual device’s latency to the same-size hard-trained model. |
| A teacher scores speech offline | Align frame time, acoustic context and state identities before transfer. Keep the decoder and language model fixed for a decoding comparison. A bidirectional teacher can supply a target to a causal student offline, but future context hidden from the student can create an irreducible disagreement. Compare under the intended streaming information limit. This timing change is a proposal. |
| A service returns only one label per input | The class of the winner supports hard pseudo-labeling. The rest of the distribution and its temperature response are unidentified. With complete positive probabilities at temperature one, normalizing their $1/T$ powers can recover an individual teacher’s softened probabilities. Rounded zeros, truncated lists, mismatched class meanings or an already pooled arithmetic ensemble can defeat that reconstruction. |
| A very large classifier confuses a limited set of classes and can afford routed inference | Keep the full generalist, fit independent specialists, and measure active model count, solver fallback rate, per-class errors and tail latency. Compare equal-compute routing or additional generalist training. A specialist cannot help by this route when its classes never intersect the generalist’s top choices. In §6.1 the authors propose copying the generalist, retaining all class outputs, and combining hard supervision on specialty-enriched data with the generalist’s soft targets for non-specialty classes. They give no exact restricted-loss normalization or experimental result for this alternative. |

For online distillation with $K$ teachers, every transfer batch costs $K$ teacher forwards plus one student forward, backward pass and update. No teacher backward pass is needed. Precomputation can replace repeated teacher forwards with writes and reads of $N C$ values for $N$ fixed views at one temperature. Saving per-teacher logits instead costs $KNC$ values but permits new temperatures and pooling choices. Validation and ordinary deployment need one student forward per example. A target cache can dominate storage for speech with 14,000 states. Calibration adds one frozen forward per fit/selection view, $O(NC)$ storage if cached, and one pass over fit logits per candidate step. A folded bias adds no extra layer to inference.

Dense construction of the class covariance costs $O(NC^2)$ work and $O(C^2)$ covariance storage. The displayed construction also stores $O(NC)$ predictions; accumulating moments in batches avoids that extra matrix. Specialist training then adds one full update on an enriched batch for each specialist step, plus separate specialist weights and optimizer state. Serving one input uses a generalist, each active specialist and repeated solver evaluations over class vectors; the backtracking cap can multiply this cost. Compare total work and time to train, validation work and the deployment latency distribution separately. Faster parallel training in wall time cannot determine total compute savings.

## Sources and review

The reconstruction uses the supplied nine-page version. The paper and Google Research publication record link to the paper; no original author training or inference implementation or separate supplement was identified in the inspected records. Target pooling, specialist initialization, conversion of clusters to overlapping sets and numerical stopping are specified above where needed to implement a portable example. These choices cannot identify the exact private experiments. No method, training program, benchmark or deployment test ran for this study. [Version history](https://arxiv.org/abs/1503.02531) · [Google Research publication record](https://research.google/pubs/distilling-the-knowledge-in-a-neural-network/)

Initial review
