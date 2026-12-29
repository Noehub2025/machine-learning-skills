# Method study: Modality Competition (ICML 2022)

## Conclusion and scope

Joint training can fit every training label while leaving useful features in one branch poorly learned. Huang, Lin, Zhou, Yang, and Huang explain one way this happens: a small advantage in a class-specific feature's initial alignment grows through a nonlinear activation; once that branch makes the shared prediction confident, cross-entropy supplies little further learning signal to its competitor. The winner can differ across classes. This is a conditional analysis of a particular learning system, not a theorem that multimodal learning generally fails or a new corrective training algorithm. [Paper, §§3–5, pp.4–9](https://proceedings.mlr.press/v162/huang22e/huang22e.pdf).

Use the study to distinguish **fitting the joint task** from **learning each branch**, design controls with independently trained branches, and inspect where a gradient is lost. Its strongest engineering lesson is to preserve a branch-specific learning signal when the joint prediction becomes easy, then test whether this improves the intended deployment metric. Equal branch accuracy, equal gradients, or equal contribution is not itself the goal.

The supplied conference PDF has 34 pages, including proofs and experiments. It is the authoritative version here. The paper's main-text example parameters do not jointly satisfy its displayed appendix assumptions, and several probability/error statements need qualification. These are disclosed below rather than silently repaired. The executable-looking blocks are original, paper-based pseudocode; no authenticated original implementation was located and no training or method execution was performed.

## Method coverage

| Component | Role and attribution | Treatment here |
|---|---|---|
| Sparse latent features with rare weak target signals | Assumed data model, §3.1 | Distribution, coupling gap, and explicit finite sampler |
| Smoothed rectified linear unit and fixed class-block head | Inherited nonlinear feature-learning construction, §§3.2, 5; Allen-Zhu and Li predecessor | Exact activation, derivatives, dimensions, initialization, full-batch updates, inference |
| Initial alignment race | Main analytical mechanism, Property 5.1 and Lemma A.14 | Class-specific score, growth explanation, read-only oracle diagnostic |
| Training/generalization separation | Theorems 4.1–4.2 and Corollary 4.3 | Conditional conclusions, quantified limits, printed discrepancies |
| Frozen encoder plus newly trained linear classifier | Empirical representation check, Figure 2 and Appendix C | Separate from the theorem's fixed head; bounded portable probe |
| Auxiliary branch supervision and branch pretraining | Tutorial proposals motivated by the mechanism | Complete callers, gradients, transition rules, comparisons; no inherited guarantee |

The proof lemmas are grouped around the race, suppression, and generalization argument, rather than presented as separate algorithms. Their phase boundaries describe the analysis of ordinary gradient descent; the original learner does not detect a phase and switch its rule. Deep Transformer experiments illustrate a related failure pattern but are not executions of the theorem's shallow network. Pretrained cross-attention systems, missing-modality inference, and a universal competition estimator are outside the reconstructed method.

## Construction and development

### What is inherited and what changes

Allen-Zhu and Li's earlier multi-view analysis already uses randomly initialized nonlinear networks, incomplete feature discovery, and a tensor-power growth argument. Its data are patches carrying alternative features, and its questions concern independent ensembles and distillation. Their Lemma C.19 compares two nonlinear growth sequences under a weighted initial advantage. Modality Competition applies this line of reasoning to separate modality encoders and relates their uneven learning to modality-specific weak-signal probabilities. It does not originate the generic idea that an initially favored feature can suppress another. [Predecessor, July 2021 v2, §§3–4 and C.3](https://arxiv.org/pdf/2012.09816v2).

Gradient Starvation separately analyzes how cross-entropy couples feature learning. Its formal setup uses a linearized neural network in the neural tangent kernel regime, binary classification, and two feature directions. That is useful prior support for the shared-loss explanation, but it is a different model from the nonlinear sparse-feature race studied here. The papers' regularizers and guarantees cannot be interchanged. [Pezeshki et al., NeurIPS 2021, §§2–3](https://proceedings.neurips.cc/paper/2021/file/0987b8b338d6c90bbedd8631bc499221-Paper.pdf).

The practical controls differ from [Gradient Blending](gradient-blending-2020-multimodal-training.md), which estimates overfitting/generalization changes to weight losses; [On-the-fly Gradient Modulation](ogm-ge-2022-multimodal-gradient-modulation.md), which transforms selected post-backward gradients; and [Uni-Modal Teachers](umt-2023-unimodal-feature-learning.md), which supplies feature targets from separately trained teachers. These accepted reports are reused within those scopes. None makes the present paper's latent alignment observable in real data.

Later Adaptive Gradient Modulation explicitly asks how to measure competition beyond this late-fusion model. Its reference is a separately trained single-modality function; a regularized linear predictor estimates that function from joint features on separate fitting and evaluation sets. It also reports cases without a single dominant modality. This changes the diagnostic question: output dominance, recoverability of a separately learned function, and the theorem's initial alignment are different quantities. The diagnostic depends on its reference training, representation, and probe. We do not transplant its score or treat it as a causal measurement. [Li et al., 2023 preprint v1, §§3.2 and 4.3.2](https://arxiv.org/pdf/2308.07686).

### Data model and the meaning of “insufficient”

There are $K$ equally likely classes and two modalities. For modality $r$, the input is $X^r=M^r z^r+\xi^{\prime r}+M^r\alpha^r$, where $M^r\in\mathbb R^{d_r\times K}$ has orthonormal columns and $d_r\ge K$. The sparse coefficient $z^r_y$ corresponds to the label; other nonzero coordinates are distracting class features. The dictionaries are part of the assumed population, not trainable network weights. Rectangular dictionaries need $M^{r\top}M^r=I_K$, not a square unitary matrix.

With marginal probability $1-\mu_r$, a modality is sufficient: $z^r_y\in[1,C_r]$, while a non-target coordinate is nonzero with probability $s/K$ and lies in a positive interval ending at $c_r<1/2$. With probability $\mu_r$, its target has magnitude $\Theta(\gamma_r)$ and non-target active coordinates instead have magnitude $\Theta(\rho_r)$, with $\rho_r=1/\operatorname{polylog}(K)$. Feature noise has $\alpha^r_y=0$ and $0\le\alpha^r_j\le\alpha$; Gaussian noise has covariance $\sigma_g^2 I$. “Insufficient” names this weak-target regime. It is not, by that name alone, a lower bound on the Bayes error of every possible classifier. The theorem concerns the specified learned network.

The main text names a joint distribution for $(z^1,z^2)$ but largely specifies conditional marginals. Marginals do not uniquely specify whether both branches are insufficient together, whether distracting coordinates co-occur, or how noises couple. This matters: Appendix A.22 neglects simultaneous insufficiency, and A.10 uses co-occurrence of distracting features across branches. Small $\mu_1,\mu_2$ alone does not justify negligible overlap under arbitrary dependence. For example, perfectly coupled insufficient flags with equal marginal $\mu$ have overlap $\mu$, whereas independent flags have overlap $\mu^2$. The sampler below makes independence an explicit **tutorial instantiation**, retains overlap examples, and claims no guarantee for every coupling with the same marginals. [§3.1; A.5.2, pp.18–19; A.22, p.30](https://proceedings.mlr.press/v162/huang22e/huang22e.pdf).

### Network, objective, and the shared gradient

Each modality has $Km$ trainable vectors $w_{j\ell r}\in\mathbb R^{d_r}$, grouped into $m$ neurons for each class. With integer $q\ge3$ and threshold $\beta>0$, the activation is

$$
\sigma(a)=\begin{cases}0,&a\le0,\\ a^q/(q\beta^{q-1}),&0<a<\beta,\\ a-\beta(1-1/q),&a\ge\beta.\end{cases}
\qquad
\sigma'(a)=\begin{cases}0,&a\le0,\\ (a/\beta)^{q-1},&0<a<\beta,\\1,&a\ge\beta.\end{cases}
$$

The branch logit is $b^r_j(X^r)=\sum_{\ell=1}^m\sigma(\langle w_{j\ell r},X^r\rangle)$, and the joint logit is $f_j(X)=b^1_j(X^1)+b^2_j(X^2)$. The classifier $C$ is fixed: it sums only the neuron block belonging to class $j$, with all coefficients one. There is no learned output matrix, bias, division by $m$, or average over modalities. The two encoders do not share trainable weights. A row-stacked $W^r_j$ has shape $m\times d_r$ and acts on a column input as $W^r_jX^r$; the transposed contraction printed beside that shape on p.5 is dimensionally inconsistent. Equation (1)'s component inner products determine the reconstruction.

All vectors start independently from $\mathcal N(0,\sigma_0^2 I)$. The empirical loss is the mean cross-entropy over the same $n$ paired examples, with full-batch gradient descent at constant rate $\eta$. Writing $p_j=\operatorname{softmax}(f)_j$, the gradient contribution is

$$
\nabla_{w_{j\ell r}}L=\frac1n\sum_{i=1}^n
\bigl(p_{ij}-\mathbf1[y_i=j]\bigr)\sigma'(\langle w_{j\ell r},X_i^r\rangle)X_i^r.
$$

Thus both branches receive the same class residual, but not identical parameter gradients: inputs and activation derivatives differ. A confident correct joint prediction makes its residual small even if the other branch is uninformative. A weak branch in the polynomial region has an additional small derivative. A branch with a nonpositive preactivation has zero local derivative; increasing a loss coefficient alone does not revive that neuron on that example. This is different from negative inner-product conflict between two independently computed task gradients. [Equations (1), (3)–(5); Appendix A.1](https://proceedings.mlr.press/v162/huang22e/huang22e.pdf).

### The class-specific race and its scope

The proof tracks $\Gamma_{jr}(t)=\max_\ell[\langle w_{j\ell r}(t),M^r_j\rangle]_+$ and a target moment $d_{jr}=\frac1{n\beta^{q-1}}\sum_{i\in D_s}\mathbf1[y_i=j] (z^r_{ij})^q$. Here $D_s$ contains examples sufficient in **both** modalities; the denominator is the full $n$, not $|D_s|$. The initial weighted score is $\Gamma_{jr}(0)d_{jr}^{1/(q-2)}$. Property 5.1 compares the two scores with a multiplicative separation of $1+1/\operatorname{polylog}(K)$.

In the early polynomial regime, a positive alignment grows approximately as $a_{t+1}=a_t+\eta A_ta_t^{q-1}$. A slightly larger start can grow much faster. The tensor-power bound controls the loser while the winner reaches the activation's linear region. Later, the small remaining joint residual bounds how much the loser can catch up. Noise memorization explains how weak-signal training examples can still be fitted. These are proof mechanisms, not new updates to insert into the learner. A frozen initialization snapshot is needed for the oracle score; recomputing its “initial” value from trained weights changes the diagnostic.

The probabilities $p_{jr}$ refer to a modality winning for class $j$ under random initialization, and the main text defines $p_r=K^{-1}\sum_j p_{jr}$. An observed seed may have different winners for different classes. Neither $p_r$ nor $\Gamma$ is a global modality accuracy, and neither can be calculated from real observations without the latent dictionaries and coefficients.

### What the theorems establish, and printed qualifications

Under the distribution, initialization, sample size, dimension, step size, and asymptotic conditions, Theorem 4.1 states zero training classification error and unimodal test error $(1\pm o(1))\mu_r$. Theorem 4.2 also states zero joint training classification error, but a nontrivial chance of poor fixed-head branch predictions. Corollary 4.3 places joint error in the band $[\sum_r(p_r-o(1))\mu_r,\sum_r(p_r+o(1))\mu_r]$, with $p_1+p_2=1-o(1)$. The useful leading-order picture is an initialization-dependent mixture of branch failure rates. It does not say the training cross-entropy is exactly zero at finite weights.

The regime includes $m=\operatorname{polylog}(K)$, $\beta=1/\operatorname{polylog}(K)$, $\mu_r=1/\operatorname{poly}(K)$, $\rho_r=1/\operatorname{polylog}(K)$, $\sigma_g=O(\sigma_0^{q-1})$, $\alpha=\widetilde O(\sigma_0)$, and $s/K\le\widetilde O(\sigma_0)$, in addition to the sample/dimension constraints below. The step size satisfies $\eta\le1/\operatorname{poly}(K)$ and the horizon is $T=\operatorname{poly}(K)/\eta$. The source uses “with high probability” for probability at least $1-\exp(-\Omega(\log^2K))$ as $K$ grows; a fixed small example is not this asymptotic event. A tilde suppresses logarithmic factors. Neither the polynomial degrees nor all constants are given as a finite training recipe.

The following qualifications affect implementation or interpretation:

| Source location | Printed issue or condition | Reading used here |
|---|---|---|
| Main pp.4,6 versus A.1 p.13 | Main $\sigma_0=K^{-1/2}$ and $\gamma_r=K^{-0.05}$; appendix $\sigma_0^{q-2}=1/K$ and $\gamma_r^{q-1}\le1/K$ | The first pair forces $q=4$; the second needs $q\ge21$. These displayed choices cannot all hold for one $q$. Treat the theorem as conditional on a consistent regime, not certified by the illustrative main-text constants. |
| A.1 and A.19 p.28 | A.19 also invokes $\sigma_0^{q-2}\le\gamma^{q-1}$ | Together with A.1 these displayed scalar bounds allow equality; e.g. $q=4$, $\sigma_0=K^{-1/2}$, $\gamma=K^{-1/3}$. This only reconciles those bounds, not every hidden constant or proof step. |
| A.1 p.13 | $n_i\le K^2\gamma^{q-1}/s$; $n\ge\widetilde\omega(K/\sigma_0^{q-1})$ and $n\ge\widetilde\omega(K^4/(s^2\sigma_0))$; $T/(\eta\sqrt{d_r})\le1/\operatorname{poly}(K)$ | Rare insufficient training cases, many samples, and very large dimensions are substantive assumptions. Asymptotic symbols do not supply an executable finite configuration or a practical sample-complexity guarantee. |
| Theorem 4.2 and surrounding p.7 prose | A branch error lower bound $1/K$ is called almost random guessing | Uniform random prediction has error $1-1/K$. The displayed bound is weaker; it can still exceed the theorem's small $\mu_r$. |
| Corollary 4.3 continuation, p.8 | Exact joint error at least the best unimodal error is asserted after asymptotic bands | A finite inequality or strict gap requires control of remainders. If $\mu_1=\mu_2$, there is no leading-order gap; separated failure rates and non-negligible losing mass are needed for a meaningful disadvantage. |
| Main p.8 versus proof p.30 | Main averages $p_{jr}$ over classes; proof prints an unnormalized sum and switches winner/failure indices in its concluding probability line | Use the main-text average for modality $r$ winning; failure of branch $r$ is associated with the other modality winning, as in Theorem 4.2. The appendix line does not define a new normalization or orientation. |
| Main theorems versus A.21/B.2 | Appendix test statements include a positive misclassification margin | Retain separate tie-inclusive error and margin-error diagnostics. Do not substitute a margin event for ordinary error without the surrounding argument. |

The report checks the stated mechanism and consequential assumptions, not a machine-verified proof. Some intermediate displays also contain index or sign slips. The source gaps above limit reliance on a turnkey theorem guarantee; they do not erase the exact shared-gradient identity or the conditional race argument.

## What the diagrams establish

The original PDF was actually rendered and viewed, including Figure 2 (p.3), Figure 3 (p.6), theorem/assumption pages, and Figures 4–6 (pp.33–34). Figure 3 shows separate branches, a sum merge, and class-grouped neurons. Reading its arrows together with Equation (1) establishes the fixed block readout; the generic word “classifier” in its left panel does not authorize a learned affine head in the theorem.

Figure 2a plots error percentage against epochs for joint, video-only, and audio-only models on Kinetics-400. The video and joint validation curves are close while audio is much worse. Figure 2b compares directly trained branches to a new classifier on a frozen jointly trained encoder. Its dashed and solid green video curves nearly overlap near the final epoch; the orange audio pair has a modest visible gap. The much larger vertical separation is between audio and video, so this plot does not establish a substantial aggregate deficit for the frozen video encoder. Figures 1 and 2c–d select extreme classes and visualize modality differences. These are descriptive, selected class examples, not estimates of population frequency of “unlearned features”; no arithmetic sum of modality accuracies is implied by the layered colors.

Figure 6 uses training steps, not epochs, on the private product dataset. Text is the better unimodal branch there; frozen branch curves remain worse than direct training. Figures 4–5 give analogous selected class comparisons. The plots have no seed-variation bands, exact result table, or class sample-count uncertainty. We therefore retain qualitative directions and do not report invented decimal improvements from their pixels. [Figures 1–6 and Appendix C](https://proceedings.mlr.press/v162/huang22e/huang22e.pdf).

## Evidence and possible causes

The empirical setup uses Transformer branches, average-pooled representations, sum fusion, and a learned linear classifier. Kinetics-400 uses a randomly selected image frame resized to $224\times224$ and a mel spectrogram; the paper gives approximately 240,000 training and 20,000 testing examples. The private product task uses about 600,000 training examples and 10,000 validation examples. Its image and text Transformers have six layers, hidden width 512, and intermediate width 2048; images are resized to $256\times256$ and divided into $16\times16$ patches, and text uses a Chinese BERT tokenizer. Appendix C reports AdamW, peak rate $10^{-4}$, 1% warmup, cosine decay, batch size 256, and 16 V100 32 GB devices.

The empirical evidence is dataset- and class-dependent: the private-product curves show clearer aggregate frozen-encoder deficits, while Kinetics-400's video probe curves are close and its selected classes illustrate more local differences. The authors' broad statement that both modalities degrade is stronger than Figure 2b's video curve alone supports. These observations do not independently identify the theorem's random-initialization race. A frozen encoder plus a new classifier tests linear accessibility under a probe's capacity and optimization budget; it does not prove all useful information is absent. Low per-class unimodal accuracy likewise does not establish the sparse-coding distribution or irreducible information loss. Alternative explanations include branch-specific tuning, insufficient training, feature scale, optimization of the probe, regularization, preprocessing, and unequal effective capacity. The same AdamW schedule is not evidence that every branch received its best budgeted recipe.

Useful discriminating comparisons keep object IDs, preprocessing, split, evaluation views, and branch architectures fixed; compare full joint training, direct unimodal training, fixed-head branch predictions, and equally tuned fresh linear probes. Report joint error, branch error, per-class counts, and the examples repaired or broken by each intervention across initialization seeds. In a synthetic experiment also record latent alignment and the sufficient/insufficient strata. A changed early alignment followed by reduced branch learning is closer to the claimed mechanism than a final gradient-norm imbalance alone. These are proposed checks; none was executed for this report.

## Implement the method

### Inputs, primitives, and failure semantics

<!-- review-definitions-start -->
The following definitions are part of the pseudocode interface. Indices are one-based; $R$ is an ordered nonempty subset of modalities $\{1,2\}$. A configuration `c` contains integer `K >= 2`, `m >= 1`, `q >= 3`, dimensions `d[r] >= K`, finite `beta > 0`, finite `sigma0 > 0`, and a declared floating-point type. `W[r][j,l,:]` has shape `[K,m,d[r]]`. A model stores `c`, `R`, and an owned deep copy of these weights. No other trainable state, buffers, or optimizer moments exist in this shallow model.

Each data row has a unique object ID, a vector `X[r]` of length `d[r]` for every present modality, and an optional integer label `y` in `1..K`. Training/evaluation tables retain label alignment by ID, never by separately shuffled arrays. All training and labeled evaluation sets are nonempty; deployment input may be empty. Splits have disjoint IDs. Latent fields `z[r]`, `insufficient[r]`, and dictionary `M[r]` exist only in generated diagnostic data, never as model inputs. A training call receives a positive integer number of full-batch updates and positive finite constant learning rate. Lambda maps contain a finite nonnegative coefficient for every active branch.

`require` raises a `Failure` with its reason. Shape, label, uniqueness, disjointness, and finiteness checks named `validate_*` implement exactly these declared contracts; they perform no learning or selection. Any unexpected nonfinite derived value also raises `Failure`. The public drivers return `FAILED(reason)` with no deployable model if any required path fails. A failed step never commits a partial parameter update; the previous valid weights remain available internally. Resume is not implemented or promised. `copy` means an owned deep copy. `Normal(0,1)`, `Uniform(a,b)`, and `Bernoulli(p)` use explicit independent seeded random streams; `dot`, matrix multiplication, `exp`, `log`, maximum, and sums are standard scalar/linear-algebra primitives. `softmax` and log-sum-exp are expanded below. `assert_finite` checks every component, including scalar totals. No autodifferentiation state is retained.

For the finite sampler, inputs include fixed orthonormal dictionaries, `0 < s < K`, `0 <= mu[r] < 1`, `C[r] > 1`, `0 < low_s[r] <= c_small[r] < 0.5`, `0 < gamma[r] <= high_gamma[r] < low_rho[r] <= rho[r] < 1`, and finite nonnegative `alpha` and `sigma_g`. All bounds are finite. The ordered weak-signal intervals deliberately keep the weak target below any active distracting coefficient; arbitrary finite choices that reverse this order are not accepted by this tutorial sampler. Dictionaries can be supplied directly, for example padded identity columns; learning never sees them. Flags, off-target support decisions, coefficient draws, and noises are independent across modalities and coordinates conditional on the label, apart from the explicitly fixed target entries. Independent dataset streams generate train, validation, and test rows from the same fixed dictionaries. These are finite tutorial choices, not an assertion that all meet the asymptotic theorem.

Additional primitive definitions: `UniformInteger` draws uniformly from the inclusive integer range. `one_hot(y,K)` is the length-K vector with one at y. `outer` is the outer product. Array arithmetic returns new arrays unless explicitly assigned by an in-place operator. `Model(c,R,W)` stores the named configuration, modality list, and owned weights. `zeros_like` preserves indexed shapes. `restricted to [r]` preserves the modality key r. A failure result has status `FAILED`; successful results have status `OK`. `sizes` provides positive train/validation/test counts, and `streams` names independent seeded streams for each data split and model initialization. `delta` is a finite positive separation parameter. `original_arguments` supplies every named argument to `RUN_ORIGINAL`. Probe features are flattened class-major, neuron-minor; probe parameters are fresh `A` and `b`, and encoder weights are immutable during probe training. Recipe order is stable and recipes have `kind`, `eta`, and kind-specific `lambda` or `pre_steps` fields. `floor` rounds down to an integer; the recipe generator removes identical recipe records while preserving the first occurrence.
<!-- review-definitions-end -->

### Finite data construction and exact original update

The code uses the paper's model and gradient. Uniform sampling within allowed intervals and explicit independence complete unspecified distribution details. It never discards examples merely because both modalities are insufficient. The numerically scaled polynomial expression equals the activation in exact arithmetic. All gradients are formed from one old weight snapshot, and one mean over all examples is taken before any update.

```text
GENERATE(c, dist, M, count, split_name, rng):
    require count > 0; validate_sampler_contract(c, dist, M)
    rows = []
    for i in 1..count:
        y = UniformInteger(1, c.K, rng)
        row = {id: (split_name, i), y: y, X:{}, z:{}, insufficient:{}}
        for r in [1,2]:
            weak = Bernoulli(dist.mu[r], rng)
            z = zeros(c.K); a = zeros(c.K)
            if weak:
                z[y] = Uniform(dist.gamma[r], dist.high_gamma[r], rng)
            else:
                z[y] = Uniform(1, dist.C[r], rng)
            for j in 1..c.K where j != y:
                if Bernoulli(dist.s / c.K, rng):
                    if weak: z[j] = Uniform(dist.low_rho[r], dist.rho[r], rng)
                    else: z[j] = Uniform(dist.low_s[r], dist.c_small[r], rng)
                a[j] = Uniform(0, dist.alpha, rng)
            noise = dist.sigma_g * independent_Normal_vector(c.d[r], rng)
            row.X[r] = M[r] @ (z + a) + noise
            row.z[r] = z; row.insufficient[r] = weak
        assert_finite(row.X, row.z)
        rows.append(row)
    return rows

ACT_AND_DERIV(a, c):
    require finite(a)
    if a <= 0: return (0, 0)
    if a < c.beta:
        u = a / c.beta
        return (c.beta * u^c.q / c.q, u^(c.q-1))
    return (a - c.beta * (1 - 1/c.q), 1)

INITIALIZE(c, R, rng):
    validate_configuration(c, R)
    for r in R:
        W[r] = c.sigma0 * independent_Normal_array([c.K,c.m,c.d[r]], rng)
    assert_finite(W)
    return W

FORWARD(W, R, X, c):
    validate_input_vectors(X, R, c)
    for r in R:
        b[r] = zeros(c.K); h[r] = zeros([c.K,c.m]); dh[r] = zeros([c.K,c.m])
        for j in 1..c.K:
            for l in 1..c.m:
                a = dot(W[r][j,l,:], X[r])
                (h[r][j,l], dh[r][j,l]) = ACT_AND_DERIV(a, c)
                b[r][j] += h[r][j,l]
    f = sum_over_r(b[r])
    assert_finite(b, h, dh, f)
    return (f, b, h, dh)

PROB_AND_CE(logits, optional_y):
    assert_finite(logits)
    shift = max(logits)
    e = exp(logits - shift); total = sum(e)
    require finite(total) and total > 0
    p = e / total
    loss = NONE
    if optional_y != NONE:
        loss = (shift - logits[optional_y]) + log(total)
        assert_finite(loss)
    return (p, loss)

FIT(W_start, R, D, steps, eta, lambda, c):
    validate_training_contract(W_start, R, D, steps, eta, lambda, c)
    W = copy(W_start); n = length(D); history = []
    for t in 1..steps:
        G = zeros_like(W); objective = 0
        for row in D:
            (f, b, h, dh) = FORWARD(W, R, row.X, c)
            (p, loss) = PROB_AND_CE(f, row.y)
            objective += loss / n
            for r in R:
                residual = p - one_hot(row.y, c.K)
                if lambda[r] > 0:
                    (pr, lr) = PROB_AND_CE(b[r], row.y)
                    residual += lambda[r] * (pr - one_hot(row.y, c.K))
                    objective += lambda[r] * lr / n
                for j in 1..c.K:
                    for l in 1..c.m:
                        G[r][j,l,:] += residual[j] * dh[r][j,l] * row.X[r] / n
        assert_finite(G, objective)
        candidate = {r: W[r] - eta * G[r] for r in R}
        assert_finite(candidate)
        W = candidate
        history.append({step:t, pre_update_objective:objective})
    return (Model(c, R, copy(W)), history)

PREDICT(model, inputs):
    validate_unique_ids_and_inputs(inputs, model.R, model.c)
    predictions = []
    for row in inputs:
        (f, _, _, _) = FORWARD(model.W, model.R, row.X, model.c)
        (p, _) = PROB_AND_CE(f, NONE)
        label = smallest_index_attaining_maximum(f)
        predictions.append({id:row.id, logits:f, probabilities:p, label:label})
    return predictions

METRICS(predictions, labeled_rows, margin):
    require margin >= 0 and finite(margin) and length(labeled_rows) > 0
    require predictions.ids == labeled_rows.ids as sets, with no duplicate IDs
    errors = 0; tie_errors = 0; margin_errors = 0; ce = 0
    for row in labeled_rows:
        pred = lookup_by_id(predictions, row.id)
        other = max(pred.logits[j] for j != row.y)
        errors += indicator(pred.label != row.y)
        tie_errors += indicator(pred.logits[row.y] <= other)
        margin_errors += indicator(pred.logits[row.y] <= other - margin)
        (_, loss) = PROB_AND_CE(pred.logits, row.y); ce += loss / length(labeled_rows)
    assert_finite(ce)
    return {error: errors/length(labeled_rows),
            tie_error: tie_errors/length(labeled_rows),
            margin_error: margin_errors/length(labeled_rows), mean_ce:ce}
```

Setting every lambda to zero gives the original learner. The auxiliary terms are expanded here so the later adaptation uses the same well-defined gradient consumer. They are inactive in the original route. With one active branch and zero lambda, the same code exactly gives its independently trained unimodal comparator. Initializations are independent across the three original models; paired initialization is a separately named experimental control, not a source requirement.

Full-batch gradient descent may stream examples or chunks while holding `W` fixed, accumulate their gradient **sums**, divide by the global example count, and commit once. Averaging unequal chunk means equally is a different objective; updating after each chunk is stochastic optimization outside the theorem. A distributed implementation must use the same global weighting and commit together. Accumulation in a different floating-point order can cause numerical differences even where the real-arithmetic objective is unchanged.

A boundary trace separates this from ordinary ReLU and hidden averaging. For $q=3,\beta=1$, preactivation $1/2$ gives activation $1/24$ and derivative $1/4$, while preactivation $1$ gives activation $1/3$ and derivative one. Use one example, two classes, one neuron per branch, dimensions $d_1=d_2=2$, both input vectors $(1,0)$, target class one, and every neuron weight vector $(1/2,0)$. Each branch has logits $(1/24,1/24)$ and the joint logits are $(1/12,1/12)$. The residual is $(-1/2,1/2)$, so each branch's first-coordinate gradients are $(-1/8,1/8)$; all second-coordinate gradients are zero. A step of $\eta=0.2$ changes its class-one vector to $(0.525,0)$ and class-two vector to $(0.475,0)$; `PREDICT` now selects class one. Averaging modalities halves that gradient; using ReLU changes its derivative by four. This is a hand-derived debugging case, not a theorem-scale experiment.

### Oracle diagnostic and original caller

The oracle is a synthetic analysis tool. `delta > 0` is an explicit finite multiplicative separation, not an automatically known asymptotic constant. It preserves undecided cases rather than inventing a winner for a class without sufficient examples or with zero initial alignment. The returned winner table is saved beside results and never changes the training rule.

```text
ORACLE_RACE(W_initial, W_final, D, M, delta, c):
    require finite(delta) and delta > 0
    validate_latent_alignment_contract(D, M, c)
    rows = []
    for j in 1..c.K:
        for r in [1,2]:
            g0[r] = max(0, max(dot(W_initial[r][j,l,:], M[r][:,j]) for l in 1..c.m))
            gT[r] = max(0, max(dot(W_final[r][j,l,:], M[r][:,j]) for l in 1..c.m))
            moment[r] = 0
            for row in D:
                if row.y == j and not row.insufficient[1] and not row.insufficient[2]:
                    moment[r] += (row.z[r][j] / c.beta)^c.q * c.beta / length(D)
            score[r] = g0[r] * moment[r]^(1/(c.q-2))
        assert_finite(g0, gT, moment, score)
        winner = UNDECIDED
        if moment[1] > 0 and moment[2] > 0:
            if score[1] > 0 and score[1] >= (1+delta)*score[2]: winner = 1
            else if score[2] > 0 and score[2] >= (1+delta)*score[1]: winner = 2
        rows.append({class:j, moment:copy(moment), initial:copy(g0), final:copy(gT),
                     score:copy(score), winner:winner})
    return rows

RUN_ORIGINAL(c, dist, M, sizes, streams, T, eta, delta, eval_margin):
    try:
        Dtr = GENERATE(c, dist, M, sizes.train, "train", streams.train)
        Dva = GENERATE(c, dist, M, sizes.validation, "validation", streams.validation)
        Dte = GENERATE(c, dist, M, sizes.test, "test", streams.test)
        validate_disjoint_ids(Dtr, Dva, Dte)
        W0 = INITIALIZE(c, [1,2], streams.joint_init)
        (joint, hj) = FIT(W0, [1,2], Dtr, T, eta, {1:0,2:0}, c)
        models = {joint: joint}; histories = {joint: hj}
        for r in [1,2]:
            U0 = INITIALIZE(c, [r], streams.uni_init[r])
            (uni, hu) = FIT(U0, [r], Dtr, T, eta, {r:0}, c)
            models[("uni",r)] = uni; histories[("uni",r)] = hu
            models[("joint_fixed_head",r)] = Model(c, [r], copy(joint.W restricted to [r]))
        oracle = ORACLE_RACE(W0, joint.W, Dtr, M, delta, c)
        results = {}
        for name, model in models:
            for split, data in {train:Dtr, validation:Dva, test:Dte}:
                predictions = PREDICT(model, data with labels and latent fields removed)
                results[(name,split)] = METRICS(predictions, data, eval_margin)
        return {status:OK, models:models, histories:histories, results:results,
                oracle:oracle, data:{train:Dtr, validation:Dva, test:Dte}}
    catch Failure as e: return FAILED(e.reason)
```

The caller exposes final models at the declared horizon, matching the theoretical setup; it does not select a test-best epoch. For an oracle trace, let $q=4,\beta=1,n=2$, with one both-sufficient class-one row having target coefficients $(1,2)$ and another row of a different class. Then $d_{11}=1/2,d_{12}=8$. Initial alignments $(0.2,0.1)$ produce weighted scores about $(0.1414,0.2828)$, so modality two wins at $\delta=0.1$, although its raw alignment is smaller. `RUN_ORIGINAL` records that class's initial and final alignments without passing the winner to `FIT`. Replacing the denominator with the number of sufficient class-one rows rescales these moments, and using raw alignment reverses the prediction. A class with no both-sufficient examples returns `UNDECIDED`; it contributes no fabricated estimate of $p_r$.

The margin metric deliberately differs from deployment accuracy. For logits $(2,2)$ and true class one, smallest-index prediction is correct, tie-inclusive error is one, and positive-margin error is zero. Reporting only deployment accuracy would not check the source's tie-inclusive training statement.

## Use and adapt the method

### Mapping to a new task

| Situation | What can be reused | What needs to change or cannot be concluded |
|---|---|---|
| Paired synthetic vectors with known dictionaries | Exact learner, generator family, class alignment, original and unimodal callers | State finite coefficients and coupling; do not claim asymptotic certification from a small simulation |
| Paired audio/video or image/text classification | Joint versus unimodal comparison and frozen-representation probe design | Deep encoders, preprocessing, trained heads, optimizer, and tuning are empirical choices outside the theorem |
| Existing pretrained branches | A comparison with branch-specific supervision or teachers | Gaussian initialization race assumptions do not apply; preserve pretrained weights and re-establish optimizer/feature-scale choices |
| Cross-attention or nonlinear early fusion | General question of incomplete feature use | No separate additive branch logit or latent dictionary is given; first define a defensible branch reference and gradient ownership. A universal port is not supplied. |
| Inputs whose modalities do not refer to the same labeled object | None of the paired training objective without a new supervision definition | Pairing independent records by row number is invalid, even if tensors have matching sizes |

Feature normalization, scaling input vectors, changing $m$, or averaging branch logits changes preactivations, activation regime, logits, and gradients. These are structural changes to the studied dynamics, not harmless presentation choices. Unequal raw dimensions are already supported by separate $d_r$; unequal numbers of neurons per class or learned fusion parameters require a different model specification and proof.

### Fresh probes: a separate empirical question

Appendix C freezes a jointly learned encoder and trains a **new** linear classifier. The theoretical branch readout instead keeps $C$ fixed. The following portable probe applies to the shallow encoders reconstructed above and uses full-batch gradient descent, not the appendix's AdamW recipe. It can test whether more information is linearly accessible than the fixed head uses; it does not reproduce the paper's Transformer experiments. A deep-model port must supply a concrete feature extraction layer, preprocessing, and evaluation-mode buffer policy before use. The code below has no such buffers or dropout.

The probe receives immutable cached features in class-major/neuron-minor order, an explicit positive rate and update count, and no hidden standardization. Its zero affine-head initialization is deliberate: frozen, unequal features can immediately produce unequal class-weight gradients. This choice would not be a suitable way to promise nonzero first-step encoder gradients in a jointly trained zero-head network.

```text
CACHE_FEATURES(model, r, rows):
    require r in model.R
    table = []
    for row in rows:
        (_, _, h, _) = FORWARD(model.W, [r], row.X, model.c)
        table.append({id:row.id, feature:flatten_class_then_neuron(h[r]), y:row.y})
    return immutable_copy(table)

FIT_PROBE(model, r, train, steps, eta):
    require steps is positive integer and finite(eta) and eta > 0
    H = CACHE_FEATURES(model, r, train)
    require length(H) > 0
    K = model.c.K; width = K * model.c.m
    A = zeros([K,width]); b = zeros(K)
    for t in 1..steps:
        GA = zeros_like(A); Gb = zeros_like(b)
        for row in H:
            (p, _) = PROB_AND_CE(A @ row.feature + b, row.y)
            v = p - one_hot(row.y, K)
            GA += outer(v, row.feature) / length(H); Gb += v / length(H)
        candidate_A = A - eta * GA; candidate_b = b - eta * Gb
        assert_finite(GA, Gb, candidate_A, candidate_b)
        A = candidate_A; b = candidate_b
    return {encoder:copy(model), branch:r, A:A, b:b}

PROBE_PREDICT(probe, inputs):
    validate_unique_ids_and_inputs(inputs, [probe.branch], probe.encoder.c)
    predictions = []
    for row in inputs:
        (_, _, h, _) = FORWARD(probe.encoder.W, [probe.branch], row.X, probe.encoder.c)
        f = probe.A @ flatten_class_then_neuron(h[probe.branch]) + probe.b
        (p, _) = PROB_AND_CE(f, NONE)
        predictions.append({id:row.id, logits:f, probabilities:p,
                            label:smallest_index_attaining_maximum(f)})
    return predictions

COMPARE_PROBES(original_result, probe_steps, probe_eta):
    try:
        require original_result.status == OK
        out = {}; probes = {}
        for r in [1,2]:
            for source in ["joint", ("uni",r)]:
                model = original_result.models[source]
                probe = FIT_PROBE(model, r, original_result.data.train, probe_steps, probe_eta)
                probes[(source,r)] = probe
                for split in ["validation","test"]:
                    data = original_result.data[split]
                    pred = PROBE_PREDICT(probe, data with labels and latent fields removed)
                    out[(source,r,split)] = METRICS(pred, data, 0)
        return {status:OK, probes:probes, results:out}
    catch Failure as e: return FAILED(e.reason)
```

A small probe trace shows why this is a separate question. With two training features $(1,0)$ and $(0,1)$, labels one and two, and a zero two-class affine head, mean cross-entropy gives $G_A=[[-1/4,1/4],[1/4,-1/4]]$ and zero bias gradient. A positive step produces opposite class weight rows, and `PROBE_PREDICT` classifies the two features correctly. The encoder remains unchanged. Reading off the original fixed $C$ instead of applying the fitted `A,b` would miss the operation being tested. This local case uses two feature coordinates; zero additional coordinates embed it in a larger feature table.

### Two bounded changes to the learning procedure

**Auxiliary branch cross-entropy.** Add $\lambda_r L_r$ to the joint objective using the same branch logits and weights. Then branch $r$ receives the joint residual plus $\lambda_r(\operatorname{softmax}(b^r)-e_y)$. No teacher, new encoder, head, or stop-gradient is needed. All random weights retain their original initialization. A nonzero auxiliary residual reaches an already active weak neuron on the first update even when the joint residual is tiny. It can also demand fitting noise in a genuinely poor branch, conflict with joint accuracy, and change the effective optimization scale. The code in `FIT` expands this exact change; it is not post-backward gradient modulation and not a new method claimed by this paper.

**Unimodal pretraining followed by joint training.** Train each original branch separately for $s_0$ updates, copy those weights into the joint model, and use the remaining $T-s_0$ joint updates. At the transition, the joint logits are exactly the sum of the two pretrained branch logits. No rescaling or reset occurs; the combined function generally differs from either single branch's function. Plain gradient descent has no momentum to transfer. Replacing it by AdamW would require an explicit policy for moments and schedule clocks; that is not silently inherited here. The final joint stage can still erase a useful branch, so its horizon must be included in the comparison.

The finite recipe list below is generated before candidate test evaluation and includes the plain baseline. It is a bounded tutorial proposal: rate multipliers $\{0.5,1,2\}$ around the predeclared reference rate, symmetric auxiliary coefficients $\{0.1,0.2\}$, and pretraining fractions $\{1/4,1/2\}$, rounded down and clamped to a valid positive stage. Duplicate recipes are removed, and staged recipes are omitted when $T=1$. At most 15 recipes remain. Symmetric coefficients are a limited search choice, not a demand for equal branch performance; asymmetric coefficients would require a separately declared search budget. Choose the reference rate using a training/validation pilot, then freeze it before this study; this pilot is not supplied as an automatic theorem parameter selector.

Every recipe uses the same initial joint weight snapshot and the same branch-update count $T$. For staged training, each branch receives $s_0+(T-s_0)=T$ updates; branch forward/backward work is comparable, but pretraining computes separate softmaxes, and auxiliary losses add softmax work. This is an update-budget control, not a measured equality of wall time. Selection uses final-horizon validation cross-entropy, breaking ties by recipe order; all candidate test comparisons occur only after the selected recipe is fixed. Increasing an auxiliary coefficient changes the residual and objective scale, so it is paired with the same bounded rate sweep used for plain training. The schedule is constant with no warmup or decay, matching the shallow update; rate, coefficient, and stage length are tuning variables, not published defaults or universal recommendations.

```text
BUILD_RECIPES(eta_base, T):
    require finite(eta_base) and eta_base > 0 and T is positive integer
    recipes = []
    for multiplier in [0.5,1,2]:
        eta = multiplier * eta_base; assert_finite(eta); require eta > 0
        proposed = [{kind:"plain", eta:eta}]
        for value in [0.1,0.2]:
            proposed.append({kind:"auxiliary", eta:eta, lambda:{1:value,2:value}})
        if T >= 2:
            for fraction in [0.25,0.5]:
                pre_steps = min(T-1, max(1, floor(fraction*T)))
                proposed.append({kind:"staged", eta:eta, pre_steps:pre_steps})
        for recipe in proposed:
            if recipe not equal to any record already in recipes: recipes.append(recipe)
    return recipes

RUN_ADAPTATIONS(c, W_common, train, validation, test, recipes, T):
    try:
        validate_disjoint_labeled_sets(train, validation, test, c)
        require T is positive integer and length(recipes) > 0
        require recipes contains a plain recipe
        validate_weights(W_common, [1,2], c)
        candidates = []; best_index = NONE; best_ce = +infinity
        for index, recipe in recipes in declared order:
            require recipe.kind in ["plain","auxiliary","staged"]
            require finite(recipe.eta) and recipe.eta > 0
            W = copy(W_common); stage_history = {}
            if recipe.kind == "staged":
                require 1 <= recipe.pre_steps < T and recipe.pre_steps is integer
                for r in [1,2]:
                    (branch, hr) = FIT(W restricted to [r], [r], train,
                                      recipe.pre_steps, recipe.eta, {r:0}, c)
                    W[r] = copy(branch.W[r]); stage_history[r] = hr
                remaining = T - recipe.pre_steps; lambda = {1:0,2:0}
            else:
                remaining = T
                if recipe.kind == "auxiliary": lambda = copy(recipe.lambda)
                else: lambda = {1:0,2:0}
            (model, history) = FIT(W, [1,2], train, remaining, recipe.eta, lambda, c)
            pred = PREDICT(model, validation with labels and latent fields removed)
            score = METRICS(pred, validation, 0)
            candidates.append({recipe:copy(recipe), model:model, validation:score,
                               history:history, pretraining:stage_history})
            if best_index == NONE or score.mean_ce < best_ce:
                best_index = index; best_ce = score.mean_ce
        chosen = copy(candidates[best_index].model)
        test_results = {}
        for index, item in candidates:
            pred = PREDICT(item.model, test with labels and latent fields removed)
            test_results[index] = METRICS(pred, test, 0)
        return {status:OK, selected_recipe:copy(recipes[best_index]), model:chosen,
                validation_records:candidates, test_results:test_results,
                selected_test_predictions:PREDICT(chosen, test with labels and latent fields removed)}
    catch Failure as e: return FAILED(e.reason)

RUN_PORTABLE_STUDY(original_arguments, probe_steps, probe_eta, adaptation_stream):
    original = RUN_ORIGINAL(original_arguments expanded by field name)
    if original.status != OK: return original
    probes = COMPARE_PROBES(original, probe_steps, probe_eta)
    if probes.status != OK: return probes
    try:
        common = INITIALIZE(original_arguments.c, [1,2], adaptation_stream)
        recipes = BUILD_RECIPES(original_arguments.eta, original_arguments.T)
        changed = RUN_ADAPTATIONS(original_arguments.c, common,
                    original.data.train, original.data.validation, original.data.test,
                    recipes, original_arguments.T)
        if changed.status != OK: return changed
        return {status:OK, original:original, probes:probes, adaptations:changed,
                deployable_model:changed.model}
    catch Failure as e: return FAILED(e.reason)
```

The original and adaptation suites are separate experiments; the plain adaptation candidate shares its start with other adaptation candidates, not with the original suite's independently initialized comparators. The selected `model` is directly consumable by `PREDICT` on new unlabeled paired objects. Probe models instead use `PROBE_PREDICT` and a single branch. No labels, oracle flags, dictionaries, or recipe selection occur at inference.

An auxiliary-gradient trace isolates the intended change. Suppose a binary example's joint logits differ by 10 in favor of its true class, but the weak branch has equal logits and a positive local derivative of $1/4$. Its joint target residual is about $-0.0000454$; adding an auxiliary coefficient of $0.2$ changes that residual to about $-0.1000454$, before multiplication by the same derivative and input. `FIT` therefore changes that active neuron's update immediately. If its derivative is zero, both updates remain zero. This establishes a local gradient effect, not improved generalization.

For the transition trace, if pretraining returns branch logits $(2,0)$ and $(0,1)$ on one object, the first joint forward returns $(2,1)$ before any new step. Averaging them would return $(1,0.5)$ and change cross-entropy gradients. A staged recipe with $T=5,s_0=2$ performs two separate updates per branch and three joint updates, then supplies its final model to validation selection. There is no untrained newly inserted layer or unconsumed checkpoint.

## Specific limits and candidate improvements

The most direct candidate improvement is auxiliary supervision when a branch has predictive information but its joint residual has vanished. Start with a bounded validation comparison that includes zero coefficients, modest positive coefficients, and a small learning-rate sweep shared in size with the baseline. Reject the change if joint validation/test quality falls, if it merely changes confidence without correcting labels when accuracy is the target, or if added branch accuracy comes from fitting label noise. Compare at matched update count and account for extra loss/selection work. Do not tune toward equality of branches merely because the mechanism is called competition.

Pretraining is more suitable when early feature discovery appears to be the bottleneck. Compare several predeclared stage lengths, including no pretraining, with the same total per-branch updates and preprocessing. Measure branch quality immediately before fusion and after the final joint stage. Improvement only before fusion followed by degradation identifies a retention problem that longer pretraining alone does not resolve. Teacher matching is a distinct candidate with extra reference training and a feature-target interface; the [Uni-Modal Teachers study](umt-2023-unimodal-feature-learning.md) supplies that implementation and its limits.

The fixed-head model has no learned cross-modal interaction beyond adding branch logits. A task requiring a nonlinear combination of the modalities may need a different fusion architecture; preserving independent branch predictiveness is not sufficient. Conversely, a modality may be noisy, unavailable at deployment, or useful only on rare subgroups. Universal branch-strengthening can harm the main task. A missing input cannot be safely replaced by zeros and called the same deployment distribution without an explicit missingness policy and evaluation; such a policy is not supplied here.

The oracle is restricted by information access. Unknown dictionaries, overlapping correlated features, or pretrained representations remove its literal meaning. Frozen probes are operational alternatives, but a weak probe can understate available information and a stronger probe can introduce different capacity and tuning. A matched reference probe on independently learned features and a fixed-head comparison narrow that ambiguity; neither proves that a particular initialization race caused the deficit.

Numerical limits matter near the origin: very small $\sigma_0$, large $q$, or low precision can underflow the polynomial derivative, creating exact zero gradients where the proof studies tiny nonzero ones. Large data or input norms can overflow accumulators. The pseudocode rejects nonfinite values rather than silently clipping, because clipping or rescaling changes the dynamics. Float64 and small analytic traces are useful checks for a future finite illustration, but cannot supply the hidden asymptotic constants. A practical mixed-precision deep-model port is a separate recipe.

One original joint update requires work proportional to $nKm(d_1+d_2)$ and parameter storage proportional to $Km(d_1+d_2)$, plus gradient/candidate copies. Streaming can reduce activation memory while preserving one full-batch update. Both unimodal comparisons add roughly another joint update's branch work per horizon. Frozen feature tables cost $nKm$ entries per branch and each dense probe step costs order $nK^2m$; four probes and recipe search are material overhead. Prediction uses the active encoders and fixed sums; auxiliary losses and oracle computations add no inference work. The data generator also stores latent diagnostic fields, which are unnecessary and excluded in deployment artifacts.

## Remaining gaps and sources

The bibliographic record is [PMLR 162:9226–9259, ICML 2022](https://proceedings.mlr.press/v162/huang22e.html). The supplied 34-page conference PDF includes Appendices A–C. The [March 2022 arXiv record](https://arxiv.org/abs/2203.12221) describes a 41-page preprint; it is a different revision and was not substituted for the supplied proof. The supplied filename abbreviates authors and is not the bibliographic authority.

No authenticated original code was located through the paper, PMLR page, author publication pages, targeted web searches, and the parent's GitHub repository searches recorded in source inspection. That is a bounded access result, not proof that no code exists. There is no release commit or implementation function to pin. The report instead pins the supplied/official document identities and labels all completion choices. Exact deep-model preprocessing, initialization/pretraining, training duration for every setting, probe tuning, seeds, optimizer details, and private dataset access remain insufficient for exact empirical reproduction. These missing details limit empirical fidelity, not the explicit shallow-model algorithm.

Source discrepancies include inconsistent illustrative/proof parameters, unnormalized probability in an appendix line, an incorrect random-guessing comparison, a finite inequality stronger than displayed asymptotic bands, and under-specified dependence. They are retained as limitations rather than fixed by undocumented new assumptions. No new empirical evidence establishes that the proposed improvements work. The final review distinguishes document completeness from implementation success and measured benefit.

## Review status

The report follows the per-paper extraction workflow, with original source inspection and separate restricted algorithm-first independent reviews. Until that file records PASS for this report's exact hash, review remains pending. No training, paper-code execution, skill change, or publication is claimed.
