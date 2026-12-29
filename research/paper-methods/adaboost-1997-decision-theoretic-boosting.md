# Hedge and AdaBoost for allocation, classification and regression

**Choose what receives weight before choosing a learner.** Hedge needs losses for every option after each decision. Adaptive boosting (AdaBoost) instead asks a new learner to do well where its predecessors struggled. Binary classification and the first multiclass method weight examples. The second multiclass method weights comparisons against specific wrong labels. Regression weights thresholds within each example. If a learner accepts only one weight per row, the last two methods need a different fitting routine.

Yoav Freund and Robert E. Schapire's [author manuscript](https://www.schapire.net/papers/FreundSc95.pdf) is dated 19 December 1996 and appeared in the [Journal of Computer and System Sciences](https://doi.org/10.1006/jcss.1997.1504) in 1997. Page numbers below follow the supplied manuscript. Its strongest operational result is a bound computed from the errors actually obtained during fitting. Select the number of learners using a separate estimate of the cost of mistakes on new examples.

## What changed

[Littlestone and Warmuth](https://tr.soe.ucsc.edu/sites/default/files/technical-reports/UCSC-CRL-91-28.pdf), §§5–6, already combined binary advice probabilistically and discounted poor predictions on every trial. For binary experts, predicting 1 with the weight fraction recommending 1 and multiplying the weights of mistaken experts by $\beta$ is a special case of Figure 1. Hedge allows an arbitrary vector of bounded losses, even one chosen after seeing the allocation. This generality can cost a looser bound on a particular game.

Earlier [boosting by majority](https://doi.org/10.1006/inco.1995.1136) repeatedly changed the sampling distribution and gave the resulting rules equal votes. The [binomial weights](https://cseweb.ucsd.edu/~yfreund/papers/brownboost.pdf#page=4) depend on how often a row has been classified correctly, how many votes remain and a presumed advantage over guessing. The weight reflects how likely the next vote is to decide a majority under that model. AdaBoost measures a fresh advantage each round. That measurement determines both the next training distribution and the influence of the rule at prediction time.

The five figures specify algorithms. They show no experiments. Figure 1 uses options as coordinates and the environment supplies losses. In Figures 2–5 the coordinates become training questions, each round supplies one fitted rule, and **correctness** plays the role of the online loss. Discounting high correctness increases the *relative* mass of unresolved questions. None of these updates differentiates through a previous fit. In [gradient boosting](gradient-boosting-2001-greedy-function-approximation.md), fitting a direction to loss derivatives and estimating its step can require a different learner altogether.

## Hedge and its callers

The learner commits to a decision before seeing the round's outcome. For bounded payoffs, use a fixed affine transformation to losses. For example, if a unit wager pays $g$ in $[a,b]$ with $b>a$, the loss is $(b-g)/(b-a)$. A fixed stake makes this transformation comparable across races. Changing the range each round changes which rounds matter.

**Inputs.** Choose exactly one mode from `direct`, `discrete`, `point`, `squared_point` and `portfolio`. The prior $D$ is a probability vector over $N\ge1$ fixed identities and $T\ge1$ is the horizon. All inputs and outputs have finite entries and declared shapes. Remove zero-prior identities from arithmetic, keep their original indices and return zeros for them in a full allocation. All sums over active entries use their original indices. A single active option always receives 1. Positive integers specify counts and horizon unless zero is explicitly allowed. Natural logarithms are used throughout. `normalize` divides nonnegative entries by their positive total. `softmax` subtracts the maximum, exponentiates and normalizes over all entries. Use exact arithmetic in the specification. In finite precision check ranges, denominators and finite results before use. Recompute in higher precision if a positive mass vanishes or a comparison is unresolved. Fail without committing the attempted round if still unresolved.

**Inputs.** Each round supplies a public context, advice $E$ and then feedback for the issued decision. For discrete actions $E$ has one probability row per expert over the same ordered actions, and the feedback $v$ gives each action's loss in $[0,1]$. For points the rows and outcome are vectors in the Euclidean unit ball. For portfolios the rows are asset fractions summing to one and the outcome has gross returns in $[1/B,B]$ for fixed $B>1$. Direct allocation receives the entire vector of option losses in $[0,1]$. `run` identifies one allocation sequence. Fresh runs have distinct identifiers. Use an external interface that accepts an idempotency key, meaning that a repeated request for the same key cannot apply the decision twice. A durable record keyed by `(run,t)` stores the public context, advice snapshot, distribution and decision before dispatch, then the complete feedback when available. `issue_once` sends or reconciles the stored request under that key, returns its saved feedback or waits. A pending request keeps its inputs intact. Reject conflicting records. Without this interface an uncertain external effect requires reconciliation before resumption. The environment may inspect the distribution. It cannot condition on a private action sampled from it if an expected-loss interpretation is required.

```text
hedge(run, D, T, mode, beta, multiplier):
    I = indices with D[i] > 0
    if beta is automatic:
        require D uniform on I
        L = supplied positive upper bound on best active cumulative loss, or T
        beta = 1 / (1 + sqrt(2 * log(size(I)) / L))
    require 0 < beta <= 1 and multiplier in {power, chord}
    z = log(D[I])
    total = 0
    for t in 1..T:
        p = softmax(z)
        key = (run,t)
        if key already exists:
            context,E = saved context and advice at key
            require saved distribution at key == p
        else:
            context = current public context
            E = frozen current advice on I, or empty for direct
        check context, E, p against declared domains
        if mode == direct: decision = expand p by original index with zero elsewhere
        else: decision = sum_i p[i] * E[i]
        check decision belongs to the requested action space
        if key already exists: require saved decision at key == decision
        else: persist pending (key,context,E,p,decision)
        v = issue_once(key)
        check v against the feedback domain for this mode
        if mode == direct: loss = v[I]
        if mode == discrete: loss[i] = dot(E[i], v) for i in I
        if mode == point or mode == squared_point:
            r = 1 if mode == point else 2
            loss[i] = (norm(E[i] - v) / 2)^r for i in I
        if mode == portfolio:
            loss[i] = (log(B) - log(dot(E[i], v))) / (2 * log(B)) for i in I
        require each loss in [0,1]
        charged = dot(p, loss)
        if multiplier == power: next = z + log(beta) * loss
        else: next = z + log(1 - (1-beta) * loss)    # elementwise
        check next, softmax(next), total + charged
        commit z = next, total = total + charged, completed = t
    return recorded decisions, total, expand softmax(z) by original index
```

The supplied loss vector for letter prediction is zero on the observed letter and one elsewhere. In a matrix game it is the observed column. With one pure expert per action, $E$ is the identity. Against paper in rock–paper–scissors, Figure 1 with a uniform prior and $\beta=1/4$ charges $(1+1/2+0)/3=1/2$. The next distribution on rock, paper and scissors is $(1,2,4)/7$. A randomized play uses the **distribution** just issued. Feeding back only the chosen action's payoff leaves two updates unknown. For a finite game with every pure action represented and given positive prior, expected average loss against the realized sequence is at most the game value plus the average regret allowance. The best fixed action on that sequence is no worse than the minimax mixture. The support must at least contain a minimax mixture. With zero mass on the only action that always incurs zero loss and all other actions always losing one, the comparison to the full game fails. This says nothing about how an opponent would have reacted to different decisions.

Two experts predicting 0 and 1 with equal weights give a randomized binary error of $1/2$ on outcome 1. The deterministic point midpoint on the same inputs has squared error $1/4$, below the experts' mean of $1/2$. On the unit ball the corresponding scaled losses are $1/16$ and $1/8$. For convex losses Hedge charges the latter mixture and upper-bounds the loss of the averaged action by convexity. For portfolio fractions the same argument applies to negative log return. The two equal pure assets with returns $(2,1/2)$ at $B=2$ earn a gross return of $1.25$ together, with expert losses 0 and 1. A nonconvex decision set can make the average infeasible.

**How hard to discount.** For fixed $0<\beta<1$, loss $\ell$ and multiplier $U(\ell)$, §2 permits $\beta^\ell\le U(\ell)\le1-(1-\beta)\ell$. The code implements both extremes. At $\ell=1/2$ and $\beta=1/4$, they give $1/2$ and $5/8$. The upper limit bounds the total remaining mass by $\exp(-(1-\beta)L_H)$, where $L_H$ is cumulative charged loss. The lower limit leaves at least $D(S)\beta^{\max_{i\in S}L_i}$ on any positive-prior subset $S$ with cumulative option losses $L_i$. Hence

$$
L_H\le\frac{-\ln D(S)+\ln(1/\beta)\max_{i\in S}L_i}{1-\beta}.
$$

For $n$ equally weighted active options and a valid upper bound $\bar L$ on the best loss, the automatic choice gives excess at most $\sqrt{2\bar L\ln n}+\ln n$ (Lemma 4, Equation 11). A guessed small bound makes discounts stronger and can invalidate that particular excess guarantee. The fixed-factor inequality still applies. A very small prior also costs extra loss in the comparison. Figure 1 includes $\beta=1$, which never changes the distribution, and 0, which may eliminate all mass. The implementation rejects 0. The logarithmic formulas need interior values. With one option the excess is zero directly.

Theorem 3 and Appendix A concern bounds $c\min_iL_i+a\ln N$ valid for every strategy count and sequence. For a given interior $\beta$, no such bound can strictly improve both coefficients $\ln(1/\beta)/(1-\beta)$ and $1/(1-\beta)$. The proof uses distributions over $K$ actions and unit-vector loss columns, the discrete caller above. Uniform advice over vertices gives the same average exponential factor $1-(1-\beta)/K$ in each column, while some component of any decision is at least $1/K$. A sign matters here. Combining Equations 28–30 gives $1/[K\log_\beta(1-(1-\beta)/K)]$. With numerator $\ln(1/\beta)$ the denominator must be $-K\ln(1-(1-\beta)/K)>0$. Equations 31–32 omit the minus sign in both the manuscript and [journal page 138](https://cim.mcgill.ca/~dmeger/mrlRead/papers/Boosting/AdaOrig.pdf#page=20). The corrected denominator tends to $1-\beta$, consistent with Theorem 3 when applying Vovk's result as stated there. It does not rule out improvements for a restricted decision problem.

## One update, four different kinds of question

Let $P$ be the unknown law of examples. $D$ now means the initial distribution on a **fixed sample**, ordinarily uniform. The current distribution changes during fitting. A weak learner is a procedure asked to find a useful predictor under that distribution. The paper leaves the choice open. The implementations below include a finite search so that no learning oracle needs to be guessed.

| Method | Coordinate receiving mass | Error on that coordinate | What survives for prediction |
| --- | --- | --- | --- |
| Binary, Figure 2 | Row $i$ | Absolute difference between score and bit | Score function and vote |
| AdaBoost.M1, Figure 3 | Row $i$ | Wrong class indicator | Label function and vote |
| AdaBoost.M2, Figure 4 | Row $i$, rival $c\ne y_i$ | $(1-h(x_i,y_i)+h(x_i,c))/2$ | All class scores and vote |
| AdaBoost.R, Figure 5 | Row $i$, threshold $u$ | Disagreement of two threshold tests | Scalar function and vote |

For coordinate errors $e_j\in[0,1]$ and normalized masses $p_j$, set $\epsilon=\sum_j p_j e_j$, with an integral for continuous thresholds. For an interior error use

$$
\beta=\frac{\epsilon}{1-\epsilon},\qquad
a=\ln(1/\beta),\qquad
w'_j=w_j\beta^{1-e_j}.
$$

Equations 15–20 explain why this choice serves two purposes. A vote mistake requires at least half the corresponding weighted error in the binary reduction. Bounding the remaining mass by the chord and comparing it with the mass of those mistakes yields a factor $(\epsilon+(1-\epsilon)\beta)/\sqrt{\beta}$. Its minimum **holding this round's error fixed** occurs at the stated ratio. This choice discounts easy questions more when the error is smaller and gives a more reliable rule more influence. Optimizing it does not optimize future fitting errors independently.

Write $B_T=\prod_{t=1}^T2\sqrt{\epsilon_t(1-\epsilon_t)}$. Theorems 6 and 10 bound binary and M1 training error under $D$ by $B_T$. Theorem 11 gives $(K-1)B_T$ for M2 with $K$ classes. Theorem 12 gives $B_T$ for the original weighted mean squared error of AdaBoost.R. A bound greater than one is uninformative. With $\gamma_t=1/2-\epsilon_t$, $B_T\le\exp(-2\sum_t\gamma_t^2)$. If $\gamma_t\ge\gamma>0$, $\lceil\ln(1/\delta)/(2\gamma^2)\rceil$ rounds suffice for $B_T\le\delta$ with $0<\delta<1$. No estimate of $\gamma$ is needed for the adaptive update. These are empirical guarantees for the specified adaptive steps. Use M1 with errors below half for the strict condition of Theorem 10. Restricting the learner, labeling errors and repeated use of a validation set affect what to expect on new data.

## Fit a rule for the current distribution

**Inputs.** Keep the original indices $I$ with $D_i>0$, their features $X_i$ and labels $y_i$. Equal feature values do not merge row identities. The modes `binary`, `M1`, `M2` and `R` use bits, ordered class identifiers, ordered class identifiers and values in $[0,1]$ respectively. $K\ge2$ for multiclass. Each candidate is a frozen function of features alone. Its output is a number in $[0,1]$ for binary or R, a class for M1, or $K$ entries in $[0,1]$ for M2. Scores need not sum to one. Index scores by class identifier and break ties in the declared class order, even when class identifiers are numeric. Use a finite nonempty ordered list, allowing reuse across rounds. Ties in minimization or maximization take the first item. `D`, the label order, the feature representation and the candidate order stay fixed.

**Primitives.** In a concrete build, `partitions` is an ordered list of functions of features. Each defines a leaf identifier for every future input, with a fixed route for missing features. A constant partition and each permitted single-feature split are simple starts. A finite set of hard label assignments to leaves gives M1 or binary candidates. A finite grid in $[0,1]$ gives fractional binary or regression leaf values. For M2, `leaf_rules` builds one function per partition using the current row probabilities $p$ and conditional rival probabilities $q$. Fixed supplied M2 functions may also be searched. Independent validation rows never enter construction.

```text
leaf_rules(partitions, X, y, I, p, q, classes):
    rules = []
    for g in partitions:
        for leaf b in range of g:
            for c in classes:
                d = 0
                for i in I with g(X[i]) == b:
                    if c == y[i]: d -= p[i]
                    else: d += p[i] * q[i,c]
                value[b,c] = indicator(d < 0)
        append frozen function x -> copy(value[g(x), :]) to rules
        # Freeze a separate copy of this table and g for each rule.
    return rules

questions(mode, h, X, y, I, classes):
    for i in I:
        s = h(X[i])
        check output shape and domain
        if mode == binary: e[i] = abs(s - y[i])
        if mode == M1: e[i] = indicator(s != y[i])
        if mode == M2:
            for c in classes except y[i]:
                e[i,c] = (1 - s[y[i]] + s[c]) / 2
    return e
```

For a leaf, the part of the M2 objective depending on class $c$ is linear in that class score with coefficient $d_c/2$ (Example 5). Thus the minimizing score is one exactly when $d_c<0$. The negative entry for the true class is a computational device. It never enters a probability distribution. With uniform rivals and class frequencies $(0.45,0.40,0.15)$ in a single leaf, the coefficients before halving are $(-0.175,-0.10,0.275)$. The returned vector $(1,1,0)$ has pseudo-loss $0.3625$, yet every constant hard label has error at least $0.55$. The first class wins a tied single-rule vote. Changing the class order changes that prediction, not the pseudo-loss.

### Finite training questions

**Definitions.** Set $T\ge1$. `base` contains fixed candidates and `partitions` is used only for M2. The combined candidate list must be nonempty each round. `draws` is zero for direct weighting. A positive integer requests an independent sample with replacement for fitting only. Draw row indices from $p$ using saved random state. The optional `pairs` flag instead requests direct draws of M2 pairs from $W$, with both their row and rival identities preserved. Positive draws and M2 are required for this flag. Preserve multiplicities. `fixed_gap` is absent for adaptive boosting. A value $\gamma\in(0,1/2]$ requests the separate fixed-factor binary comparison. `rate` is 1 except in the proposed binary shrinkage comparison where $0<\text{rate}\le1$. `uniform_fit` requests the direct M2 comparison with uniform rival weights during candidate fitting only. A model is an ordered sequence of frozen functions and positive vote weights. All stored models are immutable. A terminal zero-error model also carries a flag `perfect`, false for ordinary votes. An empty usable sequence returns `no_model`. In adaptive mode a zero-error round replaces the active sequence with that function alone and stops. Keep previous prefixes separately for validation.

```text
fit_finite(mode, D, X, y, classes, base, partitions, T, draws, fixed_gap, rate, pairs=false, uniform_fit=false):
    require mode in {binary, M1, M2}
    require mode == binary or (fixed_gap absent and rate == 1)
    require fixed_gap absent or rate == 1
    I = indices with D[i] > 0
    if pairs: require draws > 0 and mode == M2
    if uniform_fit: require draws == 0 and mode == M2
    if mode == M2:
        J = all (i,c) with i in I and c != y[i]
        z[i,c] = log(D[i]) - log(K-1) for (i,c) in J
    else:
        J = I
        z[i] = log(D[i]) for i in I
    model = []
    history = []
    for t in 1..T:
        W = immutable softmax(z) over J
        if mode == M2:
            p[i] = sum over c != y[i] of W[i,c]
            q[i,c] = W[i,c] / p[i] for (i,c) in J
        else: p = W
        r = copy(p)    # mutable fitting counts never change W
        if pairs:
            ids = categorical(W, draws, replacement=true)
            F[i,c] = count(ids == (i,c)) / draws for (i,c) in J
            r[i] = sum over c != y[i] of F[i,c]
            qfit[i,c] = F[i,c] / r[i] if r[i] > 0 else q[i,c] for (i,c) in J
        else:
            if draws > 0:
                ids = categorical(p, draws, replacement=true)
                r[i] = count(ids == i) / draws for i in I
            if mode == M2:
                qfit = uniform over rivals of each row if uniform_fit else q
                F[i,c] = r[i] * qfit[i,c] for (i,c) in J
            else: F = r
        candidates = copy(base)
        if mode == M2:
            extend candidates with leaf_rules(partitions, X, y, I, r, qfit, classes)
        h = first candidate minimizing dot(F, questions(mode,candidate,X,y,I,classes))
        e = questions(mode,h,X,y,I,classes)
        eps = dot(W,e) over J
        if fixed_gap present:
            require eps <= 0.5 - fixed_gap
            a = 1
            log_factor = log(1 - fixed_gap)
        else:
            if eps > 0.5 and mode == M1: break
            if eps > 0.5:
                old = h
                h = frozen function x -> 1 - old(x)    # bind old by value
                e = questions(mode,h,X,y,I,classes)
                eps = dot(W,e)
            if eps == 0:
                require e[j] == 0 for all j in J
                model = [(h,1)] with perfect=true
                record terminal (t,model) in history
                break
            if eps == 0.5:
                commit attempt t and advanced draw state, leaving model and z unchanged
                continue
            require 0 < eps < 0.5
            a = rate * (log(1-eps) - log(eps))
            log_factor = -a
        next[j] = z[j] + (1 - e[j]) * log_factor for j in J
        check a, next, softmax(next), cumulative vote and frozen outputs
        commit z = next, model = model followed by (h,a), t and draw state
        append (t,model) to history
    return history, model if nonempty else no_model
```

The finite search is a transparent implementation choice. Exhaustively assigning $G$ possible outputs to $b$ leaves can cost $G^b$ evaluations. With additive fitting losses, optimize each leaf separately or use Example 5 instead of enumerating its $2^K$ possible score vectors. A restricted grid can lose an advantage available to a richer learner. Direct weighting is the clean first test. Resampling is the paper's fallback on page 12. If draws are $(2,2,3)$ then fitting uses $(0,2/3,1/3)$ on rows 1–3. With $p=(1/2,1/4,1/4)$, a selected rule erring only on row 1 has full error $1/2$, even though it was perfect on the draws. Its vote vanishes. For M2, row resampling retains each conditional distribution. Direct pair sampling is the separate method in the authors' [1996 experiments](https://www.schapire.net/papers/FreundSc96.pdf#page=4), with $N(K-1)$ draws for that option. Two draws of the same pair leave only that rival in the fitting objective for that row. The full-distribution check still considers all rivals. A hard-label classifier alone cannot consume the pair distribution.

**When the measured error is high.** Figure 2 even allows $\epsilon>1/2$. Replacing $h$ by $1-h$ changes $e$ to $1-e$, inverts $\beta$ and flips the sign of the log vote. The centered binary vote stays identical. The new weight multiplier is $\beta^{-e}$ instead of $\beta^{1-e}$, a common ratio of $1/\beta$ that vanishes on normalization. For M2 the same argument applies to each pair. Complementing the score vector and negating its vote adds a common offset to all classes. Figure 4 has no rejection step. M1 cannot identify the correct alternative from one wrong label. Figures 3 and 5 reject a round strictly above half and keep the earlier sequence.

At exactly half the vote is zero. Consume the attempt, since fresh draws may change the next fit. A deterministic unchanged search can stop immediately. The all-zero vote of literal Figure 2 would give label 1 and Figure 5's infimum would be 0. The code reports no useful model instead. At zero error the formulas are singular. The terminal convention chooses the perfect-on-support rule alone, including after complementing at error one. For a perfect terminal binary rule the probability output is its own score. Passing a placeholder vote of 1 to the sigmoid would give less than certainty even on a correctly fitted positive. This convention also defines behavior off support, where no perfect performance or unique limiting decision is implied. The separate fixed-gap route follows §4.2, page 14, with its own $e^{-T\gamma^2/2}$ empirical bound. It does not handle an incorrect presumption about the gap.

**What the pair loss buys.** For a given rival, imagine drawing a bit for each of the two scores, choosing the one whose bit is higher and tossing a fair coin for ties. The probability of choosing the rival is half of one minus the difference in scores. Actual training uses that expectation. In a three-class row with target A and scores $(1,1,0)$, B and C incur errors $1/2$ and 0. With just this row and equal initial rival weights, $\epsilon=1/4$. The next ratio of B to C is $\sqrt{3}$ because the multipliers are $\sqrt{1/3}$ and $1/3$. Thus a learner that can only exclude C gets less credit next time. If a wrong class eventually wins, some pair must be lost or tied. Each such pair began with $D_i/(K-1)$, which explains the extra factor in Theorem 11. In M1 a wrong winner already implies at most half the total vote supported the true label. There is no pair factor.

### Regression by threshold questions

For a threshold $u\in[0,1]$, page 28 maps the label to $\mathbf 1[u\ge y_i]$ and the hypothesis to $\mathbf 1[u\ge h(x_i)]$. They disagree on the interval between $y_i$ and $h(x_i)$. A choice of open or closed ends does not affect the integral. The paper initializes a density proportional to $D_i|u-y_i|$. Its normalizer is $Z=\sum_iD_i(y_i^2+(1-y_i)^2)/2\in[1/4,1/2]$. The mass of disagreement is then $\sum_i D_i(h(x_i)-y_i)^2/(2Z)$. Later updates preserve weight inside each disagreement interval and shrink it outside. Even if two rows acquire the same total mass, they can have different costs for moving a prediction by the same distance.

**Inputs.** Use finite frozen scalar candidates `base` as above and an ordered threshold domain $[0,1]$. The default loss $L(v,y)=(v-y)^2$ is evaluated on prediction first. The alternative of page 31 here requires $L$ bounded in $[0,1]$, continuously differentiable in $v$, zero at $v=y$, decreasing to the target then increasing, allowing flat intervals. Store each nonempty segment as $(i,l,r,z)$, with log coefficient $z$ multiplying $|\partial L(u,y_i)/\partial u|$ for $l<u<r$. Split at the target and all previous predictions. Store only segments with positive integrated mass. `adjacent` returns consecutive endpoint pairs in ascending order without repeats. `logsumexp` computes the logarithm of the sum of exponentials using a common maximum. Normalize globally over rows and segments.

```text
normalize_segments(S, y, L):
    keep = []
    for (i,l,r,z) in S:
        m = abs(L(r,y[i]) - L(l,y[i]))
        if m > 0: append (i,l,r,z,z + log(m)) to keep
    require keep nonempty
    C = logsumexp(last entries of keep)
    result = [(i,l,r,z-C,exp(b-C)) for (i,l,r,z,b) in keep]
    check finite coefficients and positive masses summing to one
    return result

piece_mass(z,l,r,y,L):
    d = abs(L(r,y) - L(l,y))
    if d == 0: return 0    # require a true zero, retry unresolved differences
    m = exp(z + log(d))
    require finite m > 0
    return m

divide(S, h, X, y, L):
    A = []
    error = 0
    for (i,l,r,z,mass) in S:
        v = h(X[i])
        require 0 <= v <= 1
        for (a,b) in adjacent(sorted unique {l,r,clamp(v,l,r)}):
            m = piece_mass(z,a,b,y[i],L)
            if m == 0: continue    # only for a true zero integral
            wrong = (min(y[i],v) <= a and b <= max(y[i],v))
            if wrong: error += m
            append (i,a,b,z,wrong) to A
    return error, A

fit_R(D, X, y, base, T, L):
    raw = []
    for i with D[i] > 0:
        for (l,r) in adjacent(sorted unique {0,y[i],1}):
            append (i,l,r,log(D[i])) to raw
    S = normalize_segments(raw,y,L)
    model = []
    history = []
    for t in 1..T:
        h = first candidate minimizing divide(S,candidate,X,y,L).error over base
        eps, A = divide(S,h,X,y,L)
        require 0 <= eps <= 1
        if eps > 0.5: break
        if eps == 0:
            require no positive-mass disagreement
            model = [(h,1)] with perfect=true
            record terminal (t,model) in history
            break
        if eps == 0.5: break    # deterministic search repeats with unchanged density
        a = log(1-eps) - log(eps)
        proposed = [(i,l,r,z if wrong else z-a) for (i,l,r,z,wrong) in A]
        next = normalize_segments(proposed,y,L)
        check a, cumulative vote and frozen outputs
        commit S = next, model = model followed by (h,a), t
        append (t,model) to history
    return history, model if nonempty else no_model
```

The absolute derivative integrates on each monotone piece to the absolute endpoint difference. For squared loss it contributes a common factor of two, removed by normalization. For another loss the initial normalization constant becomes $C=\sum_i D_i[L(0,y_i)+L(1,y_i)]$. The initial reduced error is the weighted loss divided by $C$. The bound for the final original loss consequently scales by $C$. If $C=0$, every prediction costs zero on the support and the algorithm has no density to learn from. Stop before division. Flat parts may make two unequal predictions equivalent in loss.

For one target $0$ and candidate $1/2$ under squared loss, the normalized density is $2u$. The wrong half-interval has mass $1/4$. The other half has mass $3/4$ and shrinks by $1/3$. After normalization each half has mass $1/2$. The same candidate now has error $1/2$ and the deterministic loop ends with one vote of $\ln 3$ for $1/2$. An implementation keeping only row weights would have learned nothing from the first update. If $L(v,0)=v^4$ the initial error is $1/16$ and the multiplier is $1/15$. This checks that changing the starting density changes a real training decision.

## Predict and choose the length

All inference uses stored functions, votes and preprocessing. No label, training density or final training weight is an input. For binary classification the centered score is $s=\sum_t a_t(2h_t(x)-1)$. Figure 2 returns 1 on a tie. The optional sigmoid in Theorem 9 has probability $\sigma(s)$ since $(2r-1)\sum_t a_t=s$ for the normalized weighted mean $r$. It gives an expected training error bound $B_T/2$ for randomized decisions under the adaptive rule with positive total vote and interior errors. This does not halve the observed hard error or establish calibrated probabilities.

**Definitions.** `predict` receives a nonempty model with finite positive weights. `decision` is `hard` for any mode or `probability` for binary. Use a stable sigmoid for the latter and compare an independent uniform draw in $[0,1)$ with its result to request a random bit. Validate each inference output against its training domain. `select` uses nonempty held-out pairs $V$ excluded from fitting, hard decisions except for expected binary mistakes when requested, and squared error for regression unless an alternative $L$ is specified. Independent validation and evaluation sets use the same feature and label mapping. No history yields `no_model`.

```text
predict(mode, model, x, classes, decision):
    if model empty or no_model: return no_model
    if mode == binary:
        if model.perfect and decision == probability:
            (h,_) = only entry of model
            return h(x)
        s = sum over (h,a) in model of a * (2*h(x)-1)
        if decision == probability: return sigmoid(s)
        return indicator(s >= 0)
    if mode in {M1, M2}:
        score[c] = 0 for every c in classes
        for (h,a) in model:
            v = h(x)
            if mode == M1: score[v] += a
            else: score += a * v
        return first class maximizing score
    pairs = sort [(h(x),a) for (h,a) in model] by prediction ascending
    total = sum of weights in pairs
    running = 0
    for (v,a) in pairs:
        running += a
        if 2 * running >= total: return v

select(mode, history, V, classes, decision, L, query):
    if history empty: return no_model
    best = infinity
    for (t,M) in history in increasing t:
        cost = 0
        for (x,y) in V:
            v = predict(mode,M,x,classes,decision)
            if mode == R: cost += L(v,y)
            else if mode == binary: cost += abs(v-y)
            else: cost += indicator(v != y)
        if cost / size(V) < best:
            best = cost / size(V)
            chosen = (t,M)
    t,M = chosen
    v = predict(mode,M,query,classes,decision)
    if decision == probability: return t,M,v,indicator(uniform01() < v)
    return t,M,v
```

With four uniform rows, labels $(1,1,0,0)$ and candidate outputs $(1,1,0,1)$, the first error is $1/4$. Three correct weights divide by three. Normalization gives $(1/6,1/6,1/6,1/2)$. That Boolean rule now errs on exactly half the mass, as in the note on page 12. The equivalent signed rule multiplies by $\exp[-(a/2)(2y-1)(2h-1)]$ and divides by its own total. It gives the same vector. With a fractional rule, the signed expression still normalizes identically, but a constant score of $0.75$ on positives keeps error $0.25$. Do not require the half-error check there. If the first rule returns 1 on a query, its hard answer is 1 and its soft probability is $3/4$. A draw of $0.8$ returns 0.

M1 tallies votes by class. Weights $(2,1,1)$ on predictions (B,A,A) tie, so class order (A,B,C) returns A. M2 can separate the same top choices differently because all class scores count. With weights $(2,1,1)$ on $(0,1,0)$ and two copies of $(1,0.8,0)$, B wins $3.6$ to $2$. For regression two equal votes at $0.2$ and $0.8$ return $0.2$. Taking their mean or requiring a strict majority changes the result. This lower weighted median is the first threshold at which Figure 2 answers 1. Nonnegative votes guarantee a nondecreasing threshold answer.

If a binary validation label is 0 and two successive prefixes return 0 then 1, `select` retains the first and uses only that model even if the second has smaller training error. Conversely, a perfect last rule may replace the active model but lose validation. Keep the selected model and the resumable training state separate. A committed prefix and its validation history are saved together. The held-out error used to choose the prefix can be optimistic as an estimate of the selected predictor's performance. Use untouched data for that estimate.

### A Bayesian interpretation and an alternative length penalty

Section 4.4 shows how a similar decision arises from a specific probabilistic model. With conditionally independent Boolean outputs, symmetric class-conditional error rates $e_t$ in the population and class-one prior $\pi$, posterior log odds equal

$$
\ln\frac{\pi}{1-\pi}+\sum_t (2h_t(x)-1)\ln\frac{1-e_t}{e_t}.
$$

The logs require interior rates and prior. A constant positive voter with error $1-\pi$ supplies the first term. Real boosting rounds are coupled through the data, and $\epsilon_t$ is measured under a changing distribution. Moreover, a strict posterior preference at equality differs from the tie rule of Figure 2. The soft rule's training bound alone cannot justify using it to price a mistake.

Section 4.3 offers a different way to choose length. For a binary weak class with Vapnik–Chervonenkis dimension $d\ge2$, Theorem 8 bounds the capacity of a threshold of $t$ rules by $2(d+1)(t+1)\log_2(e(t+1))$. Here $e$ is Euler's number. Theorem 7 charges a complexity penalty on the ordinary fraction of mistakes on independent training examples. For simultaneous confidence across $T$ candidate lengths one can divide the allowed failure probability by $T$ before applying it. The penalty can be vacuous for small samples. A score-valued learner, a nonuniform empirical error or correlated draws need separate justification. The held-out procedure above avoids using that capacity bound as a practical default.

## Two sketches where a choice is unavoidable

Pages 23 and 31 suggest confidence values but omit full procedures. A confidence $\kappa(x)=0$ should express no preference. At $\kappa(x)=1$ the construction should recover the hard rule. On page 31 the printed high branch is $h(x)\ge u$, reversing the page 28 bit. [Journal pages 135 and 137](https://cim.mcgill.ca/~dmeger/mrlRead/papers/Boosting/AdaOrig.pdf#page=17) retain that reversal. For target and prediction $0.25$ at threshold $0.75$, page 28 gives two ones. The printed confidence rule with full confidence gives a zero against a one. The following **proposed completion** keeps page 28's direction. It uses the base error with probability $\kappa$ and an uninformative answer otherwise.

**Inputs.** `confidence_fit` uses M1 or R and an ordered nonempty finite set of functions returning $(v,k)$ with a valid hard output $v$ and $0\le k\le1$. Cache both outputs per training row. Use positive-prior indices only. A piece is a row for M1 or an interval from `divide` for R. For R use `normalize_segments` and the initialization of `fit_R`, retaining row indices. Empty models and histories have the same meaning as before. Call `select` with hard decisions and replace both predictions there with `confidence_predict(mode,M,x,classes)` on the respective input.

```text
confidence_fit(mode, D, X, y, base, T, L):
    I = positive-prior rows
    if mode == M1: z = log(D[I])
    else:
        raw = [(i,l,r,log(D[i])) for i in I
               for (l,r) in adjacent(sorted unique {0,y[i],1})]
        S = normalize_segments(raw,y,L)
    model = []
    history = []
    for t in 1..T:
        if mode == M1: p = softmax(z)
        best = infinity
        for h in base:
            v[i],k[i] = h(X[i]) for i in I
            check outputs and confidences
            if mode == M1:
                A = [(i,z[i],indicator(v[i] != y[i]),p[i]) for i in I]
            else:
                _, split = divide(S, x -> first(h(x)), X, y, L)
                A = [(i,l,r,b,w,piece_mass(b,l,r,y[i],L))
                     for (i,l,r,b,w) in split]
            # Entries end with log coefficient, wrong bit and probability mass.
            e[j] = (1-k[A[j].row])/2 + k[A[j].row] * A[j].wrong for j in A.indices
            eps = sum_j A[j].mass * e[j]
            if eps < best: save best = eps, rule = h, pieces = A, loss = e by value
        if best >= 0.5: break
        if best == 0:
            model = [(rule,1)] with perfect=true
            record terminal (t,model) in history
            break
        a = log(1-best) - log(best)
        for j in pieces.indices:
            bnew[j] = pieces[j].log_coefficient - a*(1-loss[j])
        if mode == M1:
            next[pieces[j].row] = bnew[j] for j in pieces.indices
            check softmax(next)
        else:
            raw = [(pieces[j].row,pieces[j].l,pieces[j].r,bnew[j]) for j in pieces.indices]
            next = normalize_segments(raw,y,L)
        check next, a, cumulative vote and frozen outputs
        commit next as z or S respectively, model = model followed by (rule,a), and t
        append (t,model) to history
    return history, model if nonempty else no_model

confidence_predict(mode, model, x, classes):
    if model empty or no_model: return no_model
    local = []
    for (h,a) in model:
        v,k = h(x)
        check v,k
        if k > 0: append (constant function returning v, a*k) by value to local
    if local empty: return first class for M1, or 0 for R
    return predict(mode,local,x,classes,hard)
```

The vote at a query depends on its own confidence. Two regression rules at $0.2,0.8$ with votes 2 and 1 return $0.2$ with both confidences one. With confidences $0.25,1$, the effective weights are $0.5,1$ and the prediction becomes $0.8$. For two equally weighted M1 rows with a correct full-confidence prediction and a mistaken zero-confidence prediction, losses are 0 and $1/2$, giving $\epsilon=1/4$. Their next unnormalized multipliers are $1/3$ and $\sqrt{1/3}$. At inference the second prediction contributes nothing where confidence is zero. The all-abstain tie choices are explicit conventions. The paper also mentions a sharper M2 result on page 28 without giving the prediction procedure. The hard M2 implementation makes no claim to it.

## Which effects were actually measured?

The supplied manuscript cites separate experiments. In [Freund and Schapire's 1996 paper](https://www.schapire.net/papers/FreundSc96.pdf#page=5), §§3.1–3.4 and Tables 1–2, the authors compare 100 rounds of boosting or bagging on 27 benchmarks. They average 20 runs when a test set was supplied, otherwise ten repetitions of ten-fold cross-validation. The single-attribute learner uses direct weights and a separate outcome for missing values. The conjunction learner uses resampling, a 70% growing sample and 30% for pruning. The pruned C4.5 tree uses resampling and ordinary error only.

- On letter recognition, with 26 classes and 16,000 training and 4,000 test examples, the single-attribute learner's boosted test error is 92.9% with ordinary error and 34.1% with pseudo-loss. Boosted C4.5 reaches 3.3% with ordinary error. On iris the single-attribute comparison goes from 4.7% to 4.8%. The extra interface can enable a weak learner on a difficult multiclass problem. A large benefit across learners is unestablished.
- Figure 3 plots test errors for training with the two different objectives. Figure 4 compares boosting against the better available bagging variant on each problem. That comparison changes how samples are drawn, whether the distribution adapts and how votes are weighted. It cannot isolate the effect of any one change. In particular the manuscript's suggestion on page 26 about strong learners should not be read as a controlled M2 versus M1 experiment on C4.5.
- The [digit experiment](https://www.schapire.net/papers/FreundSc96.pdf#page=7), §4, used 16 by 16 images, Euclidean distance and 9,709 training and 2,007 test examples. A nearest-prototype partition supplies a separate class score vector for each region. Each addition considers ten proposed prototypes from the current row marginal and selects by pseudo-loss. The authors sometimes reuse a partition with a new score assignment. They omit the detailed reuse condition. Thirty rounds with 2,670 prototype slots in total give a reported 6.4% test error on the United States Postal Service split and 2.7% on the random split, averaged over ten runs. The full nearest-neighbor rule gives 5.7% and 2.3% respectively. Table 3 labels the splits explicitly despite a repeated “random” in the text on page 8. The experiment targets fewer comparisons at some accuracy cost. It supplies no timing guarantee. Figure 7's single trajectory and Figure 6's selected difficult examples cannot distinguish concentration on genuine ambiguities from concentration on bad labels.

To test the disputed mechanism, freeze row splits, candidate partitions, class order, draw policy, maximum rounds and evaluation set. First compare M2 with full rival updates against an ablation using the same current row masses but resetting rival proportions to uniform for candidate fitting. For the latter set `qfit[i,c] = 1/(K-1)` and recompute `F[i,c] = p[i]*qfit[i,c]` in the direct branch only. Retain the full adaptive $W$ when measuring and updating. Log the first changed leaf and rival rank. Compare held-out confusion for those rivals as well as overall error. This isolates a fitting input conditional on the current state. Later states may diverge. Compare hard M1 separately because the output space also changes. Then allow each route the same search time. A lower training pseudo-loss alone does not justify the extra state.

## Transfer, alternatives and operational limits

**Start from the feedback available.** Use Hedge for advice streams where every expert can be scored after each outcome. It can reuse existing predictions without refitting experts. If only the selected item's outcome is observed, assigning zero loss to unobserved items favors them by construction. Decline this mapping. For fixed labeled data, start with directly weighted M1 if a hard-label rule reliably clears half. When a rule can exclude an implausible label but cannot choose between two others, try M2 with the leaf search. If only binary fits are feasible, [Schapire's output-code approach](https://www.schapire.net/papers/Schapire97.pdf) maps classes to bits each round and scores classes by agreement. Its reported time comparison includes testing. It changes the questions and may justify a separate trial when $K$ is large.

For regression require a known bounded outcome range, a loss the threshold representation can integrate and a learner that can search using interval masses. Map a known physical range $[l,r]$ with $l<r$ to $(y-l)/(r-l)$ before construction and transform the selected scalar back by $l+(r-l)v$. Squared errors scale by $(r-l)^2$. An unbounded target or a learner constrained to ordinary weighted least squares breaks this direct mapping. Clipping future targets changes the task.

**Reusing a model.** A fixed feature extractor or candidate library may be shared if its outputs remain identical. Changing features midway invalidates the stored predictors unless each keeps the transform with which it was trained. For two classes, define M2 scores **by label** with $s[1]=h$ and $s[0]=1-h$. In tie order $(1,0)$ the stored vector is $(h,1-h)$. A score of $0.75$ on a positive row therefore costs $(1-0.75+0.25)/2=0.25$. With the same candidate sequence, fitting distribution and adaptive steps, one rival per row and matching tie order, the pair loss, updates and hard decisions coincide, including for fractional binary scores. A tied hard decision returns 1. Hard M1 cannot encode those fractional scores. Changing from M1 to M2 for more classes generally requires restarting with $D_i/(K-1)$. A wrong hard prediction earns pair error one on the selected rival but half on other rivals. Copying row weights and dividing evenly later cannot recover the history. Preserve the original model for comparison and rebuild the new state from round one. Do the same after deleting a voter or changing the label set.

**When concentration looks harmful.** Check the top weighted rows for conflicting supervision before changing the update. If large votes concentrate on contradictory examples and validation error rises, try the `rate` branch of `fit_finite` on binary data. Compare 1 to $1/2$ as a proposed diagnostic, with no warmup or decay. The smaller rate scales both the log vote and the log update. For the four-row case it replaces $1/3$ by $1/\sqrt3$ on correct rows, leaving the mistaken row with next mass $1/(1+\sqrt3)$ instead of $1/2$. For the same nonterminal rules a positive common vote scaling preserves hard decisions but can change soft probabilities. Subsequent rules can change as well. The minimized $B_T$ need no longer hold. Use the actual factors from Equation 20 if checking the binary hard bound. Compare equal round limits first, then lengths under equal fitting time since smaller moves may require more rounds. Reject the change if it merely delays the same validation deterioration or misses the inference budget. This comparison has no measurement here.

**Resource accounting.** With $N$ active rows, $K$ classes, $H$ already constructed candidates and unit cost per scalar output, a finite round scores $O(HN)$ entries for binary or M1 and $O(HNK)$ for M2. A partition's M2 coefficients can be accumulated in $O(NK)$ plus initialization of the leaf table by grouping contributions once. The literal loops above scan rows for each leaf and class. M2 state costs $O(NK)$ even when fitting by sampling. For regression the number of segments per row grows by at most one per accepted round. Streaming candidate splits through the current $O(Nt)$ segments costs $O(HNt)$ per round $t$ plus model evaluation, or $O(HNT^2)$ in total. Cache scalar outputs per candidate and row if prediction dominates. Add feature extraction, learner construction, random draws and the storage of every selected function. Hedge uses $O(N)$ persistent weights plus its advice and transaction records.

A single query evaluates every retained rule. Class accumulation costs $O(T+K)$ for M1 and $O(TK)$ for M2. Regression sorts $T$ weighted values in $O(T\log T)$. Literal prefix validation repeats predictions and can be quadratic in rounds per validation row, plus sorting for regression. Cache outputs and increment scores when prefixes only append. Reset on a terminal replacement. Store histories by references to immutable prefixes to avoid copying every model. The searches contain no trainable shared weights, optimizer, learning-rate schedule or gradient accumulation. Adding a neural weak learner would introduce its own choices and is outside this reconstruction.

**Recovery.** Save the run identifier, mode, candidate specification, feature mapping, training order and prior, label order, limits, attempted round, random state, frozen predictors, votes, history and either log weights or normalized segments at each commit. Keep the selected prefix separately. On failure revert the entire attempted round including its draw state. Resume only under the same configuration and identities with valid model outputs, matching shapes, finite votes and a normalized distribution. Reuse already issued online decisions and feedback by key. Resume a completed round $t$ at $t+1$. A terminal marker forbids extension. A failure to receive all losses leaves the round pending. A fresh sequence uses a fresh run identifier even with identical advice and priors. An externally issued decision cannot be rolled back.

## Implementation evidence and review

The reconstruction follows the paper. The [JBoost implementation credited to Freund](https://github.com/sunsern/jboost/blob/437fb9ee30b823ec0f1adf2d5507e6ed160084c7/src/jboost/booster/AdaBoost.java) is later. Its [binary bag](https://github.com/sunsern/jboost/blob/437fb9ee30b823ec0f1adf2d5507e6ed160084c7/src/jboost/booster/bag/AdaBoostBinaryBag.java#L32-L45) uses a smoothed half log ratio of class masses in each region. When smoothing or total mass is too small the bag returns zero. The update adds signed class scores to margins and recomputes exponential weights. This differs from Figure 2's single coefficient measured from a round error.

In [scikit-learn 1.6.1](https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/ensemble/_weight_boosting.py#L568-L614), the classifier implements [stagewise additive modeling using a multiclass exponential loss (SAMME)](https://web.stanford.edu/~hastie/Papers/SII-2-3-A8-Zhu.pdf), as described by Zhu and colleagues in Algorithm 2. It rejects errors at least $1-1/K$, adds $\ln(K-1)$ to the log odds before rate scaling and returns a weight of 1 for a perfect learner. With three classes and error 0.6 the unit-rate vote is $\ln(4/3)>0$ while M1 rejects the rule. The binary library tie goes to the first class. The [regressor](https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/ensemble/_weight_boosting.py#L1054-L1125) implements AdaBoost.R2. It resamples rows, scales absolute residuals by the largest active residual when positive and optionally transforms them. At error at least half it stops and discards that learner only if earlier estimators exist. Its weighted median can look identical to Figure 5 while training follows a different loss.

The source and page record distinguishes later code from the unverified original executable. The worked cases are analytical. No code execution of the methods, benchmark reproduction, project benefit or independent measurement of the extraction skill follows from document review.
