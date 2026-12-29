# Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization

A search can afford to start many configurations if it can stop weak ones cheaply. Hyperband varies **when the first elimination happens**. Some groups start many candidates and promote a few, while another group trains every candidate to the maximum resource. Use it when the maximum is meaningful, a smaller evaluation is genuinely cheaper, and early scores can help identify good final models. A slow learner can still win a later-starting group. Elimination in its own group is irreversible. [Li, Jamieson, DeSalvo, Rostamizadeh and Talwalkar, Journal of Machine Learning Research, 2018, §§3–4](https://jmlr.org/papers/v18/16-558.html)

## What the search changes

A **configuration** fixes choices such as a learning rate, batch size or kernel length scale. An **arm** is one independent draw of a configuration, including its training seed in our reconstruction. A **bracket** starts a fresh group of arms. A **rung** evaluates all remaining arms in that group at a specified resource level, also called a fidelity. A survivor competes only with peers on the same rung for promotion. A separate rule decides which observed arm to recommend across the search.

Random search supplies independent draws from a specified distribution. For example, Appendix A's LeNet experiment samples a learning rate on a logarithmic scale and constrains the first convolution's width by the sampled second width. Receive the joint distribution with its dependencies. Successive Halving supplies the within-group competition. With a fixed budget, its starting width determines how long each candidate can run before the first comparison. Hyperband adds a series of such competitions to cover different starting widths, plus an analysis of how this handles unknown convergence rates and the unknown frequency of good arms. A learning curve can be used for this comparison without fitting a model to extrapolate it. The scheduler learns no differentiable parameters and adds no layer to the trained predictor. [Original Successive Halving application](https://proceedings.mlr.press/v51/jamieson16.html) · [Hyperband, §§2–3 and Appendix A, Table 2](https://jmlr.org/papers/volume18/16-558/16-558.pdf#page=6)

Figure 1 shows numbered proposals in a search space next to loss curves of different lengths. These panels distinguish proposing new configurations from deciding which existing ones receive further work. Figure 2 shows two terminal losses and envelopes around them. If both current losses are within $\gamma(r)$ of their terminal values and their terminal gap exceeds $2\gamma(r)$, their order is already correct at resource $r$. Until then a reversal is possible. Different possible gaps and rates explain why one starting width cannot suit every task. The envelope is a bound used for analysis. The scheduler observes individual validation scores. [Paper, Figures 1–2 and §5.2](https://jmlr.org/papers/volume18/16-558/16-558.pdf#page=7)

## Reconstruct the finite schedule

Choose a maximum $R\geq1$ in normalized resource units and a reduction factor $\eta$. Algorithm 1 defaults to $\eta=3$. In the common integer case, each promotion keeps about one arm in $\eta$ and multiplies the next resource by $\eta$. In theory the loss sequence can exceed its terminal value or dip below it. In Algorithm 1 the recommendation is the configuration with the **smallest observed intermediate validation loss across all evaluations**. This may refer to an earlier checkpoint of an arm that later lost. Retain that observation before discarding any arm. [Paper, Algorithm 1, lines 1–11](https://jmlr.org/papers/volume18/16-558/16-558.pdf#page=8)

**Inputs and primitives.** The worked trainer measures resource in completed updates. The normalized maximum satisfies $R\geq1$. One unit represents $q\geq1$ raw updates, $q$ and the physical maximum $H=qR$ are positive integers, and $\eta$ is an integer at least two. Compare powers exactly at an integer boundary. $P$ is the joint sampling distribution. Each draw gets a distinct increasing integer identifier (ID) and fixed seed, even when its configuration matches a previous draw. `train_at` below returns a validation loss and an immutable checkpoint at the requested *total* number of updates. `fresh` and `resume` name its two training modes. Failed evaluations abort this example and supply no score. Stage each rung's observations and resume states together before ranking them. Each row stores the ID, configuration, absolute resource, finite loss and checkpoint handle. Smaller ID resolves equal losses on a rung. Across rungs, use the lexicographic key (loss, ID, resource), including earlier checkpoints in ties. Paper rounding applies to arm counts. Flooring after conversion to physical units is a declared discrete-resource convention.

```text
finite_search(P, R, eta, q, mode):
    assert R >= 1 and q >= 1 and q, q*R are integers and eta is an integer >= 2
    m = largest integer j >= 0 with eta^j <= R
    B = (m + 1) * R
    history = []; next_id = 0
    for s from m down to 0:
        n = ceil((B / R) * eta^s / (s + 1))         # one final ceiling
        active = []
        for j from 1 to n:
            cfg = independent draw from P
            active.append((next_id, cfg, seed_for(next_id), no_state))
            next_id += 1
        for i from 0 through s:
            n_i = floor(n / eta^i)
            u = floor(q * R / eta^(s-i))              # absolute physical resource
            assert length(active) == n_i              # integer eta
            stage = []
            for (id, cfg, seed, prior) in active:
                loss, ckpt = train_at(cfg, seed, prior, u, mode, H=q*R)
                stage.append((id, cfg, seed, u, loss, ckpt))
            append all stage rows to history
            if i < s:
                k = floor(n_i / eta)
                selected = first k rows of stage sorted by (loss, id)
                active = [(row.id, row.cfg, row.seed, row.ckpt) for row in selected]
    observed = row of history minimizing (loss, id, u)
    return observed, history
```

The algebraic rung target is $R\eta^{i-s}$. For integral $\eta$, $\lfloor\lfloor n/\eta^i\rfloor/\eta\rfloor=\lfloor n/\eta^{i+1}\rfloor$. This justifies the count assertion. The final top-$k$ line in the printed algorithm has no consumer after the last rung. The code still records every final evaluation, including a bracket with one arm and $k=0$. If $R=1$ there is one bracket, one arm and one evaluation. A host that allows noninteger $\eta$ must revisit the count identity and survivor rule. Converting to raw units before flooring matters. With $R=5,\eta=2,q=4,s=2$, the targets are 5, 10 and 20 updates. First flooring in normalized units would instead give 4, 8 and 20. For divisible continuous resources, use the unfloored target. The most exploratory bracket starts $\eta^m$ arms, exactly $R$ only when $R$ is a power of $\eta$. [Paper, §§3.2, 3.5–3.6](https://jmlr.org/papers/volume18/16-558/16-558.pdf#page=8)

### Three published schedules disagree

For $R=81$, $\eta=3$, $m=4$ and $B=405$, the following are the starting counts, in bracket order. The printed Algorithm 1 is the specification for `finite_search` above. A reimplementation targeting the experiments should instead identify its source path and resource adapter.

| Source | Calculation of starting count | Counts for $s=4,3,2,1,0$ |
| --- | --- | --- |
| Journal Algorithm 1 | $\lceil5\cdot3^s/(s+1)\rceil$ | 81, 34, 15, 8, 5 |
| Journal Table 1 and Jamieson's worked demonstration | The table lists the counts. The demo first truncates $5/(s+1)$, then multiplies by $3^s$ and applies a final ceiling. | 81, 27, 9, 6, 5 |
| Authors' bounded benchmark, default budget and integer resources | `hyperband_finite` truncates $5\cdot3^\ell/(\ell+1)$, then finds the smallest nonnegative $s$ with $nR(s+1)\eta^{-s}\leq B$. Here that recovered $s$ equals $\ell$ in each bracket. | 81, 33, 15, 7, 5 |

In bracket 3 the nominal targets are 3, 9, 27 and 81 units. Algorithm 1 evaluates 34, 11, 3 and 1 arms at those levels. Table 1 gives 27, 9, 3 and 1. The first calculation is $\lceil135/4\rceil=34$ and the second starts $\lfloor5/4\rfloor\cdot27=27$. The benchmark starts $\lfloor135/4\rfloor=33$. The demonstration ends after sorting and slicing each rung. Its sample code has no global return. The benchmark stores each arm's observations, sorts descending by validation accuracy, removes losing checkpoints at nonterminal stages, and returns the best *last-rung* arm from `sha_finite`. `hyperband_finite` appends that bracket result to a timeline and persists the timeline and histories. Its best-validation comparison resets at each outer sweep and feeds an optional sampling heuristic. The code explicitly asks readers to exclude that heuristic from aggregated benchmark results. Its outer function has no single returned winner. [Algorithm 1](https://jmlr.org/papers/volume18/16-558/16-558.pdf#page=8) · [Table 1](https://jmlr.org/papers/volume18/16-558/16-558.pdf#page=9) · [Jamieson's demonstration](https://homes.cs.washington.edu/~jamieson/hyperband.html) · [Author benchmark, lines 43–136](https://github.com/liamcli/hyperband_benchmarks/blob/f73b38dfd4337b23662c6ff412aa2bb99e1819c2/hyperband_alg.py#L43-L136)

## Train, validate and deliver a predictor

**Inputs and primitives.** This example uses a linear softmax classifier. Each example has $d$ features, an integer class label in $0,\ldots,C-1$, and one row in $X$. Weights have shape $d\times C$. The training and validation sets are disjoint and nonempty. `initialize` sets the weights from the arm seed, update counter to zero and ordered minibatch stream to its initial state. `next_batch` advances that stream. `rate(cfg,t,H)` is the arm's preset schedule for successful update $t$ of the fixed horizon $H$ (a positive constant suffices). Compute stable log-softmax row-wise. `checkpoint` stores the immutable weights, update count, batch cursor and generator states, labeled with the seed, configuration and a fixed identifier for the host recipe, data and horizon. Supported policies select the observed checkpoint, the deepest observation per arm, the best full-resource checkpoint, or a full-resource refit of the observed configuration with a declared refit seed. `X_new` is a finite matrix with $d$ columns. For a more elaborate host, also include optimizer moments, scheduler, loss scaling and model buffers. `load` makes an independent mutable copy of an immutable saved state. Training mode, validation data, physical unit, intended horizon and configuration must match the prior snapshot. Arithmetic failure aborts the evaluation before recording a score. Previous committed checkpoints survive.

```text
train_at(cfg, seed, prior, target, mode, H):
    if mode == fresh or prior is no_state:
        state = initialize(cfg, seed)
    else:
        assert prior matches cfg, seed and the fixed recipe, data and horizon
        state = load(prior)
    assert 0 <= state.t <= target <= H and all state.W are finite
    while state.t < target:
        Xb, yb = next_batch(state, cfg.batch_size)
        logits = Xb @ state.W
        loss_b = mean_j(-log_softmax(logits[j])[yb[j]])
        g = gradient(loss_b, state.W)
        W_next = state.W - rate(cfg, state.t+1, H) * g
        if loss_b, g or W_next contains any nonfinite value: abort evaluation
        state.W = W_next
        state.t += 1
    scores = X_validation @ state.W
    L = mean_j(-log_softmax(scores[j])[y_validation[j]])
    if L is nonfinite: abort evaluation
    return L, checkpoint(state)

deliver(observed, history, H, policy, X_new, refit_seed):
    if policy in {observed_checkpoint, refit_observed_config}:
        chosen = observed
    if policy == deepest_observation_per_arm:
        candidates = [row of largest u for each id in history]
        chosen = row of candidates minimizing (loss, id, u)
    if policy == full_resource_checkpoint:
        candidates = [row for row in history if row.u == H]
        if candidates is empty: return no_model
        chosen = row of candidates minimizing (loss, id, u)
    ckpt = chosen.ckpt
    if policy == refit_observed_config:
        _, ckpt = train_at(chosen.cfg, refit_seed, no_state, H, fresh, H)
    state = load(ckpt)
    logits = X_new @ state.W
    if logits contain any nonfinite value: abort prediction
    predictions = smallest maximizing class index in each row of logits
    return chosen.cfg, chosen.id, chosen.u, ckpt.seed, state.t, state.W, predictions

observed, history = finite_search(P, R, eta, q, mode)
result = deliver(observed, history, q*R, policy, X_new, refit_seed)
return result
```

The paper returns a **configuration**. The first three deployment policies select existing weights. The first can serve the exact selected intermediate checkpoint. The second still compares different resource levels because eliminated arms have shorter histories. The third compares only arms actually measured at the requested horizon. It overlooks promising arms that were eliminated. The fourth policy starts a new model with the chosen configuration and a declared seed, trains on the original training set to the full horizon, and uses its weights. The returned record distinguishes the original arm ID and selection resource from the deployed seed and actual resource. If training now includes the old validation data, keep an independent test set for final evaluation. Charge the refit and report its own result. Section 4.1 separately reports 17.0% test error on the Canadian Institute for Advanced Research 10-class image dataset (CIFAR-10) after a 300-epoch refit on combined training and validation data. That run changed both the data and training duration. [Paper, §4.1](https://jmlr.org/papers/volume18/16-558/16-558.pdf#page=15)

Resume from $u_0$ to target $u_1$ uses $u_1-u_0$ additional updates. Fresh evaluation starts again and uses $u_1$ updates. At fixed arm seed the two can give the same checkpoint only when initialization, batch order, augmentations, numerical operations and the **original full-horizon** learning-rate schedule replay identically. Resetting the decay clock at promotion changes later comparisons. The scheduler compares validation scores directly. In the example, only the host's current $W$ receives the minibatch gradient. Validation, sorting and elimination do not update $W$. A different seed changes the observed arm. [Paper, §3.2](https://jmlr.org/papers/volume18/16-558/16-558.pdf#page=8) · [Jamieson's checkpoint interpretation](https://homes.cs.washington.edu/~jamieson/hyperband.html)

**One implementation detail changes which scores are compared.** In the pinned benchmark, `sha_finite` sends $p_i=\lfloor R_{\rm raw}\eta^{i-s}\rfloor$ to `run_solver`. The CIFAR-10 neural-network adapter restores Caffe's solver and weights and adds $\min(p_i,H-t)$ updates to its current count $t$. Consider requests 1, 2 and 4 with $H=4$. This adapter observes at actual totals 1, 3 and 4, performing increments 1, 2 and 1. Our absolute-target trainer observes at 1, 2 and 4, with increments 1, 1 and 2. Rankings can already differ on the second rung. The kernel least-squares adapter instead fits a new model at the requested subset size. The random-feature adapter builds the requested number of features and fits a new ridge classifier. Its command-line entry sets the minimum to 200 features and maximum to 100,000, while §4.3 defines a unit of 100 features. Both give five brackets at $\eta=4$. The scheduler alone cannot specify the true work, resource or final model. [Author scheduler](https://github.com/liamcli/hyperband_benchmarks/blob/f73b38dfd4337b23662c6ff412aa2bb99e1819c2/hyperband_alg.py#L108-L136) · [CIFAR-10 adapter](https://github.com/liamcli/hyperband_benchmarks/blob/f73b38dfd4337b23662c6ff412aa2bb99e1819c2/cifar10/cifar10_helper.py#L207-L244) · [Kernel adapter](https://github.com/liamcli/hyperband_benchmarks/blob/f73b38dfd4337b23662c6ff412aa2bb99e1819c2/kernel/kernel_lsqr_helper.py#L208-L268) · [Random-feature adapter](https://github.com/liamcli/hyperband_benchmarks/blob/f73b38dfd4337b23662c6ff412aa2bb99e1819c2/kernel/random_features_helper.py#L145-L171)

A scalar calculation checks the host update. Take one training feature equal to 1, label 0, two classes, initial weights $[0,0]$ and a constant learning rate $\log 3$. The initial probabilities are $[1/2,1/2]$, so the gradient on the two weights is $[-1/2,1/2]$. After one update the weights are $[\log(3)/2,-\log(3)/2]$, and class 0 has probability $3/4$. A second identical minibatch therefore adds $[\log(3)/4,-\log(3)/4]$. Restoring the first checkpoint and advancing once gives that same two-step state. Resetting the weights and advancing only once repeats the first state.

### Trace the selection through prediction

Let $R=4$, $\eta=2$ and $q=1$. The following are invented observations for a hand calculation. Letters denote increasing IDs. All rows use the same validation set. Bracket 2 has four arms. At update 1 the loss is 0.10 for A, 0.17 for B, 0.17 for C and 0.40 for D. Promote A and B, using ID to break the tie. At update 2 A has 0.32 and B has 0.26. Promote B, which returns 0.24 at update 4. Bracket 1 starts E, F and G at update 2 with losses 0.27, 0.36 and 0.38. Its one finalist E returns 0.21 at update 4. Bracket 0 runs H, I and J at update 4, with losses 0.22, 0.23 and 0.25.

Algorithm 1 returns A's configuration. Its matching checkpoint is **A at 1**, even though A was later trained to 2. Using only each arm's deepest record selects **C at 1** with 0.17. Comparing full-resource checkpoints selects **E at 4** with 0.21. These scores and predictions can coexist in a two-feature softmax model. Give a held-out example features $[1,0]$ and label 0. At a checkpoint with the stated loss $L>0$, set the first weight row to $[-\log(\exp(L)-1),0]$. The validation loss is then $L$. Give A at 1, C at 1 and E at 4 second weight rows $[2,0]$, $[0,1]$ and $[0,3]$. For $X_{\rm new}=[0,1]$ the first row drops out. Serving the three checkpoints produces class 0, class 1 and class 1. The last two predictions have different logits. These matrices show how to consume score records, independently of how a trainer might produce them. A refit of A to 4 returns selection resource 1, deployed resource 4 and the new seed. Its loss and predictions require the new fit. Even if C would have reached 0.12 by update 4, elimination prevents the search from observing that value. Broadening the search trades away some late-improving arms.

The brackets make 7, 4 and 3 evaluations. Repeating each fit from initialization costs $12+10+12=34$ updates. Continuing survivors costs $8+8+12=28$ updates. The search evaluates the validation set 14 times. The proposed refit adds four updates and one validation pass. The nominal budget $(m+1)B=36$ is an approximation. In this example checkpoint continuation initializes 10 arms. Restarting for every fit initializes 14. Count training forwards and backwards per actual update and validation forwards per scored example. Record failed and repeated work, checkpoint traffic, preprocessing, host setup, search overhead, elapsed time and aggregate worker time separately. An epoch with a larger model or a smaller batch need not have the same runtime or update count as its competitors. Final refitting and serving are additional costs.

## What the experiments resolve

| Setting | Measured comparison | What can affect transfer |
| --- | --- | --- |
| LeNet on handwritten digits | Figure 3 averages test error over 70 trials against seconds. Bracket 3 performs best. The full search comes close, ahead of full-resource random search. | All brackets share the model family and search space. Repeating only the winning bracket exploits hindsight. |
| Three small convolutional-image problems | Figure 4 compares mean test error over 10 searches against multiples of $R$ spent. One unit is 100 minibatch updates. $R=300$ on CIFAR-10 and rotated digits with backgrounds, $R=600$ on Street View House Numbers. The per-trial budget is $50R$ with $\eta=4$. The authors report over tenfold faster progress than the conventional competing searchers on CIFAR-10 and rotated digits. On rotated digits they report about fivefold against the early-stopping version of sequential model-based algorithm configuration (SMAC). This curve-based competitor eventually does better on Street View House Numbers. | The x-axis counts iterations. Initialization, validation, Bayesian proposal time and differing model costs need separate timing. Figure 11 shows quartiles across searches. They are descriptive variation, not confidence intervals. |
| Automated model and preprocessing choice over 117 datasets | Figures 5–6 compare 20 trials per searcher per dataset within one hour, with 3 GB of memory and a six-minute configuration limit. On all 117, double-budget random search had the best test rank. On test rank the Bayesian methods beat Hyperband, which beat ordinary random search. On validation rank ordinary random search beat Hyperband. On 21 datasets selected for at least a threefold average training speedup across 100 random configurations under eightfold downsampling, Hyperband led double-budget random search by a small margin. Most absolute test-error differences from ordinary random search lay within half a percentage point. | Ranking methods can conceal small absolute gains. Fixed data-loading and preprocessing costs reduce the benefit of cheap training subsets. The selected subset represents favorable cost conditions. |
| Kernel least squares on CIFAR-10 | In Figure 7, 100 training examples form one unit, $R=400$ and $\eta=4$. In ten trials, the authors report that the first bracket examines over 250 configurations in about 20 minutes, while competitors could evaluate about three in that time. Other searchers were allowed 12 hours. | Kernel training time grew roughly quadratically here. Early exploration can be much cheaper than its fraction of the data suggests. The advantage mixes more samples of the search space with lower per-fit costs. |
| Random-feature kernel approximation on CIFAR-10 | Figure 8 uses minutes, ten 12-hour trials and up to 100,000 features. The authors report around sixfold speedup. Each feature set requires a new fit. | The feature map and the regression cost change with dimension. In Figure 8 incumbents are reported after evaluations, unlike the bracket-end reporting in Figure 7. |

The original comparisons include random search, double-budget random search and common Bayesian searchers; some tasks omit a competitor that cannot handle conditional inputs. The authors report that repeating the most aggressive bracket beat the full hedge in most experiments. They identify the LeNet and 117-dataset studies as exceptions to that pattern; they did not run the repeated aggressive bracket on the 117 datasets because its definition varied by dataset. Select that single-bracket strategy prospectively on a comparable task or account for the cost of choosing it. Low error after a given search budget measures the quality of the selected configuration. It provides no per-update acceleration for training a fixed network. As a diagnostic, compare full-budget random search with randomized brackets using the same sampler, seeds, validation data and held-out final protocol. Then compare all brackets with one prespecified aggressive bracket at equal elapsed cost, recording both the number of full-fidelity contenders and discarded eventual winners on a separately completed sample. These contrasts distinguish breadth, early-rank reliability and the cost of protecting slower learners. [Paper, §§3.3, 4.1–4.4, Figures 3–8 and Appendix A](https://jmlr.org/papers/volume18/16-558/16-558.pdf#page=13)

## Choose a resource and decide what to change

1. **Fix the outcome at the target resource.** Set $H$ to the updates, data or features the deployed learner can actually use. Preserve the same split and comparison metric throughout. Choose a resource quantum large enough to cover initialization and reach a meaningful measurement. Increasing the quantum at a fixed $H$ lowers normalized $R$ and can remove shallow brackets. Use recorded startup, validation and fit times to decide. If only a terminal score exists and all earlier evaluations cost as much as training to completion, use full-budget search.
2. **Check the earliest elimination.** On a small independent set of arms observed through $H$, order their early and terminal loss, and count how many eventual best arms survive each proposed cut. Include slow warmups, small learning rates and different model sizes. Start with the paper's $\eta=3$ for an uncalibrated integer schedule. If a shallow cut routinely drops strong terminal arms, increase the minimum meaningful resource or skip that bracket. If early ranks already distinguish good from poor, compare repeating the aggressive bracket against the full hedge at the same elapsed cost. Separately record the full-budget runs spent on calibration. [Paper, §§3.5–3.6, 4.4 and 6](https://jmlr.org/papers/volume18/16-558/16-558.pdf#page=20)
3. **Preserve the learning problem across fidelities.** For data subsampling, draw only from training rows. Match groups, temporal ordering and rare-class coverage where the task requires them. A fixed nested subset order is a possible design for reducing variation across arms. Refit preprocessing on permitted training data and apply its fitted transform to validation. For feature subsampling, the common resource is feature count. Freeze the random basis and vary a prefix if a nested representation is required. An arbitrary dimensional expansion can change the representation and the optimum. In the kernel example, scaling a sum-of-squares regularizer by sample size keeps it comparable to an objective averaged over examples. Refit the classifier at each fidelity unless an exact update for the changed system is available. [Paper, §§3.4, 4.2–4.4.3](https://jmlr.org/papers/volume18/16-558/16-558.pdf#page=21)
4. **Change the scheduler only for an identified bottleneck.** To reproduce the sequential comparisons on several workers, preassign each configuration, ID and arm seed to its bracket and draw position in the sequential order. Use deterministic training and the same tie rule. Sharing one sampling stream among workers can change the assignments with their launch order. Within each bracket the algorithm above waits for every score. Large runtime differences leave workers idle. Asynchronous Successive Halving (ASHA) promotes using the scores available when a worker is free. That changes the competitor set and can favor fast-returning configurations. Bayesian Optimization and Hyperband (BOHB) builds a density-based proposal model from past evaluations and retains a random-sampling component. It addresses poor sampling coverage and adds a model-fitting cost. Both are separate methods. Compare a change at equal worker count, total worker time and deadline with the same target-resource selection rule. Reject it if utilization improves while the selected full-budget model gets worse under the required budget. [ASHA, Li and colleagues, 2020](https://proceedings.mlsys.org/paper_files/paper/2020/hash/a06f20b349c6cf09a6b171c71b88bbfc-Abstract.html) · [BOHB, Falkner, Klein and Hutter, 2018](https://proceedings.mlr.press/v80/falkner18a.html)

**A bounded change for slow starters.** If a pilot shows that a stricter minimum is needed, use the same finite scheduler with a larger quantum. With $H=12$, $\eta=2$, raising $q$ from 1 to 3 changes $R$ from 12 to 4. The most exploratory bracket changes from eight arms at 1, 3, 6 and 12 raw updates after flooring to four arms at 3, 6 and 12. Use the same initialization rule, seed protocol, trainer, objective and full-horizon learning-rate schedule. Each surviving arm still updates its weights. Changing the first cut can change which weights reach the end. This spends more per initial comparison and reduces search coverage. Under a common resource limit, measure time to target and the observed fraction of terminal winners lost at each cut. If there is no reduction in discarded winners or if the best deployed model at the deadline deteriorates, the larger quantum has not earned its cost.

The journal also studies an **unknown horizon**. Figure 9 doubles bracket budgets $2^k$ and considers widths $2^s$ satisfying $k-s\geq\log_2 s$, with natural $s\geq1$. Its final halving round compares two arms at $\lfloor2^{k-1}/s\rfloor$ observations. Successive sweeps increase the available fidelity. Figure 10 describes a separate finite-horizon construction with growing bracket budgets and a terminal-loss recommendation. Its printed final cut can leave that recommendation undefined. With $R=8$, $\eta=2$ and outer index $k=5$, the outer budget is $B=32$. Its bracket index 3 generates $n=8$, and the inner feasibility test gives $s=3$. The last rung evaluates one arm at 8, then retains $\lfloor8/2^4\rfloor=0$. Taking an argmin over the resulting empty set fails. A possible repair is to select the best **evaluated** arm at the last rung before that cut. This repair describes the intended terminal comparison and does not change Algorithm 1's all-observations return. Section 5.4 recommends the fixed-budget finite version for regular access to full-resource results. Theorems concern distributions of terminal arm quality, convergence envelopes and sufficient budgets for an arm close to the best. They do not guarantee correct pruning at every early rung, exact replay of a host implementation, or a speedup for a new task. The practical reconstruction here covers Algorithm 1; neither theoretical wrapper is used to return its winner. [Paper, Figures 9–10, Theorem 8 and §5.4](https://jmlr.org/papers/volume18/16-558/16-558.pdf#page=24)

## Sources and review

The source inspection identifies the supplied journal version, author benchmark revision, demonstration and figure checks. The independent reviews use written traces and source comparison. Model training, benchmark reproduction and measured benefit on a new project remain open. Source inspection
