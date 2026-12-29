# DARTS: Differentiable Architecture Search from Mixtures to Trained Models

## Conclusion and scope

Differentiable Architecture Search (DARTS) makes a predefined family of neural-network cells trainable as a continuous mixture. It learns operation weights from training data and architecture logits from a separate search-validation objective, decodes a discrete cell, selects candidates by fresh training, and finally trains the chosen architecture from scratch. The useful output is a discrete specification and its separately trained model. The mixture's validation loss is neither the final model's score nor a reliable universal ranking of discrete candidates.

This report reads Liu, Simonyan, and Yang's paper from the 2019 International Conference on Learning Representations (ICLR). The supplied 13-page manuscript is arXiv:1806.09055v2, dated 23 April 2019, including Appendices A–C. [P1](https://arxiv.org/abs/1806.09055v2) It covers convolutional and recurrent search, their distinct state requirements, first- and second-order architecture updates, decoding, candidate selection, final training, transfer, and important modifications.

The tutorial chooses explicit, coherent operations when paper prose and public code differ. It does not claim exact historical reproduction. No model code, training, or benchmark was executed. Proposed changes are implementable specifications whose benefits remain unmeasured. Controllers, every compared search algorithm, and a universal search-space generator are outside scope; they are not required to implement DARTS.

## 1. Construction, inherited ideas, and coverage

| Component | Engineering question answered |
| --- | --- |
| Candidate cell and continuous relaxation | What can be chosen, which tensors must align, and which weights or logits are shared? |
| Nested optimization | Which data update which variables, and what does a virtual training step actually approximate? |
| Architecture gradient | How are direct and indirect terms computed without forming a full mixed derivative matrix? |
| Persistent state | Which weights, optimizer moments, normalization statistics, random masks, and recurrent states may change? |
| Discretization and selection | How are operations/edges ranked, zero excluded, ties resolved, and candidates compared fairly? |
| Final training and deployment | Which search artifacts are discarded, what is initialized again, and which model produces predictions? |
| Adaptation | How do candidate sets, width/depth, normalization, recurrence, task mapping, and resource constraints alter learning? |

Cell-based search and shared candidate weights predate DARTS. Efficient Neural Architecture Search via Parameter Sharing (ENAS) alternates shared-model training and validation-reward updates to a sampling controller, then retrains a selected architecture. DARTS replaces that controller's discrete sampling decisions with differentiable mixtures and architecture logits; it does not invent parameter sharing or validation-based search. [R1, §§2.1–2.4](https://proceedings.mlr.press/v80/pham18a/pham18a.pdf)

Differentiating through inner optimization also has a predecessor in gradient-based hyperparameter learning. Franceschi and colleagues describe finite-step inner dynamics and explicitly include auxiliary optimizer variables in their state. DARTS applies a short approximation to operation/topology choices; its one-step update does not inherit a general guarantee of solving the exact nested neural-network problem. [R2, §2.3](https://proceedings.mlr.press/v80/franceschi18a/franceschi18a.pdf)

The closest simple construction is therefore: define compatible operations on a cell graph; compute all of them; learn soft weights; use separate data to update those soft weights; reduce the graph to an allowed discrete form; evaluate that form after fresh training. The innovation lies in the relaxation and tractable architecture-gradient procedure together with this search/evaluation design. Strong manually designed candidate operations, reusable cells, shared training, small proxy networks, and candidate-selection effort also contribute to the reported efficiency.

## 2. What the figures and evidence establish

| Actually viewed source | Consequence |
| --- | --- |
| Figure 1, p. 3 | Parallel colored candidates coexist during search, then only selected edges/operations remain. Search and deployment are different computations. |
| Algorithm 1 and Equations 5–8, p. 4 | Architecture updates precede real weight updates. The virtual step is temporary; finite differences approximate a mixed Hessian-vector product. |
| Figure 2, p. 5 | Architecture is the horizontal axis and weights the vertical axis; trajectories vary with virtual-step size around a toy feasible line. This is an illustration, not a convergence proof for neural networks. |
| Figure 3, p. 6 | Validation error/perplexity is measured after short fresh training of decoded snapshots. Hardware-hour axes and four-run variation do not represent final test accuracy of the search mixture. |
| Figures 4–6, p. 6 | Convolutional learned nodes retain two predecessors and concatenate node outputs. Recurrent learned nodes retain one predecessor and feed an averaged state. Labels identify operation choices, not hidden optimizer state. |
| Tables 1–4, pp. 7–9 | Task, metric, parameter count, search method, and reused/retrained baseline conditions differ. Tables 1–2 explicitly exclude selection and final-training cost from search cost; Tables 3–4 compare transferred architectures. |
| Appendices A–C, pp. 12–13 | Search and final training change width, depth, normalization, and regularization. Deeper search also narrows channels to fit memory, so it does not isolate a depth effect. |

On CIFAR-10, the second-order cell reports test error $2.76\pm0.09\%$ with 3.3 million parameters, versus $3.00\pm0.14\%$ for first-order DARTS and $3.29\pm0.15\%$ for its random-search baseline. The final full-model CIFAR result summarizes ten independent training runs. The random baseline selects among 24 candidates after 100-epoch training; it is not an untuned random network. The corresponding search costs are four, 1.5, and four graphics-processing-unit (GPU) days, respectively. Table 1 excludes another one GPU day of selection and 1.5 GPU days of final training from its DARTS search column. Those historical costs use the reported GTX 1080Ti hardware and are not present-day latency estimates. [P1, Table 1, §3.2, Appendix A]

On Penn Treebank (PTB), second-order DARTS reports test perplexity 55.7, first-order 57.6, and a selected random baseline 59.4. The latter selects among eight candidates after 300-epoch training. The second-order search totals one GPU day across four restarts; Table 2 separately excludes selection (one day) and final training (three days). Perplexity is the exponential of mean token negative log likelihood, so lower is better; it is not an accuracy percentage. [P1, Table 2]

The CIFAR cell transferred to ImageNet reports 26.7% top-one error, 8.7% top-five error, 4.7 million parameters, and 574 million multiply-add operations under the mobile configuration. The PTB cell transferred to WikiText-2 reports test perplexity 69.6, better than the retrained ENAS comparator's 70.4 but worse than several manual models in Table 4. These are architecture transfers followed by fresh training, not transfers of the search weights. Differences in data, regularization, optimizer, and size remain relevant. [P1, Tables 3–4, Appendix A.2]

Jointly optimizing architecture and weights on the union of training and validation data produced worse selected CIFAR cells in the paper's alternatives. This supports its particular separated-objective procedure over those alternatives; it does not prove that every single-level search fails or uniquely identify overfitting as the cause. The comparison changes data use and update strategy together. [P1, §3.3]

Later evidence supplies competing diagnoses. Zela and colleagues find settings where mixed validation loss improves while decoded cells deteriorate, associated with large architecture-space curvature; stronger inner regularization and earlier selection improve their studied cases. [R3, §§4–5](https://arxiv.org/pdf/1909.09656v2) Wang and colleagues instead show that magnitude-based operation selection can be a major failure point and improve selection through operation removal and recovery training. [R4, §§3–5, Appendix A.3](https://arxiv.org/pdf/2108.04392v1) These accounts can coexist. A poor decoded model may reflect shared-weight optimization, a misleading selection rule, or proxy-to-target mismatch. Improving only the mixed validation score does not discriminate them.

## 3. Define data, variables, and phases

Keep weight-training data $D_w$ disjoint from architecture-update data $D_\alpha$, and keep the final test set separate from all development roles. Name candidate-selection data $D_s$ separately, with its independence or reuse declared. The original CIFAR setup divides its training data in half for the first two roles and reuses validation information for candidate selection. A new application may reserve $D_s$ separately when data permit; if it reuses $D_\alpha$, record the adaptive reuse rather than calling that score an independent generalization estimate. Never use test outcomes to choose operations, candidates, schedules, or stopping points.

Keep network weights $w$ and architecture logits $\alpha$ in disjoint parameter collections. Convolutional weights include stems, classifiers, and every parameterized candidate operation. Architecture logits are not updated by the weight optimizer. A shared tensor appears once in its owning optimizer, even if many cells use it. The public implementation's separate architecture `Variable` objects are a historical registration choice, not a safe substitute for explicitly checking ownership in another framework.

For classification, the task loss is mean cross-entropy over labeled images. For language modeling it is total negative log probability of the next observed token divided by the number of scored tokens. Do not average perplexities across batches. Store class/token order, preprocessing, split identifiers, operations and edge order, dimensions, normalization policy, phase, seeds, and budgets. Reject incompatible shapes, nonfinite inputs, missing target mappings, or empty training/selection roles before search. Budgets are declared finite numbers of epochs or successful updates; “until converged” alone is not a stopping specification.

For images, apply the same saved channel normalization to both roles. The tutorial uses random crop/flip on $D_w$ and deterministic preprocessing on $D_\alpha$ and $D_s$; keep the already sampled transformed training batch fixed across all virtual/probe calls in one update. The released CIFAR search instead gives both halves the training transform. Labels from the architecture-update partition are allowed in the architecture objective, but not in the search weight objective. Fit any newly estimated normalization statistics on the designated training partition.

For language, freeze a training-derived or independently supplied vocabulary, including explicit unknown and end-of-sequence tokens. Map unseen validation/test words to unknown; never grow the model's output vocabulary by reading test text. Append the chosen line-boundary token, preserve corpus order, and persist tokenization. Split the training token sequence into contiguous streams for batching, record any discarded remainder, and predict each stream's next token without crossing streams. Reset hidden state at stream starts/wraps; detach it at truncated-backpropagation boundaries. The released loader expands its dictionary over all three splits; this report does not recommend that behavior for a new deployment. [C1, `rnn/data.py`, `rnn/utils.py`]

## 4. Build the convolutional and recurrent search models

### 4.1 Convolutional cell

Each cell receives the preceding two cell outputs. Preprocess both to a common channel width $C$ and spatial resolution using a rectified linear unit (ReLU), a bias-free pointwise convolution, and batch normalization. If the older input predates a reduction, reduce it first. There are four learned intermediate nodes, indexed 2–5 after input nodes 0 and 1. For destination $j$, every earlier node $i<j$ supplies one mixed edge. Thus each cell type has 14 edges.

Let $\mathcal O$ contain eight candidates: zero, identity/reduction shortcut, $3\times3$ average and maximum pooling, $3\times3$ and $5\times5$ separable convolutions, and dilated separable convolutions of the same sizes. For each edge,

$$
p_{ijo}=\frac{\exp(\alpha_{ijo}-m_{ij})}{\sum_{q\in\mathcal O}\exp(\alpha_{ijq}-m_{ij})},
\quad m_{ij}=\max_q\alpha_{ijq},\qquad
x_j=\sum_{i<j}\sum_{o\in\mathcal O}p_{ijo}\,o_{ij}(x_i;w_{ij,o}).
$$

The softmax is over candidate operations on **one edge**, not over predecessors. All incoming mixed edges are summed. Each operation must return the same shape. Convolutional cell output concatenates nodes 2–5, giving $4C$ channels. All normal cells share one $14\times8$ logit matrix; all reduction cells share another. Their operation weights are distinct per cell instance, edge, and candidate. Sharing logits is not sharing every convolution filter. [P1, §§2.1–3.1.1]

| Candidate or helper | Complete shape-preserving operation |
| --- | --- |
| Zero | Return a zero tensor with the required output shape; for stride two use the corresponding strided spatial shape. It is not an identity with zero activation. |
| Separable convolution | ReLU, depthwise spatial convolution, pointwise channel convolution, batch normalization; repeat that sequence a second time. Only the first depthwise convolution takes the requested edge stride; the second has stride one. Use padding $(k-1)/2$ for odd kernel width $k$. |
| Dilated separable convolution | ReLU, depthwise convolution with dilation two and padding $k-1$, pointwise convolution, batch normalization. It is one such sequence, unlike the repeated ordinary separable candidate. |
| Pooling | Kernel three, padding one, requested stride. Average pooling excludes padded positions from its denominator. Add non-affine batch normalization during search; the released discrete pooling operation omits that added layer. |
| Shortcut at stride one | Identity. At stride two, use the factorized reduction below. |
| Factorized reduction | ReLU; two separate stride-two pointwise convolutions, each producing half the output channels. One reads the full input, the other reads the input shifted by one pixel in both spatial axes. Concatenate channels, then normalize. Require even output channels and even input height/width for these two paths to align. |

The tutorial rejects unsupported odd reduction geometry before constructing branches. For a new image shape, specify padding/cropping and its effect on labels before using the cell; do not repair mismatched branches by an unexplained reshape. Normal-cell edges have stride one. A reduction cell doubles its configured channel width and applies stride two only to edges from its two input nodes; intermediate-to-intermediate edges stay at stride one. Preprocessing the older input after a prior reduction is a separate alignment operation. [C1, `cnn/operations.py`, `cnn/model_search.py`]

A CIFAR-style network starts with a bias-free $3\times3$, stride-one, padding-one stem from input channels to $3C_0$, followed by normalization. Initialize both cell-history inputs with that stem output. Stack $L$ cells, reducing at zero-based indices $\lfloor L/3\rfloor$ and $\lfloor2L/3\rfloor$, with distinct indices required. Spatially average the final feature map and apply a linear class head. The published search uses eight cells and $C_0=16$; the larger final model uses 20 cells and $C_0=36$.

~~~text
convolution_cell(older, newer, type_logits, local_weights, reduction, prior_reduction):
    states = [align_and_project(older, prior_reduction), project(newer)]
    for destination in [2, 3, 4, 5]:
        node = zeros(required_destination_shape)
        for source in range(destination):
            stride = 2 if reduction and source < 2 else 1
            probabilities = stable_softmax(type_logits[source, destination], op_axis)
            for candidate in saved_operation_order:
                x = states[source]; s = stride; w = local_weights[source,destination,candidate]
                if candidate == zero: result = zeros_like(x[:,:,::s,::s])
                if candidate == skip and s == 1: result = x
                if candidate == skip and s == 2:
                    u = ReLU(x); require even spatial sides and even output channels
                    result = BN(concat_channels(conv1x1(u, w.a, 2),conv1x1(u[:,:,1:,1:], w.b, 2)))
                if candidate in [avg_pool,max_pool]:
                    result = BN(pool(x, candidate, kernel=3, stride=s, pad=1, exclude_padding=true))
                if candidate in [sep3,sep5,dil3,dil5]:
                    k = kernel_size(candidate); dil = 2 if candidate in [dil3,dil5] else 1
                    result = x
                    for t in range(2 if dil==1 else 1):
                        u = depthwise_conv(ReLU(result),w.depth[t],k,dilation=dil,
                                           stride=s if t==0 else 1,pad=dil*(k-1)/2)
                        result = BN(conv1x1(u,w.point[t],1))
                require result.shape == node.shape
                node += probabilities[candidate] * result
        states.append(node)
    return concatenate(states[2:6], channel_axis)
~~~

For the taught search, batch normalization uses current-batch moments and no learned affine terms or running-statistic updates, including in the stem. For each channel over its batch/spatial participants, normalize by $\sqrt{\operatorname{var}(x)+\epsilon_{\mathrm{BN}}}$ after subtracting the mean; choose and save a positive numerical constant, here $\epsilon_{\mathrm{BN}}=10^{-5}$. Require enough participants for a meaningful batch statistic. Search evaluation therefore depends on the prescribed batching. The release has running buffers and an affine stem, and its `infer` switches to evaluation mode. These are explicit differences from the appendix's all-batch-statistics description, not assumptions about current library defaults.

### 4.2 Recurrent cell and language-model output

The recurrent construction below follows the released highway cell in detail, because the paper's brief description does not expose every gate. Use embedding and hidden width $H$ and a tied vocabulary embedding/decoder matrix $E\in\mathbb R^{V\times H}$. Tying means one parameter tensor receives both input-embedding and output-classifier gradients. The decoder has a separate zero-initialized vocabulary bias.

For one time step, concatenate current embedding $x_t$ and previous state $h_{t-1}$, after their respective training masks, and multiply by $W_0\in\mathbb R^{2H\times2H}$. Split the result into gate and candidate halves, $c_0$ and $u_0$, and form

$$
s_0=h_{t-1}+\operatorname{sigmoid}(c_0)\odot(\tanh(u_0)-h_{t-1}).
$$

For each learned node $j=1,\ldots,8$, use one destination matrix $W_j\in\mathbb R^{H\times2H}$ shared over all its predecessors and activation choices. For predecessor $i<j$, transform its masked state, split into $c_{ij},u_{ij}$, and define for each nonzero activation $f$,

$$
q_{ijf}=s_i+\operatorname{sigmoid}(c_{ij})\odot(f(u_{ij})-s_i),
\qquad s_j=\operatorname{BN}\!\left(\sum_{i<j}\sum_{f\ne\mathrm{zero}}p_{ijf}q_{ijf}\right).
$$

Candidates are tanh, ReLU, sigmoid, identity activation, and zero. The identity candidate applies identity to $u_{ij}$ **inside** the gated update; it is not an unconditional copy of $s_i$. The zero candidate contributes an exactly zero whole message. Its probability remains in the softmax denominator. Search normalizes $s_0$ as well as each learned node using non-affine current-batch statistics. Use 36 edge rows and five candidate columns. The output is $h_t=\frac18\sum_{j=1}^8s_j$, excluding $s_0$, as in the pinned genotype/release. The paper's phrase “all intermediate nodes” and simple initial-tanh description are less precise; this choice is declared rather than silently inferred. [P1, §3.1.2; C1, `rnn/model.py`, `rnn/model_search.py`, `rnn/genotypes.py`]

```text
recurrent_search_step(x, previous, input_mask, hidden_mask):
    c,u = split_halves(concat(x*input_mask,previous*hidden_mask) @ W0)
    state[0] = BN(previous + sigmoid(c)*(tanh(u)-previous))
    for j in [1,...,8]:
        total = zeros_like(previous)
        for i in [0,j):
            c,u = split_halves((state[i]*hidden_mask) @ W[j])
            p = softmax(alpha[i,j,:], axis=operations)
            for op in [zero,tanh,relu,sigmoid,identity]:
                if op == zero: continue                   # its probability remains in p
                proposal = u if op == identity else op(u)
                total += p[op]*(state[i]+sigmoid(c)*(proposal-state[i]))
        state[j] = BN(total)
    h = sum(state[1:9])/8
    return h, log_softmax(h @ transpose(E)+decoder_bias, axis=vocabulary)
```

The mask tensors contain ones in evaluation. For one predecessor with state 2, gate 0.5 and candidate value 4, the identity branch emits 3. The zero branch emits 0. If each has weight one half, the sum before batch normalization is 1.5. The release shares one non-affine normalization module across these calls. The tutorial uses current batch statistics under its stated search policy. [Release f276dd3, `DARTSCellSearch.cell` and `DARTSCell._compute_init_state`](https://github.com/quark0/darts/tree/f276dd346a09ae3160f8e3aca5c7b193fda1da37/rnn)

At training time, input and hidden masks are inverted Bernoulli masks with respective shapes batch-by-$H$, fixed across time and all nodes in one segment. The unmasked state remains on each highway bypass; only the matrix-transform input uses the hidden mask. The release additionally has vocabulary-row dropout applied only on lookup, time-locked embedding dropout, and time-locked output dropout. If enabled, each has its own mask; the tied decoder still uses the undropped $E$. Save probabilities and replay masks for numerical probes. At evaluation disable all dropout. Do not draw fresh masks on the positive and negative finite-difference evaluations.

The decoder computes $s_t=Eh_t+b$ and stable log-softmax over the saved vocabulary. Training compares it with the next token. A streaming predictor returns next-token probabilities and the updated hidden state; generation, if desired, starts with zero state and a supplied prefix, then uses a declared sampling or saved-order argmax rule, stopping on the end token or a finite token budget. Perplexity evaluation uses observed next tokens rather than feeding generated guesses back as targets.

Initialize the released-style recurrent matrices and embedding uniformly in $[-0.04,0.04]$, decoder bias zero. For the taught convolutional model, declare independent He-normal initialization with variance $2/\mathrm{fan\_in}$ for ReLU convolution kernels, Glorot uniform for the final linear head, and zero biases; these are explicit teaching choices, not recovered historical framework defaults. Initialize architecture logits at zero, matching the appendix's equal mixtures; the release instead uses small independent Gaussian values with scale $10^{-3}$. Equal logits do not imply equal operation outputs: independently initialized operations receive different gradients.

## 5. Compute architecture updates without corrupting real state

### 5.1 The approximate objective

The intended nested problem is

$$
\min_\alpha L_\alpha(w^*(\alpha),\alpha),\qquad
w^*(\alpha)\in\arg\min_w L_w(w,\alpha).
$$

Here $L_w$ uses $D_w$ and $L_\alpha$ uses $D_\alpha$. A one-step approximation uses $w'=w-\xi\nabla_wL_w(w,\alpha)$, with current $w$ held fixed as the starting point when differentiating. First-order DARTS uses only $\partial_\alpha L_\alpha(w,\alpha)$. Second-order DARTS uses

$$
g_\alpha=\partial_\alpha L_\alpha(w',\alpha)
-\xi\left[\nabla^2_{\alpha,w}L_w(w,\alpha)\right]v,
\qquad v=\nabla_{w'}L_\alpha(w',\alpha).
$$

The first term holds $w'$ fixed; the second restores the dependence through the virtual update. This is a mixed derivative times a vector, not a full Hessian inverse or an exact converged-inner gradient. For momentum stochastic gradient descent (SGD), the tutorial uses $w'=w-\xi(\mu b+\nabla_wL_w+\lambda_w w)$, treating the existing momentum buffer $b$ as fixed history. Its direct dependence on current architecture remains through the training gradient. Do not advance the real momentum buffer for this virtual computation. The architecture penalty is handled by its own optimizer rather than inserted twice into this derivative.

Set the tutorial virtual rate to the current real weight learning rate, $\xi=\eta_w$, including any declared segment-length scaling. Recompute it when that schedule changes. A separately tuned virtual rate defines another approximation and must be recorded. First-order mode omits the virtual step, equivalently $\xi=0$ in this interpretation. Initialize every new momentum buffer, Adam moment, and optimizer age to zero. [P1, p. 4, footnote 1]

**A source qualification that affects implementation.** The paragraph after Equation 6 suggests a zero training gradient makes the one-step architecture derivative equal the direct derivative. Consider $L_w=(w-a)^2/2$ and $L_\alpha=(w'-1)^2/2$ at $w=a=0$. The virtual value equals $w$, but its derivative with respect to $a$ is $\xi$; the outer derivative is $-\xi$, while the direct derivative at fixed $w$ is zero. Equality of values at a point does not remove their derivative dependence. Equation 7's correction remains necessary. This analytical counterexample requires no model execution and does not invalidate the implementable chain-rule formula.

### 5.2 Finite differences and two real optimizers

Approximate the mixed product with two fresh functional weight copies:

$$
H_{\alpha w}v\approx
\frac{\nabla_\alpha L_w(w+\varepsilon v,\alpha)-\nabla_\alpha L_w(w-\varepsilon v,\alpha)}{2\varepsilon}.
$$

If $\|v\|_2=0$, set the product to zero **before** computing a reciprocal. Otherwise the paper's starting perturbation is $\varepsilon=r/\|v\|_2$ with $r=0.01$. Verify finite $v$, $\varepsilon$, both perturbed tensors, and both resulting gradients; ensure the perturbation is representable in the chosen precision. If it is not, report a failed numerical step or explicitly change the finite-difference configuration; do not silently divide by zero or accept a nonfinite correction. This is a numerical scale, not a universal accuracy guarantee. Its computation must include every weight tensor in the same saved order.

Use the identical training examples, augmentations, starting recurrent states, dropout masks, and normalization policy for the two probes. Hold $v$ fixed during them. Do not backpropagate through the numerical construction of $v$ again in this manual formula. Each probe recomputes its own differentiable forward; no probe's weight, hidden state, running statistic, or random-generator advancement is committed to the live model. Restore by selecting untouched snapshots, not by assuming add/subtract operations exactly undo floating-point mutation.

The taught virtual step is unclipped, so the equation above applies as written. Real weight gradients can be globally clipped before momentum/decay. This is an explicit mismatch between the approximate virtual step and real optimizer, retained as a bounded approximation. The recurrent release uses clipped virtual gradients and a frozen clipping coefficient in its correction, clips $v$, and uses a different regularized real weight loss. These are further approximations, not the exact derivative of a general differentiable clipping map. An implementation that wants the derivative of a clipped virtual step must differentiate that complete map or derive its Jacobian; it cannot reuse the unclipped formula and call it exact. [C1, both `architect.py` files and recurrent search loop]

For the tutorial, choose the same scalar lower task/activation objective in the virtual gradient, paired probes, and real weight step. If temporal activation regularization is enabled for recurrence, add $\beta\,\operatorname{mean}_{t,b,c}(h_{t,b,c}-h_{t-1,b,c})^2$ over adjacent positions, batch entries, and hidden coordinates within the segment consistently in all lower-objective calls; omit this term when no adjacent pair exists. It is excluded from token-perplexity reporting and from the architecture validation task loss. Do not confuse this coefficient with architecture logits also sometimes named `alpha` in source flags.

The architecture optimizer is adaptive moment estimation (Adam) with its own first/second moments and successful-update age. Add the declared coupled penalty gradient $\lambda_\alpha\alpha$ once. With gradient $g$ and age $t$, use $m'=\beta_1m+(1-\beta_1)g$, $v'=\beta_2v+(1-\beta_2)g^2$, and bias-correct both at $t+1$; update by $-\eta_\alpha\widehat m/(\sqrt{\widehat v}+10^{-8})$. The real weight optimizer computes a fresh lower loss under the **proposed new** architecture, clips its task gradient if configured, adds $\lambda_w w$, updates $b'=\mu b+g_w+\lambda_w w$, and proposes $w'=w-\eta_w b'$. For recurrence choose $\mu=0$. Penalties and clipping order are explicit; decoupled decay would be another update rule.

~~~text
search_step(real_state, train_batch, architecture_batch, mode):
    snapshot weights, logits, both optimizer states, counters, RNG and stream states
    materialize transformed batches and named random masks for this step
    if either role has no scored targets: skip the whole paired update
    if mode == first_order:
        architecture_gradient = partial_logits(architecture_loss(weights, logits))
    else:
        train_gradient = gradient_weights(lower_loss(weights, logits))
        virtual_weights = weights - virtual_rate * (momentum * buffer
                                                   + train_gradient + weight_decay * weights)
        direct, direction = partial_logits_and_weights(
            architecture_loss(virtual_weights, logits))
        if norm(direction) == 0:
            correction = zeros_like(logits)
        else:
            epsilon = perturbation_radius / norm(direction)
            validate epsilon and immutable plus/minus weight copies
            plus = gradient_logits(lower_loss(weights + epsilon * direction, logits))
            minus = gradient_logits(lower_loss(weights - epsilon * direction, logits))
            correction = (plus - minus) / (2 * epsilon)
        architecture_gradient = direct - virtual_rate * correction
    propose Adam update of logits using architecture_gradient plus its own penalty
    recompute lower forward under old real weights and proposed logits
    compute real weight gradient; apply configured global clipping, then coupled decay
    propose real weight/momentum update
    prepare real stream advancement and next counters; discard every probe's state
    require all losses, gradients, probabilities, proposed weights/moments/states finite
    commit the paired update and its state together; otherwise retain pre-step snapshot
    return committed state or failed-step record
~~~

The pseudocode's loss calls always receive the fixed role-specific state and masks, even where omitted from the argument list for readability. Neither optimizer receives the other's parameters. Clear unwanted weight gradients from architecture backward before real weight differentiation. Do not differentiate the real weight step through the proposed architecture optimizer; it treats the chosen new logits as fixed. This paired atomic commit preserves the sequential mathematical update while preventing a failed weight step from leaving only architecture advanced.

For recurrence, maintain independent contiguous train and architecture streams and hidden states. Probe calls start from detached copies of each stream's current state and never advance either cursor. After proposing logits, the real lower forward supplies the next training hidden state. A separate forward on the architecture segment, under old real weights and proposed logits with its saved masks, supplies that stream's next hidden state; it does not update weights. Commit both detached states with the paired update, then advance each cursor by its actual segment length. Reset a stream when it wraps. This additional forward is charged to cost. It is a declared coherent alternative to carrying a hidden state produced by the release's temporary unrolled model.

Use full search batches for the tutorial. Splitting a batch changes current-batch normalization and can change the objective even if gradients are averaged. If memory forces microbatches, declare the new normalization participants and accumulate each loss numerator with its true denominator, then perform one architecture and one weight update for the intended aggregate. The released recurrent loop's optional small-batch path clears weight gradients inside the loop and advances architecture repeatedly; it is not equivalent to its advertised accumulation. No claimed batch-size equivalence relies on that path.

## 6. Turn a search checkpoint into a deployable model

### 6.1 Decode the graph, not the largest raw logits

For each edge, compute its softmax over **all** candidates, including zero. Select its highest-probability nonzero operation, then rank incoming edges by those winning probabilities. Keep two distinct predecessors per convolutional learned node and one per recurrent learned node. Resolve ties using the recorded operation order and then source-node order. The discrete operation has coefficient one: do not retain its probability or normalize the retained edges again. Preserve the convolutional concatenation and recurrent mean defined above. Validate acyclicity, available source indices, channel/stride compatibility, and the required incoming count before training.

~~~text
decode(logits, candidates, required_predecessors):
    genotype = []
    for destination in saved_destination_order:
        choices = []
        for source in valid_predecessors(destination):
            probability = stable_softmax(logits[source, destination], all_candidates)
            operation = stable_argmax(probability, exclude=zero)
            choices.append((probability[operation], source, operation))
        retain = stable_top_k(choices, required_predecessors)
        require enough distinct valid predecessors
        genotype.extend(unit_weight_edges(retain, destination))
    validate_complete_genotype(genotype)
    return genotype
~~~

An analytical boundary case explains why raw-logit ranking is wrong. With two candidates, nonzero/zero logits $(2,100)$ give the nonzero operation probability near zero; logits $(1,0)$ give probability about $0.731$. The second edge ranks higher even though its nonzero logit is smaller. Adding a constant to all logits on one edge leaves its probabilities unchanged but changes cross-edge raw-logit comparisons. Removing zero **before** the softmax would also change the specified ranking. Excluding zero from the winner guarantees an active edge; the paper's broader normalization-invariance explanation is unnecessary and does not hold for arbitrary independent branch rescaling.

### 6.2 Candidate selection is another training phase

Predeclare search seeds, snapshot times, the candidate-training budget, selection metric, and tie rule. Decode each permitted snapshot. Remove exact duplicate genotypes or explicitly count repeated trials as additional tuning. Every candidate starts with newly initialized operation weights and its own optimizer; inherited mixture weights are not the paper's fresh-training comparison. For the historical procedure, four search restarts yield candidates trained for 100 epochs on CIFAR or 300 epochs on PTB. Figure 3 also examines decoded intermediate snapshots; it is not a requirement to search every possible stopping time.

Train candidates using the discrete model described below and the declared weight-training partition. Evaluate on $D_s$ with a fixed protocol. Select the lowest classification error or token negative log likelihood, as declared; using perplexity gives the same ordering as negative log likelihood when token aggregation is correct. Break metric ties by the saved candidate identifier. A failed or nonfinite run is invalid and retains its reason; it cannot win by a missing metric. If every candidate is invalid, return “no selected architecture,” not a fabricated best result. Short training can favor quickly learning cells; retain the budget as a condition of the ranking.

Before final fitting, freeze the genotype, recipe, stopping rule, and exact data membership. The tutorial uses $D_f=(D_w\cup D_\alpha)\setminus D_s$ for final weight fitting and $V_f=D_s$ for final checkpoint selection; assert $D_f\cap V_f=\varnothing$ and record both sets. When selection reused architecture data, this default leaves that data out of final fitting, so $D_f=D_w$. When $D_s$ was independently reserved, the two search partitions can be combined for fitting. Keep the saved preprocessing fixed. The reused selection score remains adaptive development evidence, not an unbiased test estimate.

These set formulas apply to final fitting on the dataset used for search. For architecture transfer, discard that source-dataset membership: define $D_f$ as the target dataset's declared fitting set and $V_f$ as its disjoint target validation set, with a separate target test set. ImageNet uses target images/classes; WikiText-2 builds the declared target vocabulary and streams. Only the genotype crosses datasets. Initialize all target weights and optimizer state afresh and fit any newly required preprocessing on target $D_f$ only. A target recipe without a validation set must use a frozen terminal-checkpoint rule; a validation-triggered recurrent optimizer still requires a nonempty target $V_f$.

The historical CIFAR final script instead fits the complete original training set, including the half held out during search. To follow that data policy, set $D_f$ to the complete original training set and $V_f=\varnothing$, freeze the 600-epoch recipe, and use its terminal checkpoint with no further validation-based choice from those fitted examples; a separate reserved validation set is another declared deviation. Do not merge a set and then continue calling it held-out validation. The recurrent tutorial's validation-triggered optimizer switch requires a nonempty $V_f$ excluded from $D_f$; its history and checkpoint choices use that set. Save the selected data policy with the final model. These alternatives change comparison with published results and must not be conflated. [C1, `cnn/train_search.py`, `cnn/train.py`, `rnn/train.py`]

After selection, instantiate the larger target network from the genotype and initialize it again. Discard all search/candidate weights, logits, architecture moments, and hidden states for the paper-style final run. Train for the predeclared final budget, with any checkpoint-selection rule using a validation set only. Freeze that choice before the test evaluation. Test monitoring in a public script is not a justification for adjusting the final recipe against test results.

### 6.3 Historical settings and an explicit final-training contract

The table records source settings, not universal recommendations. The tutorial's normalization, input preprocessing, vocabulary, paired-state handling, and finite-difference randomness choices remain the declared differences above.

| Phase | Weights, duration, and regularization | Architecture update |
| --- | --- | --- |
| CIFAR search | Eight cells, initial channels 16, batch 64, 50 epochs; SGD peak rate 0.025, momentum 0.9, weight decay $3\times10^{-4}$, cosine decay to zero in the paper; real gradient norm cap five in code. | Adam rate $3\times10^{-4}$, moments $(0.5,0.999)$, decay $10^{-3}$. |
| CIFAR final | 20 cells, initial channels 36, batch 96, 600 epochs; same SGD base settings, cutout, auxiliary loss coefficient 0.4, path-drop probability increasing to 0.2. | None; genotype fixed. |
| PTB search | Embedding/hidden width 300, batch 256, 50 epochs, nominal truncated segment 35; SGD rate 20, no momentum, decay $5\times10^{-7}$. | Adam rate $3\times10^{-3}$, moments $(0.9,0.999)$, decay $10^{-3}$. |
| PTB final | Width 850, batch 64; SGD followed by averaged SGD; rate 20, decay $8\times10^{-7}$, global gradient cap 0.25 in code. Source reports about three GPU days, not a transferable stopping rule. | None. |
| ImageNet transfer | 14 cells, initial channels 48 in release; 224-pixel inputs, batch 128, 250 epochs; SGD rate 0.1 multiplied by 0.97 each epoch, decay $3\times10^{-5}$; smoothing 0.1 in code. | Reuse the CIFAR genotype, not its weights. |
| WikiText-2 transfer | Width 700, decay $5\times10^{-7}$, hidden dropout 0.15; other settings follow the recurrent final recipe. | Reuse the PTB genotype, not its weights. |

[P1, Appendix A; C1, search/final training scripts]

For convolutional final training, use the same discrete operations, with affine batch normalization where the released discrete operation contains it. Initialize scale to one, offset to zero, running mean to zero, and running variance to one. Pooling loses the extra search-only normalization. For an unambiguous tutorial convention, compute training normalization with biased batch variance; update running mean/variance by an exponential average with new-batch weight 0.1, using that same variance convention. Commit those buffers only with successful real training steps. Evaluation uses the saved buffers and no dropout. This declared convention need not reproduce a framework's unbiased running-variance estimator.

Apply path dropout after each selected operation during training: sample an independent per-example scalar mask, broadcast across channels/spatial positions, multiply by zero or $1/(1-p)$, then sum incoming edges. The released rule exempts pure identity edges; factorized reduction remains eligible. Require $0\leq p<1$; for CIFAR increase it linearly from zero to 0.2 over the planned final-training progress. The ImageNet recipe below instead uses zero path dropout. It is disabled at evaluation. Cutout, when enabled, zeros a sampled square of side 16 in the normalized CIFAR image, clipped to image boundaries; it modifies training inputs only.

The released CIFAR auxiliary classifier receives the feature map after the second reduction. Its spatial size is $8\times8$: ReLU, $5\times5$ average pooling with stride three, pointwise convolution to 128 channels, batch normalization, ReLU, $2\times2$ convolution to 768 channels, batch normalization, ReLU, flatten, and a class linear layer. Add $0.4$ times its cross-entropy to the main-head loss. It trains the shared backbone and its own parameters, then is omitted from inference. Validate these sizes; a different input resolution requires a newly specified head rather than copying this fixed geometry. Initialize its kernels/head as in §4.1 and include its parameters once in the weight optimizer.

For the taught CIFAR schedule with $T$ planned successful updates, use $\eta_w(u)=\eta_{\min}+\tfrac12(\eta_{\max}-\eta_{\min})(1+\cos(\pi u/T))$ at progress $u$, with explicit endpoint and no advancement on a rejected step. Paper-style $\eta_{\min}=0$ differs from the released search floor 0.001. Changing the duration requires specifying a new curve over that duration; truncating a longer run is another comparison. No warm-up is needed to define the original recipe. Adding one is a separately evaluated adaptation, not an established DARTS requirement.

For ImageNet, set initial width $C_0=48$. Every stem convolution is bias-free, kernel three, stride two, and padding one. The first block is convolution from three channels to $C_0/2$, batch normalization, ReLU, convolution to $C_0$, and batch normalization. Its output initializes the older cell history. The second block is ReLU, convolution from $C_0$ to $C_0$, and batch normalization; its output initializes the newer history. A $224\times224$ input therefore passes through spatial sizes $112$, $56$, and $28$. Before the first cell, factorized reduction aligns the older $56\times56$ history to $28\times28$; the newer history uses the ordinary pointwise projection. Initialize the prior-reduction flag to true. In the 14-cell network, reductions at zero-based cell indices four and nine produce $14\times14$ and $7\times7$ maps. End with $7\times7$ average pooling, flattening, and the class linear head.

The ImageNet auxiliary head receives the second reduction's $7\times7$ map: ReLU, $5\times5$ average pooling with stride two and no padding, pointwise convolution to 128, batch normalization, ReLU, $2\times2$ convolution to 768, ReLU, flatten, and a class linear head. The pool reduces seven to two and the last convolution reduces two to one. Unlike the CIFAR auxiliary head, it omits the second normalization. Do not use the release's stale input-size comment to construct it. Use label smoothing target $(1-\epsilon)y+\epsilon/K$, with $\epsilon=0.1$ and $K$ classes, for main and auxiliary losses. ImageNet uses momentum 0.9, gradient norm cap five, auxiliary coefficient 0.4, and zero path dropout in the released command. Its rate, decay, batch, and duration are in the table. These choices override the CIFAR path-drop schedule; other input resolutions require a separately traced geometry. [C1, `cnn/model.py`, `cnn/train_imagenet.py`, README]

For the taught final recurrent model, remove search-only batch normalization, retain the decoded gated operations and mean of states 1–8, and initialize all recurrent/embedding tensors afresh as in §4.2. Use row dropout 0.1 on embeddings, locked embedding dropout 0.2, cell-input dropout 0.75, hidden-transform dropout 0.25, and locked output dropout 0.75, as in the PTB release. Dropout rates refer to different masks and do not add into a single probability. Compute logits from the output-dropped hidden state during training; the persistent hidden state itself is the undropped cell output. Recurrent targets are next tokens, not a sequence-level label.

For a concrete tutorial schedule, choose a finite epoch budget and fixed 35-token segments, shortening only the last segment of a stream. Use rate 20 at full length and scale by actual segment length divided by 35 for that shorter segment. This differs from the release's sampled segment lengths. Add temporal regularization with coefficient 0.001, defining its mean over time, batch, and hidden coordinates; use the same mean in search if enabled there. Clip the aggregate task gradient to norm 0.25 before adding coupled weight decay. Detach and carry hidden state between contiguous segments, reset on wrap, and use one update per full declared batch. Such choices define an executable recipe without claiming its final perplexity.

The final recurrent optimizer may switch from SGD to averaged stochastic gradient descent (ASGD). At each epoch, evaluate a fixed validation stream without dropout, from zero state, summing negative log likelihood and scored-token count. Maintain validation history. After more than five previous epochs, trigger the switch if the current loss exceeds the best loss excluding the five most recent recorded epochs, following the release's nonmonotone rule. Once switched, continue ordinary zero-momentum, coupled-decay SGD steps and maintain the tutorial's explicit arithmetic average of the subsequent raw iterates: $a'=(qa+w')/(q+1)$, with count $q$ initially zero and the initial accumulator $a$ a zero tensor matching the weights. This declared arithmetic averaging avoids silently depending on a library's averaging schedule. Evaluate the average through a functional copy; never overwrite the live iterate and then resume as if it were unchanged. Select either raw or averaged deployment weights according to the predeclared validation rule, and label which was selected.

### 6.4 Durable state and final outputs

~~~text
build_reported_model(config):
    for declared search_seed:
        initialize all search parameters and phase-owned state
        run finite paired search budget; save complete permitted snapshots
        decode valid snapshots into genotypes
    for unique permitted genotype:
        initialize fresh discrete candidate and optimizer
        train for candidate budget; evaluate fixed selection data
        save candidate result, configuration, seed, and failure status
    winner = select_valid_candidate_using_declared_rule()
    if no winner: return failed_selection_record
    initialize fresh target-size model from winner.genotype
    construct the saved final-fitting and final-validation sets; assert no overlap
    train final model on final-fitting data under the declared stopping/validation rule
    prepare selected deployment weights and complete resumable state separately
    freeze all selection decisions; evaluate final test once
    return genotype, preprocessing, selected_weights, prediction_contract, results
~~~

An exact search-resumption checkpoint contains weights, architecture logits, both optimizers and their ages, current phase, successful-update/epoch counters, schedule positions, random states, operation order, data/split identifiers, iterator permutations/cursors, both detached recurrent states, normalization buffers if present, and candidate/snapshot records. Search weights alone are insufficient. A final recurrent checkpoint additionally separates raw iterates from averaged weights/count and records validation history. Selection updates are prepared **before** checkpoint serialization: new best metric, selected model identifier, and stopping counters must correspond to the saved current version. Write the complete state atomically; a partial file is not a successful checkpoint. Bound numerical-failure retries in configuration; exhausted retries terminate with the last valid state and a failure record.

Deployment includes the discrete genotype, input/class or token schema, saved preprocessing, target dimensions, selected weights and normalization buffers, and output semantics. An image predictor returns logits/probabilities in saved class order and optionally a saved-order argmax label. A language predictor returns next-token probabilities and updated hidden state under the supplied stream; batch evaluation returns total negative log likelihood, token count, and $\exp(\mathrm{NLL}/n)$ for $n>0$. Empty evaluation has no perplexity. No architecture optimizer, search mixture, path dropout, auxiliary classifier, or training-only mask belongs in deployment. Resume state and deployment state are separate artifacts even if packaged together.

## 7. Cost, use cases, and changes that require linked decisions

Search computes all candidate operations, including candidates that will be discarded. With $L$ convolutional cells, $E$ candidate edges per cell and $O$ operations, cost sums the actual operation costs across $LEO$ branches; architecture sharing reduces logit parameters, not all branch computation. The first-order paired update has architecture and real-weight forward/backward passes. The second-order version adds a virtual-training pass and two finite-difference training probes, for five forward/backward pairs rather than two in this straightforward implementation. The recurrent carry-state policy adds a forward-only architecture pass. This is an accounting model, not a measured runtime ratio.

Memory includes all branch weights and activation graphs, weight momentum, architecture moments, immutable parameter snapshots/probes, recurrent states and masks, and any normalization buffers. Finite differences avoid materializing a full mixed derivative matrix but do not remove backpropagation or activation memory. Recurrent cost also scales with sequence length and hidden matrix dimensions. Charge search restarts, candidate training, rejected/failed attempts, final training, and selection diagnostics separately. Report both search cost and total cost; the original table's search column alone is insufficient for adoption.

Use DARTS when the task admits a manageable, meaningful candidate-operation family, several independent data roles, and budget for shared search plus fresh candidate/final training. The genotype is portable only where its operation shapes and information paths remain meaningful. A standard convolutional candidate set cannot choose an absent long-range interaction, change tokenization, or invent a new recurrence. If a hand-designed baseline already meets the target, search overhead requires a concrete expected advantage, not only an attractive differentiable formulation.

The changes below are implementable adaptations, not empirical recommendations. Compare the original structure/recipe, the changed structure with that recipe, and the changed structure with a bounded retuning budget; where tuning effort differs, give the original the same budget. Inspect both mixed-objective behavior and fresh discrete-candidate outcomes.

For masked-target applications, an empty-target paired batch advances both data cursors past their consumed segments, resets both recurrent states to zero, and records the skipped data; it does not advance parameters, optimizer ages, or successful-update schedules. This deliberate reset avoids carrying a state computed on an undefined update path. Put a finite attempted-batch/epoch cap alongside any successful-update budget so repeated skips cannot cause an infinite run. Numerical failures instead use the bounded retry policy on the same pre-step state. Reject a dataset role with no usable targets before starting.

### 7.1 Add or remove candidate operations

First specify the new operation's input/output shape, stride behavior, parameters, cost, normalization, and differentiability. Instantiate its weights independently for each required convolutional cell/edge; recurrent sharing must be explicitly chosen. Preserve existing tensors by semantic names, not list positions. For an added operation with desired initial probability $0<\delta<1$, retain old logits and set

$$
\alpha_{\mathrm{new}}=\log\sum_o\exp(\alpha_o)+\log\frac{\delta}{1-\delta}.
$$

Its probability becomes $\delta$ and old probabilities scale by $1-\delta$. This does **not** preserve the old function: the message becomes $(1-\delta)m+\delta o_{\mathrm{new}}(x)$. Initialize the new branch with finite nonzero outputs using its activation-appropriate scale; zeroing its entire branch can suppress upstream learning. Its weight gradient is initially multiplied by $\delta$, while its architecture gradient depends on how its output differs from the mixture. Extremely small $\delta$ may delay learning enough to bias selection.

Reset the changed architecture row's Adam moments and age, retaining other unchanged rows only if optimizer ages are represented per row. Otherwise restart the architecture optimizer as a declared phase transition. Initialize new branch optimizer state to zero; keep unchanged weight moments only when weights and their training role remain unchanged. A short, predeclared architecture-frozen phase can train new weights before competition, but charge those updates and keep existing branches' update policy explicit. Tune its duration and architecture rate against candidate outcomes, not a universal ratio. Removing an operation drops its weights/moments and renormalizes remaining probabilities, which also changes the function. Recheck every node has enough eligible nonzero edges before decoding.

### 7.2 Change depth, width, or mixture temperature

A decoded genotype can be instantiated at new depth/width without transferring tensors. Maintain even reduction widths and supported spatial geometry, initialize the new network afresh, and reset optimizer/normalization/hidden state. The same rate is only an initial comparison: depth changes path lengths and residual accumulation; width changes parameter scale and matrix cost. Recheck clipping frequency, activation/gradient scale, the search-to-target ranking, and whether the planned updates allow the larger candidate to learn. Do not infer from Appendix B that depth alone worsens search; width changed simultaneously.

If search depth changes, shared architecture logits receive summed contributions from a different number of cell uses. Reusing logits can define an initial prior, but resized operation weights still need fresh initialization and a declared weight-training period before architecture updates. Reconsider the architecture rate separately from the weight rate and virtual step. Dividing architecture gradients by usage count changes the optimization rule; it is not an automatic correction justified by the paper.

For a temperature $\tau>0$, define $p_o=\operatorname{softmax}(\alpha_o/\tau)$. Changing temperature alone changes mixtures and gradient scales. Rescaling logits to $\alpha'=\alpha\tau'/\tau$ preserves initial probabilities when moving to $\tau'$, but does not preserve Adam moments, the logit penalty, or subsequent learning. Restart architecture moments at this explicit phase transition, retain compatible branch weights, and retune architecture rate/penalty with a fixed comparison budget. Lower temperature does not guarantee valid discrete topology or eliminate the final selection problem; ties and incoming-edge pruning remain.

### 7.3 Change normalization or batch size

Batch normalization changes what each branch emits and introduces batch composition into architecture comparisons. Reducing batch size therefore changes more than estimator noise. If replacing it with group normalization in a convolutional candidate, choose a group count dividing $C$, compute mean/variance over each sample's channels within the group and spatial coordinates, normalize with the saved positive epsilon, then apply channel scale/offset initialized to one/zero. There are no running moments. Apply the replacement consistently to specified normalization sites, including preprocessing/stem, and record whether the search-to-final normalization difference is retained or removed. Do not silently add normalization to an identity candidate, which would change its definition.

Start a new search for this altered candidate family. Existing convolution tensors may initialize matching sites, but discard incompatible normalization state and restart affected optimizers; new affine parameters receive gradients immediately. If reusing weights, compare against a fresh start because their prior branch rankings were learned under different statistics. Recheck rates, branch-output scale, gradient caps, and selection rankings. A full-batch equivalence claim cannot be rescued by gradient accumulation when the normalization participants differ.

### 7.4 Transfer recurrent cells to continuous forecasting

For a concrete cross-domain adaptation, process a series as consecutive, nonoverlapping segments and predict the next observation at every eligible time step. This is a streaming predictor: its inputs are the current sensor vector and the prior hidden state, not an independent fixed-history window. Feed each observation once. At position $t$, consume $x_t$ and score target $y_{t+1}$ only when both belong to the same data role. The retained state can summarize earlier history; truncating backpropagation limits gradient reach, not that information history.

Fit per-channel means/scales on weight-training history; omit channels never observed there, impute remaining missing inputs with their training mean, standardize, and append observation indicators. Persist this schema and reject unsupported input layouts. An always-constant channel uses a declared unit scale. Missing future targets do not become zero labels: sum squared errors only over observed target coordinates across all scored positions and batch series, then divide by that exact coordinate count. Record the count for budgets and evaluation. If a paired batch has no observed targets in either role, use the cursor-advance/state-reset skip policy above. Its loss is undefined, not zero.

Replace token lookup with a learned linear map from the resulting feature vector to $H$, and replace the tied vocabulary decoder with an independent linear map from $H$ to the target channels. Initialize both with Glorot uniform and zero biases; initialize recurrent matrices as above. There is no vocabulary or weight tying to preserve. Train the maps in the weight parameter collection; architecture still controls gated cell operations. Predict standardized next values and invert saved target scaling for physical units. Return the next prediction and detached updated state. The deployment caller supplies that state on the next observation, or explicitly starts a new stream from zero. This procedure delivers one-step predictions; it does not invent future exogenous inputs for multi-step rollout.

For example, a two-step segment consumes $x_0,x_1$ and scores $y_1,y_2$. Detach its state after $x_1$. The next segment consumes $x_2,x_3$ and scores $y_3,y_4$, continuing from that detached state. Observing $x_2$ as a future label earlier does not mean it was already fed as an input. Never feed overlapping windows while also carrying this state. Omit a final target if it lies outside the series or data role. For this taught search, batch distinct series into equal-length segments with real input positions throughout and at least two active series for recurrent batch normalization. Do not pad. Group shorter tails by equal valid length; any tails that cannot form such a batch are excluded before the run and their count is recorded in the data manifest. Reject a configuration with no usable batch. Keep separate state per series. Missing sensor values are imputed real time positions, distinct from absent padded positions; missing target coordinates remain masked. Temporal regularization uses adjacent real positions within each segment only. These restrictions avoid silently mixing padded states into normalization or regularization.

Use chronological weight-training, architecture, selection, and test intervals. Reset each series state at every series start, data-role boundary, or wrap; never carry a later role's state into an earlier one. Keep input/target pairs inside their assigned role, with any forecast-horizon gap declared when constructing splits. Changing segment length changes gradient reach. Compare equal observed-target budgets and adjust schedule duration accordingly. Reassess rates, virtual-step size, clipping, and temporal regularization because squared-error scale differs from token likelihood. No token-language perplexity claim transfers to this task.

## 8. Concrete limits and possible improvements

**The relaxed objective and decoded objective differ.** Multiple simultaneous branches can cooperate; keeping only a few changes information flow and weight competition. High probability does not establish an operation's standalone contribution. A practical improvement is to compare the ordinary decoder with a fully specified removal-based candidate generator, then freshly train both. The procedure below is an engineering proposal informed by the later selection research, not a claimed new algorithm or a literal reproduction of its recovery schedule. [R4]

~~~text
removal_candidate(snapshot, fixed_batches, budget):
    load copy(snapshot); freeze logits; coefficient = softmax_per_edge(logits)
    measure(mask):
        save all persistent buffers, random state, streams, hidden state and iterator position
        reset evaluation streams/hidden state; disable dropout
        num = count = 0
        for batch in fixed_batches in fixed order:
            run search model with coefficient*mask at EVERY occurrence of each logical edge
            num += sum of supervised losses; count += number of supervised images or tokens
        restore saved nonparameter state even if evaluation failed
        require count>0 and finite(num); return num/count
    for e=(cell_type,source,destination) in saved seeded order:
        base = measure(all_ones)
        for o in eligible_nonzero_operations[e]:
            mask = all_ones; mask[e,o]=0             # coefficients do not renormalize
            score[e,o] = measure(mask)-base
        chosen[e] = first_argmax(score[e,:],saved_op_order)
        coefficient[e,:] = one_hot(chosen[e]); freeze row as discrete
        discard weights referenced only by deleted paths; retain shared recurrent matrices
        recover active weights with new zero optimizer, reset hidden state and budget steps
    for type,destination in saved order:
        base = measure(all_ones)
        for each retained incoming e=(type,source,destination):
            mask = all_ones; mask[e,:]=0
            edge_score[e] = measure(mask)-base
        keep first k incoming edges by descending edge_score then saved source order
        # k=2 for convolutional cells, k=1 for recurrent cells
        delete other edges at all occurrences; remove weights only if no remaining references
        recover active weights with fresh optimizer/hidden state for budget steps
    return surviving (cell_type,source,destination,chosen_op) tuples in declared output order
~~~

Two normal cells share the same logical logit row. A removal trial zeros that row in both cells while keeping the cells' candidate kernels distinct. Removing one recurrent activation leaves the destination matrix live wherever another path still reads it.

A logical edge here is identified by cell type, source, and destination. In the convolutional network, apply each removal or replacement simultaneously to every cell instance of that type, while preserving distinct local operation weights. Delete a parameter or optimizer object only when no surviving computation references it. In particular, recurrent destination matrices shared across activation choices and predecessors remain whenever their node survives. These ownership rules also apply during recovery.

For evaluation inside this procedure, disable dropout and use identical fixed batches with the declared search normalization; reset language streams before each complete loss measurement. Recovery starts from retained branch weights, with zero optimizer buffers, a predeclared short learning-rate schedule, and no architecture update. Reset recurrent hidden state at each new recovery run. The supplied recovery budget may be zero, but record that choice. Loss is aggregated over actual images/tokens, not a mean of unequally sized batch means. Require finite scores; an invalid comparison fails the proposal rather than silently dropping an option. After topology pruning, instantiate the **final discrete** normalization regime and freshly train the returned genotype alongside the ordinary decoder under the same candidate protocol. Include removal/recovery cost in the total budget and give a baseline equivalent tuning effort. Any improvement remains to be measured.

**A small proxy can rank cells differently from the target network.** Width, depth, normalization, path dropout, and training length change together between search and final evaluation. A bounded remedy is staged candidate evaluation: predeclare a candidate set and two target-relevant budgets, train all candidates from scratch at the first, retain a fixed number by selection score, and train survivors freshly at the second target size. Retain an ordinary single-stage baseline with the same total budget. Initialize and reset all state at each new size; do not claim the earlier weights are function-preserving. This costs additional training and still risks pruning slow-learning cells. Diagnose rank reversals rather than attributing every final failure to architecture gradients.

**The search family has hard representational and cost limits.** A local convolution family cannot select an absent global operator; a fixed-width recurrent state cannot preserve arbitrary input history. Add a concrete compatible operator using §7.1 or change state width using §7.2; do not relabel an absent operation as a tuning parameter. If deployment imposes a hard parameter, memory, or operation-count limit, compute it on the fully instantiated decoded target model, including stem/head. Reject infeasible candidates before final selection and choose among the feasible candidates by the declared metric; if none qualify, return no feasible architecture. Mixture probabilities alone are not a hard deployment guarantee, and operation count is not measured latency.

**Shared training may favor fast-learning branches.** Identity and simple operations can acquire useful scores before complex branches learn. Longer search can also increase adaptive overfitting or discretization damage. Track branch probabilities alongside branch-output/gradient scale and periodically evaluate the predefined decoded snapshots under the candidate budget. A fixed weight-only warm-up or stronger lower-objective regularization is an implementable comparison, but changes initial learning and search cost. Use fresh search weights, keep logits fixed during warm-up, initialize architecture moments only when its updates begin, and predeclare the warm-up duration and later schedule. Do not prescribe a universal curvature threshold or promise that eliminating skip connections improves the result. [R3]

## 9. Evidence boundaries and source map

The key method can be reconstructed despite bounded paper/release differences. This report specifies its own exact initialization, batch-statistic policy, finite-difference state handling, vocabulary rules, recurrent regularization consistency, and final averaging convention. It does not reconstruct undocumented historical framework/random states or promise identical published scores. The zero-training-gradient prose issue is resolved analytically using the paper's chain-rule equation. The optional recurrent microbatch path is excluded from the taught full-batch procedure. No core implementation step is deferred merely because training data or compute are unavailable.

External evidence changes concrete decisions: ENAS limits attribution of shared-weight efficiency; finite-step hyperparameter work limits claims about exact nested optimization; later robustness work motivates separating mixed-loss progress from decoded quality; selection work motivates evaluating the decoder itself. These are source-supported reasons to make comparisons, not measurements of the proposed tutorial variants. Independent document review, implementation success, and empirical benefit remain separate acceptance layers.

| Identifier | Source and use |
| --- | --- |
| P1 | [Liu, Simonyan, and Yang, DARTS, arXiv:1806.09055v2](https://arxiv.org/abs/1806.09055v2). Supplied full manuscript, visually inspected figures/algorithm/tables, Appendices A–C. |
| C1 | [Author repository at commit f276dd3](https://github.com/quark0/darts/tree/f276dd346a09ae3160f8e3aca5c7b193fda1da37). The review used eighteen files as evidence. |
| R1 | [Pham et al., Efficient Neural Architecture Search via Parameter Sharing, 2018](https://proceedings.mlr.press/v80/pham18a/pham18a.pdf). Earlier shared training and architecture-selection procedure. |
| R2 | [Franceschi et al., Bilevel Programming for Hyperparameter Optimization and Meta-Learning, 2018](https://proceedings.mlr.press/v80/franceschi18a/franceschi18a.pdf). Finite-step optimization dynamics and optimizer state. |
| R3 | [Zela et al., Understanding and Robustifying Differentiable Architecture Search, arXiv:1909.09656v2](https://arxiv.org/pdf/1909.09656v2). Curvature, discretization, and regularization in the studied search spaces. |
| R4 | [Wang et al., Rethinking Architecture Selection in Differentiable NAS, arXiv:2108.04392v1](https://arxiv.org/pdf/2108.04392v1). Selection as a distinct source of failure; operation/topology removal and recovery. |

Full primary-source review and analytical traces are document evidence only; no implementation or outcome claim follows from them.
