# Parameter-Efficient Orthogonal Finetuning via Butterfly Factorization

Weiyang Liu, Zeju Qiu and colleagues, International Conference on Learning Representations (ICLR), 2024. This study follows the supplied 34-page arXiv v2 paper, including its appendix, and checks the authors' April 2024 software integration against a later library revision. [Conference record](https://proceedings.iclr.cc/paper_files/paper/2024/hash/a63ce8e6867a1bf4b4ca62e5077814d9-Abstract-Conference.html) · [Supplied version](https://arxiv.org/pdf/2311.06243v2)

## When the method fits

Orthogonal Butterfly (BOFT) adapts a pretrained layer by learning a shared rotation of the input coordinates of every output neuron. A sequence of small rotations, each regrouping the coordinates, lets distant coordinates interact with few trainable numbers. The frozen weights still provide the task's starting features. This is a plausible design when a common change of coordinates can make those features useful and the task permits an inexpensive new head or controller where necessary. The experiments measure individual adapted systems and report several favorable accuracy/size trade-offs. They do not establish that preserving angles causes transfer, that every task needs global mixing, or that fewer trainable coordinates mean shorter training. [Paper, §§3–7 and Appendix A](https://arxiv.org/pdf/2311.06243v2)

## From a common rotation to a butterfly

Full finetuning can move neurons independently. Low-Rank Adaptation (LoRA) freezes the base and adds a learned product of two thin matrices, restricting the rank of its additive change. Earlier Orthogonal Finetuning (OFT) applies a common orthogonal map to pretrained neuron vectors. A dense rotation is costly, while a block-diagonal rotation can mix coordinates only inside the original disjoint blocks. BOFT borrows the wiring of fast Fourier transforms. It learns the small orthogonal blocks and fixes the coordinate permutations between stages. There are no Fourier coefficients, complex arithmetic or frequency-domain inputs in the adapter. [OFT](https://proceedings.neurips.cc/paper_files/paper/2023/hash/faacb7a4827b4d51e201666b93ab5fa7-Abstract-Conference.html) · [LoRA](https://openreview.net/forum?id=nZeVKeeFYf9) · [Learned butterfly transforms](https://proceedings.mlr.press/v97/dao19a.html) · [BOFT, §§2–4](https://arxiv.org/pdf/2311.06243v2)

Let $d$ denote input width, $o$ output width, $b$ the local square block width, $r=d/b$ the number of blocks per stage and $m$ the **actual number of multiplicative stages**, including the first block-diagonal stage. The paper stores output neurons as columns of $W^0\in\mathbb R^{d\times o}$. In a linear layer that stores rows, write $W_0=(W^0)^\top$. The column rotation is $R W^0$, with $R=F_{m-1}\cdots F_0$. Each $F_j=P_j D_j P_j^\top$ rearranges the coordinates around its own block-diagonal $D_j$. For row-batched activations $X$, the released layer computes

$$
W_* = \operatorname{diag}(s)W_0 R^\top,\qquad
Y=(X R W_0^\top)\operatorname{diag}(s)+c .
$$

Here $s$ is a learned per-output gain initialized to one, and $c$ is the existing or explicitly trained bias. Each successive regrouping doubles the span a coordinate can reach, up to a window of $b2^{m-1}$. Within that window some legal parameter choices still give zero coupling, including identity initialization. One stage gives block OFT. With $r$ a power of two, $1+\log_2 r$ stages give full structural reachability. For $b=2$, this takes $O(d\log d)$ free block coordinates. For general $b$, each stage contributes $r b(b-1)/2$ skew coordinates. The resulting parameter count $md(b-1)/2$ counts local coordinates before redundancies between factors. The library allocates full raw arrays with $md b$ entries plus $o$ gains, any trainable biases and additional modules. A gradient buffer and the two Adam moment buffers are shaped like the stored parameters. The original implementation also materializes square permutations and rotation products. [Equations 1–3, Figures 2–5](https://arxiv.org/pdf/2311.06243v2) · [Original layer](https://github.com/huggingface/peft/blob/811169939ff466199cdd48767a10ca48497e03f7/src/peft/tuners/boft/layer.py)

Figures 2–4 draw paths between input and output coordinates. In Figure 4 the eight-coordinate diagram doubles the spacing of connections between successive stages. Appendix H Figure 18 makes the same change of spacing visible inside larger colored blocks. Following paths shows how to achieve dense connectivity with sparse factors. It cannot tell which paths will carry signal after training. Figure 5 fits random dense $512\times512$ orthogonal targets across ten seeds. Figure 19 repeats a related reconstruction with ten learned $1024\times1024$ targets from DINOv2. Adding stages can reduce matrix fitting error at a given block width. These are measurements of approximation error, independent of downstream test accuracy. [Figures 2–5, 18–19](https://arxiv.org/pdf/2311.06243v2)

### Geometry, gains and limits of the parameterization

With unit gains, $W_*W_*^\top=W_0W_0^\top$. Thus neuron lengths, pairwise inner products and all singular values are preserved. For nonzero neurons this also preserves distances between normalized rows and the hyperspherical energy defined from their reciprocal distances wherever finite. Positive row gains preserve those normalized directions but can change singular values. Mixed signs can reverse pairwise cosines, and a zero gain removes a row's direction. For example, gains $(2,1)$ applied to a two-dimensional identity base change its largest singular value to 2. Two identical nonzero base rows with gains $(1,-1)$ change their mutual cosine from 1 to $-1$. The library leaves its gains unconstrained. Bias, a new task head and a trainable controller can also change network behavior independently of this layer geometry. [Paper, §§2 and 5](https://arxiv.org/pdf/2311.06243v2) · [Original gain allocation and forward](https://github.com/huggingface/peft/blob/811169939ff466199cdd48767a10ca48497e03f7/src/peft/tuners/boft/layer.py#L296-L320)

For a pure shared rotation, matching row Gram matrices is necessary for exact adaptation and sufficient for the existence of some orthogonal transform of the input space. The prescribed butterfly and finite Cayley blocks further restrict that transform. The additive change $W_0(R^\top-I)$ can have high rank even with few trainable parameters. Conversely, LoRA can alter relationships that no shared rotation preserves. Setting every later stage to identity recovers one-stage OFT; the quarter-turn example below mixes formerly separate groups and witnesses the larger family. Theorem 1 and Appendix F extend the *ideal orthogonal-factor family* to products of $d-1$ butterfly/transpose pairs under the stated binary construction. This is a larger family than one practical stack. Each finite real Cayley block has determinant $+1$ and lacks eigenvalue $-1$; for example, an exact reflection cannot be produced by any product of these rotations alone. Output gains can introduce reflections of output coordinates through a different parameter. Section 5 derives spectral preservation from orthogonal multiplication. Appendix G discusses the topology of specific orthogonal butterfly families and bounds changes in scalar butterfly matrices under parameter perturbations. Neither argument proves semantic preservation or excludes bad minima in the downstream loss. [Theorem 1 and Appendices F–G](https://arxiv.org/pdf/2311.06243v2)

## Implementation, from configuration to export

The following reconstruction targets an ordinary real, dense linear layer with one adapter. It gives a differentiable block implementation and explicit training/export contracts. The released convolution wrapper has its own filter flattening and weight layout. A fused projection may share one input rotation across all its output rows, whereas independently wrapped query, key and value projections learn three rotations. An adapter trained in one layout cannot simply be assigned to the other. Before attaching one to tied weights, preserve a common adapted value at every use or explicitly untie and document it; the single-layer export below rejects conflicting aliases. The author repository points to the original library integration. That forward pass forms the rotated detached weight and calls the linear operator with the bias. The later implementation still constructs dense $R$, instead premultiplies input activations by it, applies the base layer, subtracts its bias, scales channels and restores the bias. Both produce the displayed real-arithmetic equation for the specified layer. Casting and quantization can affect numerical agreement. [Author repository](https://github.com/wy1iu/butterfly-oft/tree/5b5a7b02d09f232e078d3cd206797483d6a415e4) · [Original forward](https://github.com/huggingface/peft/blob/811169939ff466199cdd48767a10ca48497e03f7/src/peft/tuners/boft/layer.py#L556-L610) · [Later forward](https://github.com/huggingface/peft/blob/af1ccdf262b9fe1ad8f0861ae10113a851ee5cbd/src/peft/tuners/boft/layer.py#L614-L670)

### 1. Resolve the shapes and construct the block rotations

Inputs are finite real base weights with positive widths, a total stage count and exactly one of a positive block size or block count. Zero denotes an omitted choice. Indices start at zero, and intervals exclude their upper endpoint. All solve and matrix operations below use a declared working precision of at least float32 and propagate a failed result if an input, intermediate or result is nonfinite, a solve fails, or an explicitly checked tolerance fails. Use a dtype-appropriate fixed tolerance for orthogonality. A failed operation returns its stage and tensor name without passing a partial value to its caller.

~~~text
LAYOUT(d, o, b, r, m):
    require positive integer d, o, m and exactly one positive integer among b,r;
        the other must be 0; otherwise return invalid configuration
    derive the missing integer by exact division of d; reject any remainder
    if m > 1 and (b is odd or r is not divisible by 2^(m-1)): return invalid
    for j from 0 to m-1:
        if m == 1: pi[j] = [0,1,...,d-1]; continue
        pi[j] = empty list; h = b/2; window = b * 2^j
        for start in 0,window,...,d-window:
            split [start,...,start+window-1] into contiguous chunks of h indices
            append chunks numbered 0,2,4,... then 1,3,5,... to pi[j]
    return layout(d,o,b,r,m,pi)

INITIAL(layout):
    return raw A=zeros(m,r,b,b), output gain s=ones(o)

ROTATIONS(A, layout, drop_set):
    for each j,k in the m stages and r blocks:
        S = (A[j,k] - transpose(A[j,k])) / 2
        checked = transpose(solve(transpose(I+S), transpose(I-S)))
        require checked finite and max_abs(transpose(checked) @ checked - I) <= orthogonality_tolerance
        C[j,k] = identity(b) if (j,k) in drop_set else checked
    return C   # the linear solve stays on the differentiation graph
~~~

The release constructs $P_j[i,\pi_j[i]]=1$. For $d=8,b=2,m=3$ the last permutation is $(0,2,4,6,1,3,5,7)$, whose inverse differs from itself. In the original coordinate order, that stage couples $(0,4),(1,5),(2,6),(3,7)$. A non-power-of-two input width works too, for example $d=12,b=2,r=6,m=2$. The same shape with $m=3$ fails because four does not divide six. A one-dimensional block has no rotation degrees of freedom. The library defaults to $b=4,m=1$, zero dropout, identity initialization and frozen bias. Its fast block-diagonal extension can be unavailable and both inspected versions then reduce the actual stage count to one. Inspect the loaded shape before attributing results to multi-stage BOFT. The portable construction above can realize the requested legal layout directly. [Original constructor](https://github.com/huggingface/peft/blob/811169939ff466199cdd48767a10ca48497e03f7/src/peft/tuners/boft/layer.py#L226-L320) · [Later configuration](https://github.com/huggingface/peft/blob/af1ccdf262b9fe1ad8f0861ae10113a851ee5cbd/src/peft/tuners/boft/config.py#L72-L136)

The paper's Cayley convention is $(I+Q)(I-Q)^{-1}$; the release solves $C(I+S)=I-S$, so $Q=-S$. For a rotation without eigenvalue $-1$, recover its skew coordinate as $S=(I-C)(I+C)^{-1}$ using a right solve. A finite real skew matrix makes $I+S$ invertible in exact arithmetic. Near a half turn, recovering $S$ is ill-conditioned. Deployment needs the forward solve or the transpose of a known rotation and does not require inverse-Cayley recovery. At $A=0$, $C=I$ and $dC=-(dA-dA^\top)$. Thus the skew part of an active block can learn at the first step; a perturbation of only its symmetric part leaves the rotation unchanged. [Paper §4](https://arxiv.org/pdf/2311.06243v2) · [Release Cayley solve](https://github.com/huggingface/peft/blob/811169939ff466199cdd48767a10ca48497e03f7/src/peft/tuners/boft/layer.py#L402-L422)

### 2. Draw one mask and apply the stages in order

Inputs are a validated layout, one adapter, base weight $W_0$ with shape $o\times d$, row-batched inputs $X$ of width $d$, gain $s$ of length $o$ and broadcast bias $c$ of length $o$ (zero if absent). A mask is a set of valid stage/block pairs. A runtime random generator is explicit and may be staged transactionally. “Dense” forms the reference matrix; “grouped” applies the same rotations using indexed blocks. Any failed operation immediately returns failure. Each layer invocation draws one mask and shares it across all rows; a caller comparing paths supplies the same mask to both.

~~~text
MASK(layout, p, mode, rng):
    require 0 <= p <= 1 and mode in {train,eval}
    if mode == eval or p == 0: return empty set
    j = uniform_integer(rng, 0, m-1)                 # inclusive
    K = uniform_subset_without_replacement(rng, {0,...,r-1}, floor(p*r))
    return {(j,k) for k in K}

ACTION(X, C, layout, path):
    if path == dense:
        R = I_d
        for j from 0 to m-1:
            P = zero(d,d); set P[i,pi[j][i]]=1 for each i
            F = P @ block_diagonal(C[j,0],...,C[j,r-1]) @ transpose(P)
            R = F @ R
        return X @ R
    require path == grouped
    V = X
    for j from m-1 down to 0:
        U[:,pi[j][i]] = V[:,i] for every i, into a new array U
        for k from 0 to r-1:
            cols = k*b through (k+1)*b-1
            T[:,cols] = U[:,cols] @ C[j,k], into a new array T
        V = T[:,pi[j]]
    return V

FORWARD(X, adapter, W0, c, layout, mask, path):
    C = ROTATIONS(adapter.A,layout,mask)
    V = ACTION(X,C,layout,path)
    return ((V @ transpose(W0)) * adapter.s[None,:]) + c[None,:]
~~~

For a direction test use $d=4,b=2,m=2$. Set only the first block in each stage to the quarter-turn $C=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$, obtained with $S_{01}=1$. Stage 0 acts on coordinates $(0,1)$ and stage 1 on $(0,2)$. A row $e_0^\top$ becomes $-e_2^\top$ under $F_1 F_0$; reversing those factors gives $-e_1^\top$. This catches an order or transpose error that identity initialization and orthogonality checks both miss. Section 4 describes selecting fractions of stages and then of blocks. The release selects **one** uniform stage and replaces exactly $\lfloor pr\rfloor$ blocks there by identity. With $m=3,r=4,p=0.5$, two blocks in one stage disappear for the whole row batch. With $r=8,p=0.1$ none disappear. Both pinned implementations solve every block before blending in identities. The reconstruction checks each solve before applying its mask. Finite float32 raw entries at opposite maximum magnitudes can overflow in the subtraction forming $S$; dropping their block cannot rescue the invocation. The reconstruction returns a failure where the library may raise or propagate a nonfinite value. Each valid masked product remains orthogonal; multiplying survivors by the usual inverted-dropout scale would destroy this property. [Paper §4 and Appendix A.5](https://arxiv.org/pdf/2311.06243v2) · [Released dropout](https://github.com/huggingface/peft/blob/811169939ff466199cdd48767a10ca48497e03f7/src/peft/tuners/boft/layer.py#L120-L155)

### 3. Train the adapter, save it and resume it

Inputs are an immutable base model, explicit module names and roles, legal layouts, one of the two forward paths, an ordered stream of nonempty labeled batches, a total step horizon and a task loss. This portable example uses AdamW on a declared list of trainable tensors, positive epsilon, $0\le\beta_1,\beta_2<1$, a declared learning-rate schedule and nonnegative group-specific weight decay. Use exact optimizer group membership, including the chosen bias, gain and head policy, on resume. A checkpoint manifest identifies the base by hash, the target names/layouts, storage orientation, gain and bias treatment, precision, objective, paths, mask rule, optimizer, scheduler and input stream. The model caller executes the original network, replacing each selected linear operation by FORWARD using a separate invocation mask. All routines propagate errors before consuming their outputs.

~~~text
TRAIN(base, spec, stream, horizon, optional_checkpoint):
    require nonnegative integer horizon, valid controls, matched target names/shapes,
        and a loss and stream compatible with the task
    build each target with LAYOUT; reject missing, duplicate or unsupported targets
    freeze base weights; initialize each adapter with INITIAL
    initialize declared new head/controller and any trainable bias from its declared source
    set optimizer moments to zero, committed step t=0, initial buffers, stream cursor and RNGs
    if resuming:
        require unmerged checkpoint, identical manifest, all required tensors/states present,
            correct shapes, finite weights/buffers/moments, second moments nonnegative,
            consistent step/schedule/cursor/RNG and 0 <= saved step <= horizon
        restore adapters, trainable extras, buffers, moments, t, schedule, cursor and RNGs
    before declaring the starting state ready, for both fresh and restored runs:
        verify base identity; require all expected slots indexed once by canonical name/group,
            correct shapes/dtypes, finite weights, extras, real-valued buffers and moments,
            legal nonnumeric buffers, consistent scheduler state, nonnegative second moments,
            consistent step/cursor/RNG and 0 <= t <= horizon
        validate all finite optimizer hyperparameters and their declared ranges
        at t == horizon accept a valid terminal scheduler/cursor without reading eta(t)
        on failure return invalid initialization or invalid checkpoint, with no success state
    while t < horizon:
        read rate = eta(t) for this scheduled update, requiring a finite nonnegative value;
            on failure return failed(schedule,last committed checkpoint)
        stage copies of mutable state, including cursors, module buffers and RNGs
        draw next configured batch; on end return incomplete(last committed checkpoint)
        in training model forward, call MASK(layout,p,train,staged_rng) at each
            adapted invocation and FORWARD with that mask; execute the rest of the network
        on invalid batch/failed operation/nonfinite predictions or scalar mean loss:
            return failed(stage, last committed checkpoint)
        differentiate loss for trainables only, through the frozen weight and active factors
        for each trainable tensor theta:
            use a shaped zero gradient for coordinates deliberately replaced by identity;
                require g.shape == theta.shape exactly, including genuine all-zero tensors
                fail on any unexplained missing gradient, shape mismatch or nonfinite gradient
            u_new = beta1*u + (1-beta1)*g
            v_new = beta2*v + (1-beta2)*g*g
            uhat = u_new/(1-beta1^(t+1)); vhat = v_new/(1-beta2^(t+1))
            theta_new = (1-rate*decay)*theta - rate*uhat/(sqrt(vhat)+epsilon)
        require all staged parameters, moments, intermediates and mutable buffers valid;
            on failure discard whole proposal and return failed(stage,last committed checkpoint)
        atomically commit proposal, buffers, RNGs, cursor, scheduler and t=t+1
    return success(unmerged checkpoint with manifest, all mutable state and step t)
~~~

At initialization the wrapped linear layer agrees with the base for every input, even with dropout. A randomly initialized classification head still changes a *system* with a new output space. A dropped block contributes zero data gradient in this invocation. Prior Adam momentum or decoupled decay can still move its parameters. A frozen base weight participates in backpropagation to the input and adapter without receiving an optimizer update. Fixed permutations and indices receive no gradient. A fresh run with horizon zero returns the validated initial checkpoint without requesting a learning rate. Resuming at the exact completed horizon likewise accepts a terminal scheduler whose finite list of update rates has been exhausted. A new head containing a nonfinite bias fails initialization even at that horizon. A checkpoint that stores only an adapter can serve inference when combined with the exact base and extras. It cannot reproduce a partially completed stochastic training trajectory without optimizer state, data position, scheduler, mutable buffers and random generators. A failed or incomplete TRAIN result is an explicit training outcome; only a successful checkpoint proceeds to final comparison or export. [Original model wrapper](https://github.com/huggingface/peft/blob/811169939ff466199cdd48767a10ca48497e03f7/src/peft/tuners/boft/model.py) · [Control caller, optimizer and loss](https://github.com/huggingface/peft/blob/811169939ff466199cdd48767a10ca48497e03f7/examples/boft_controlnet/train_controlnet.py#L437-L477)

### 4. Export, reverse or remove factors

Inputs are a successful unmerged checkpoint with a matching immutable base and a nonempty deterministic evaluation fixture. Each export uses one adapter per target and rejects conflicting aliases. “Close” requires identical shapes, finite predictions and a declared absolute plus relative tolerance, element by element. Evaluation disables layer and model dropout and fixes all stochastic inference inputs. Keep an immutable backup of the original stored weight, original bias and other original model state if exact base restoration is required. All operations below reject nonfinite inputs and intermediate/results, failed solves, alias conflicts, and mismatched metadata before publishing an artifact.

~~~text
EXPORT(checkpoint, base, fixture, output_dtype):
    validate manifest, state and source as an unmerged model; reject duplicate merge
    model = separate copy of base with every trained extra, bias and buffer restored
    for each adapted target:
        C = ROTATIONS(A,layout,empty set)
        Wstar = transpose(ACTION(identity(d),C,layout,grouped) @ transpose(W0))
        replace target in the copy by ordinary linear(cast(s[:,None]*Wstar),cast(c))
            using output_dtype and retaining the original no-bias flag if absent
    evaluate fixture on unmerged evaluation model and adapter-free copy in deployment layout
    if either fails or predictions are not close: return failed without publishing
    return standalone inference model, base/checkpoint identities and one-time merge metadata

RESTORE(merged, mode, matching immutable backup or frozen adapter state, optional_original):
    if mode == original_base:
        require matching complete base backup; return an exact copy of that backup
    require mode == recover_weight and recorded single merge, matching adapter hash/layout
    for each target:
        require all abs(s) > declared positive minimum and finite
        C = ROTATIONS(A,layout,empty set)
        Wrec = ACTION(merged.W / s[:,None],C,layout,grouped)
        recompute the merged weight from Wrec using the recorded gain/rotation and deployed cast
        require Wrec and remerged weight finite; store the max absolute remerge residual
        require remerged weight close to merged.W
        base_match = unverified
        if an original weight is supplied:
            validate its identity, shape and finiteness against the source manifest
            record maximum absolute difference(Wrec, original) and base_match=close(Wrec,original)
        store Wrec as a candidate inverse of the deployed weight, residuals and base_match
    return all target records; trained extras and bias remain separate

REMOVE_SEQUENCE(checkpoint, ordered_stages, fixture):
    require a successful checkpoint, fixed eval inputs and an ordered list of distinct
        existing stage indices; apply each named stage to all specified compatible targets
    removed = empty set
    for cut from 0 to length(ordered_stages):
        if cut > 0: add ordered_stages[cut-1] to removed
        evaluate unmerged model with every block in every removed stage forced to identity,
            all other masks empty, same gains, biases, extras and evaluation randomness
        on failure return failed(cut); otherwise store predictions with their removed-stage set
    return all recorded cases; checkpoint was read-only
~~~

In a two-output layer $s=(1,0)$ makes export possible but erases one original row. Copy restoration still works. Algebraic reversal cannot identify that row; even a very small nonzero gain can amplify rounding error. PEFT's merge uses the rotation and gain with no dropout, optionally checks the merged weights for finiteness, and unmerges a stack in reverse order using transposed rotations and reciprocal gains. Modifying an adapter while its merged weight is in place invalidates that recovery. Applying an active adapter a second time to the standalone weight also changes predictions. Resume optimization from the unmerged checkpoint. Bitwise return to the full pretrained model needs the original bias, extra modules and weights as applicable. A lossy scalar example makes the limits of reversal concrete. Take $R=W_0=1$, $s=10^{-8}$, an inverse threshold of $10^{-10}$ and a float16 weight export that rounds $10^{-8}$ to zero. A zero-input fixture can pass. Recovering from that deployed zero gives zero and a zero remerge residual, even though the original weight was one. Only direct comparison with the matching original warrants a base-agreement claim. The exhibited export check establishes agreement on its fixture; equivalence for every input in exact arithmetic follows separately from the displayed linear identity. [Original merge/unmerge](https://github.com/huggingface/peft/blob/811169939ff466199cdd48767a10ca48497e03f7/src/peft/tuners/boft/layer.py#L457-L554) · [Later merge/unmerge](https://github.com/huggingface/peft/blob/af1ccdf262b9fe1ad8f0861ae10113a851ee5cbd/src/peft/tuners/boft/layer.py#L492-L559)

Figure 10 removes factors starting at the left of the written product, equivalent to decreasing stage index here. Its two fixed-prompt rows show progressively weaker landmark control on selected outputs without retraining. The authors specify $m=5,r=16$ yet call the full case six matrices and label the columns from six to zero. Their training tables and the library use $m$ for the total stage count. Reproducing this figure requires the actual saved factor dimension and removal order. The rightmost image retains the learned control head. This discrete ablation supplies neither a unique continuous interpolation nor a monotonicity guarantee for the model or its loss. [Figure 10 and caption](https://arxiv.org/pdf/2311.06243v2#page=10)

## What the task results support

| Task and comparison | Reported outcome | Engineering interpretation |
| --- | --- | --- |
| DeBERTaV3-base on eight General Language Understanding Evaluation tasks, Table 1 | Average development score 89.89 for BOFT $(m,b)=(2,8)$ at 0.75M, 89.77 for OFT $b=16$ at 0.79M, and 88.50 for rank-8 LoRA at 1.33M. OFT leads BOFT on CoLA, 73.91 against 72.95. | Task-specific learning rates, dropout and stopping schedules matter. Separate the aggregate from any one task. |
| Llama-2-7B, Tables 2–3 | After Alpaca training, average 5-shot/zero-shot MMLU accuracy is 47.9/46.7 for BOFT compared with 47.5/46.2 for OFT. After MetaMathQA-40K, GSM8K/MATH accuracy is 50.6/8.6 for BOFT, 50.1/8.4 for OFT and 50.2/7.8 for rank-32 LoRA. Reported trainable percentages are 0.12%, 0.13% and 0.25%. | Appendix A.3 uses batch 64, two epochs, AdamW, cosine schedule and 100 warmup steps. The two tasks use rates $10^{-4}$ and $8\times10^{-4}$ and dropout 0.1 and 0.05, respectively. These small margins depend on the evaluation protocol. |
| DINOv2-large, 19 Visual Task Adaptation Benchmark tasks, Table 4 | Mean accuracy is 77.9 for BOFT $(2,8)$ at 1.99M, 77.4 for $(4,4)$ at 1.77M, 77.3 for OFT $b=16$ at 2.10M and 76.6 for rank-4 LoRA at 1.77M. The classifier is excluded from trainable counts. | The paragraph names $(4,4)$ as best, while the printed table gives $(2,8)$ the higher average. The BOFT and OFT adapters target the attention and feedforward linear layers; the reported best final test accuracy was taken over a learning-rate search. Appendix Table 8 omits the winning $(2,8)$ row, so its 19 selected rates cannot be recovered there. A new comparison needs validation-only selection. |
| Segment Anything Model, high-quality mask decoder, Table 5 | Across four datasets, BOFT $(4,4)$ at 0.04M gives 89.5 mean intersection over union and 81.6 boundary intersection over union. HQ-SAM at 1.33M gives 89.1/81.8. BOFT $(2,8)$ at 0.06M gives 89.5/82.2. | Only decoder linear layers receive BOFT. The model was trained for ten epochs with AdamW, rate $5\times10^{-4}$, cosine decay, weight decay 0.01 and multiplicative dropout 0.005. Accuracy depends on the chosen metric. |
| Stable Diffusion 2.1, Tables 6 and 9 | Landmark error falls to 8.070 at 2.66M for $(m,r)=(2,32)$ versus 8.876 at 2.71M for OFT and 8.878 at 2.52M for LoRA. At roughly 21M, BOFT gives 5.667 versus OFT 6.407. For segmentation conditioning, mean intersection over union favors OFT 29.44 over BOFT 28.83, while pixel accuracy favors BOFT 67.74 over OFT 67.53. | Different controls can favor different capacities. The image controller is jointly trained. Table 9 labels LoRA as 2.52M, but its landmark error 8.038 corresponds to the 20.17M LoRA row in Table 6. These two labels cannot establish one matched budget. |

Section 6 describes five-seed averages and reports significance tests at $p<0.05$. The displayed task tables provide no seed-level differences or individual confidence intervals, so the uncertainty of a particular small margin cannot be recovered from them. Appendix A.2 specifies batch 64, 30 epochs, AdamW, cosine scheduling with 10% warmup, 0.02 weight decay and 0.1 dropout for the BOFT/OFT vision adapters. A.5 describes a lightweight eight-convolution image controller and query/key/value adapters in the denoiser, trained for 20 epochs at batch 16 and constant rate $10^{-5}$ with adapted-layer biases. The control example actually optimizes the controller plus trainable denoiser parameters and can optionally adapt the text encoder. For subject-driven generation the paper describes cross-attention query/key/value adaptation, 2,000 steps at batch four, rate $3\times10^{-5}$, 200 class images and prior loss weight one. The published example also lists output and added key/value projections, with an optional text-encoder path. A replay should record which named modules actually matched its backbone. Figures 7, 9 and the appendix show selected generated outputs. Figure 8 changes stage count in a landmark training curve; adding stages also changes parameter count. These figures cannot isolate favorable generalization from capacity, target placement, optimizer behavior or selection. [Tables 1–9 and Appendix A](https://arxiv.org/pdf/2311.06243v2) · [Control training example](https://github.com/huggingface/peft/blob/811169939ff466199cdd48767a10ca48497e03f7/examples/boft_controlnet/train_controlnet.py) · [Subject training example](https://github.com/huggingface/peft/blob/811169939ff466199cdd48767a10ca48497e03f7/examples/boft_dreambooth/train_dreambooth.py)

## Adaptation and a testable implementation improvement

For a new task first verify that the frozen representation and output head serve the intended labels. Compare a head-only reference, LoRA, one-stage OFT and multi-stage BOFT on the same checkpoint, splits, target modules, training examples, precision, optimizer budget and head. Match stored trainable scalars or report both actual storage and free block coordinates when an exact match is infeasible. Give each arm the same validation search budget, select once, and report held-out task scores by seed together with memory and step time. A gain-only control and a run fixing $s=1$ separate a change in output magnitude from intergroup mixing. A permutation control using repeated identical grouping at the same $b,m$ separates added coordinates from new connectivity. The head-only or OFT arm can win if the task needs little feature change. A task requiring major changes in relative feature angles may favor an additive update or full finetuning. [Original ablations and limitations](https://arxiv.org/pdf/2311.06243v2)

The grouped ACTION is a candidate exact implementation improvement. For $N$ input rows it requires $O(mNdb)$ arithmetic for the applications, plus $O(mrb^3)$ for block solves, and permutation indices of size $O(md)$. Both comparison paths solve every block, including the ones subsequently masked. The dense reference uses explicit permutation matrices and serves to check the identity, so a benchmark of these two paths measures the two implementations tested. It does not time PEFT or its custom kernel. The grouped path avoids storing a dense $d\times d$ stage on this path. Training still retains differentiable activations and block factors, and gathers, copies and many small matrix products may be slower on a given device. The later OFTv2 paper studies activation-side multiplication and a *truncated* Cayley–Neumann parameterization, including quantized base models. That supplies precedent for moving computation, but its speed measurements do not predict this exact multi-stage implementation. [Later OFTv2 study](https://aclanthology.org/2025.emnlp-main.1627/) · [Maintained BOFT forward](https://github.com/huggingface/peft/blob/af1ccdf262b9fe1ad8f0861ae10113a851ee5cbd/src/peft/tuners/boft/layer.py#L614-L670)

Inputs to the trial are identical validated weights/adapters, at least one nonidentity noncommuting fixture, a nonempty list of finite inputs and masks, and a finite output-shaped upstream cotangent per fixture. A cotangent weights output entries in the scalar loss whose derivatives are checked. The two required sentinel cases below use exact integer or half-integer expectations; use absolute tolerance at most 0.01 and zero relative tolerance for those sentinels. Test also a non-self-inverse permutation, a trainable bias if present and a fixed mask dropping an entire stage. Use the same working dtype, finite tolerances, device, synchronization, warmup and measurement workload in both paths. Set the baseline path and minimum speed or memory improvement with allowed regression in the other metric before running the trial. Positive timings and sufficient device memory are runtime observations.

~~~text
CHECK_GROUPED(fixtures, benchmark):
    make two mandatory fixtures with d=o=4, b=2, m=2, W0=I, s=ones(4),
        trainable c=zeros(4), X=[1,0,0,0] and cotangent [1,2,3,4]
    set A=0, then in block 0 of each stage set A[0,1]=1, A[1,0]=-1
    first mask is empty; second mask drops exactly (stage 1, block 0)
    append both fixtures to the supplied inputs
    for each fixture:
        for path in [dense,grouped]:
            start with independent identical differentiable X,A,s and trainable c if present
            Y = FORWARD(X,adapter,W0,c,layout,fixture.mask,path)
            differentiate sum(Y * fixture.cotangent) for X,A,s and trainable c if present
            represent deliberately masked disconnected coordinates by structural zeros
            reject missing other derivatives, failed operations, or any nonfinite value
            require Y of shape (N,o) and each gradient shaped exactly like its named input
            for the unmasked sentinel require closeness to all independent expectations:
                Y=[0,0,-1,0], dX=[-3,1,-2,4], ds=[0,0,-3,0], dc=[1,2,3,4]
                dA[stage 1,block 0,0,1]=1; dA[stage 0,block 1,0,1]=4
                the corresponding transposed entries are -1 and -4; other dA entries zero
            for the masked sentinel require Y=[0,-1,0,0], all dA[1,0] zero,
                dA[0,0,0,1]=-0.5 and dA[0,0,1,0]=0.5
            reject failed sentinel expectations, then store Y and all named gradients
        if any corresponding entry violates declared absolute + relative tolerance: reject
    for each path, run the same full forward/backward workload after common warmup:
        synchronize device, reset peak memory counters, time synchronized repeats
        reject failed workload, nonfinite outputs/gradients or invalid timing/memory
    return measured records and adopt grouped only if the declared resource rule passes
~~~

For the sentinel, writing $a=(A_{01}-A_{10})/2$ gives the diagonal of a two-coordinate rotation as $(1-a^2)/(1+a^2)$ and its upper-right entry as $-2a/(1+a^2)$. Differentiating these scalars independently gives the signed expectations. A zero cotangent or detached graph cannot pass the mandatory cases. This trial changes the contraction, leaving the target model family and exact solves fixed. A real training comparison should also report losses and held-out results with matched random streams if rounding, precision or the optimizer changes. The published checkpoints for the quoted experiments, their exact masks, the Figure 10 factor count and the complete per-run selection history were not recovered here. The reported numbers come from the paper. No reproduction timing or new task accuracy is claimed.

Source and visual inspection notes
