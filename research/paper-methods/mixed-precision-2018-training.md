# Mixed Precision Training

## Conclusion and scope

A network can store most of the values needed for forward and backward propagation in 16 bits while retaining small weight updates over many steps. Micikevicius, Narang and colleagues use a 32-bit copy of each trainable weight for the optimizer, accumulate products and long sums in 32 bits, and scale the loss when small backward signals would disappear. These choices protect information at **three different places**. A precise optimizer cannot recover a derivative already rounded to zero in a hidden layer.

The paper reports comparable task results across several convolutional and recurrent networks, often with the original training settings. Some models needed no scaling, the SSD detector needed a factor of 8 in the reported comparison, and a large language model used 128. The authors measured 2–6 times higher speed on selected operations on Volta hardware. They did not report that gain for complete training jobs. This study follows the supplied third arXiv version, dated February 15, 2018, published at the International Conference on Learning Representations. [Paper, §§3–5](https://arxiv.org/pdf/1710.03740v3) · [Conference record](https://openreview.net/forum?id=r1gs9JgRZ)

## Method coverage

| Where information can be lost | Operation to change |
| --- | --- |
| A small but representable update disappears when added to a much larger weight | Keep an authoritative single-precision weight. Apply the optimizer there, then round a working copy for the network. |
| Small activation or weight gradients round away during backpropagation | Multiply the scalar loss by a positive scale before differentiating. Widen the final parameter gradients, divide once, then apply the original clipping and update. |
| Many rounded partial sums erase contributions or overflow | Feed half-precision operands to contractions, accumulate products in single precision, and round at the storage boundary. Compute large normalization and softmax reductions in single precision. |
| A scaled gradient overflows | Detect invalid gradients before any optimizer update. The paper describes skipping an update and proposes automating scale selection. Later software specifies when to shrink or grow the scale. |

The architecture, labels, loss definition and optimizer remain the host model's choices. The arithmetic policy changes the gradients that actually reach that optimizer through finite-precision rounding. The same model may therefore follow a different trajectory from a full-precision run.

## Construction and development

Half precision (FP16) here means IEEE binary16, with 5 exponent bits and 10 stored fraction bits. Single precision (FP32) means binary32. FP16's largest finite magnitude is 65,504, its smallest positive normal is $2^{-14}$ and its smallest positive subnormal is $2^{-24}$. With round-to-nearest, ties-to-even and gradual underflow, a positive number just below $2^{-24}$ can round **up** to that smallest subnormal. The tie at $2^{-25}$ rounds to zero. Hardware settings that flush subnormals to zero have a different effective boundary. Near a normal weight of one the next larger FP16 value is $1+2^{-10}$. An update can be representable on its own and still disappear when added. [Paper, §§3.1–3.3](https://arxiv.org/pdf/1710.03740v3) · [NVIDIA floating-point formats](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html)

Gupta and colleagues had already trained networks using 16-bit fixed-point arithmetic. Their stochastic rounding chooses between adjacent representable values with probabilities determined by the distance to each. It can preserve a small update in expectation across draws. The 2018 paper uses floating-point exponents, protects repeated updates with an FP32 accumulator and moves gradients into range with a loss multiplier. It tests larger recurrent and convolutional workloads without widening the architecture. These methods share the aim of retaining small contributions, but demand different number formats, hardware and optimizer state. [Gupta et al., §§2–4](https://proceedings.mlr.press/v37/gupta15.pdf) · [Paper, §§2–3](https://arxiv.org/pdf/1710.03740v3)

## What the diagrams establish

Figure 1 starts with one FP32 master weight. The rounded weight feeds both the forward layer and the backward calculation of activation gradients. The backward calculation of weight gradients uses the saved activations and incoming activation gradients. Its output enters the weight update with the **original FP32 master**. The outgoing FP32 arrow is the starting point of the next iteration. FP16 labels on memory transfers do not prescribe the precision of a partial sum inside a kernel.

Figure 2a plots training and development cost over 20 epochs on approximately 800 hours of Mandarin speech. The pseudo-FP16 curves with a master copy track FP32 more closely than those updating FP16 weights. Figure 2b samples weight-gradient exponents across layers every 4,000 iterations. Figure 3 instead measures **activation** gradients for SSD. Its horizontal bins have unequal widths, the vertical axis shows percentages on a logarithmic scale, and exact zeros have their own bin (67%). Recovering accuracy by scaling does not identify the causal importance of each individual bin.

Figure 4 zooms in on the end of English-to-French training. Three FP32 reference curves differ in training perplexity, which makes a single small gap hard to attribute to precision. Figure 5 follows the language model much longer. The unscaled curve turns upward after roughly 300,000 iterations while scale 128 follows FP32. Figure 6 juxtaposes two uncurated face-image grids from adversarial training. That visual comparison provides neither a distributional score nor a measure of sample diversity. [Paper, Figures 1–6](https://arxiv.org/pdf/1710.03740v3)

## Evidence and possible causes

| Task and comparison | What the authors measured |
| --- | --- |
| Six ImageNet classifiers with the same hyperparameters | Single-crop top-1 validation accuracy was 75.92% for FP32 and 76.04% for mixed precision on preactivation ResNet-50. All six models used FP32 updates without loss scaling. Augmentation differed between the Caffe models and the PyTorch ResNet. |
| Pascal VOC detection with a VGG-16 backbone | Faster R-CNN reached 69.1%, 68.6% and 69.7% test mean average precision in FP32, unscaled mixed precision and scaled mixed precision. SSD diverged unscaled and reached 77.1% with scale 8 versus 76.9% in FP32. The detectors used different training sets, so compare precision **within** each detector. |
| English and Mandarin speech | In 20-epoch runs with Nesterov stochastic gradient descent, the listed character error rates changed from 2.20 to 1.99 and from 15.82 to 15.01. These used FP16 storage and emulated the arithmetic on Maxwell hardware. Table 3 used 6,000 and 2,600 training hours respectively, distinct from the 800-hour master-weight experiment. |
| Translation, language modeling and image generation | Three- and five-layer translation models fit comparably with scaling. The two-layer language model used 8,192 cells per layer, a sampled softmax and Adagrad. Its divergence was visible on training perplexity. The face generator ran for 100,000 Adam iterations without scaling. |

These results justify trying the **existing** recipe first. The speech authors suggest rounding might act as a regularizer, but these comparisons do not separate it from run-to-run variation. The different GPU generations used for the main baselines and mixed runs also complicate timing comparisons. To decide on deployment, pair data order and initialization across multiple seeds, hold the effective batch size and update budget fixed, and measure full-step time, peak memory and the task metric separately. Enlarging the batch to spend the freed memory changes the optimization comparison. [Paper, §4 and Tables 1–3](https://arxiv.org/pdf/1710.03740v3)

## Implement the method

### Place casts around a contraction

Inputs are a $B\times d$ matrix of example features $X$ and $d\times C$ weights for $C$ classes. This small supervised caller has a single dense layer and no bias, normalization, mutable forward buffers or stochastic layers. Labels are integers in $[0,C)$. The baseline uses the same average cross-entropy and class order. `half` rounds to FP16, `single` to FP32. A fused multiply-add (FMA) receives FP16 values promoted exactly to FP32, multiplies and adds into an FP32 accumulator with a single rounding. Tensor kernels may use a different legal reduction order. A nonfinite value is an infinity or a NaN.

~~~
contract(A16,B16):                           # [r,k] times [k,c]
    require A16.columns == B16.rows
    for i in 0..r-1, j in 0..c-1:
        t = single(0)
        for h in 0..k-1: t = fma32(single(A16[i,h]),single(B16[h,j]),t)
        out[i,j] = half(t)
    return out

forward(X,W16):                              # also used by inference
    X16 = half(X)
    Z16 = contract(X16,W16)
    if any_nonfinite(X16,Z16): return "invalid forward", empty
    for each row i:
        z = single(Z16[i,:]); h = z-max(z)
        e = exp32(h); logden = log32(sum32(e))
        logp[i,:] = h-logden
        p[i,:] = e/sum32(e)
    return "ok",(X16,Z16,p,logp)

scaled_grad(X,y,W16,S,total_rows):
    status,cache = forward(X,W16)
    if status!="ok": return status,empty
    X16,Z16,p,logp = cache
    loss_sum = -sum32(logp[i,y[i]] for all rows i)
    if any_nonfinite(loss_sum,p): return "invalid forward",empty
    # Differentiate S times this shard's loss_sum/total_rows before storing its derivative.
    D16 = half((p-one_hot(y,C))*(single(S)/total_rows))
    G16 = contract(transpose(X16),D16)
    if any_nonfinite(D16,G16): return "invalid gradient",empty
    return "ok",(loss_sum,single(G16))
~~~

For $A=(1,2^{-12},2^{-12},2^{-12},2^{-12})$ and an all-ones column, serial FP16 additions to one can drop every small term. The FP32 sum is $1+2^{-10}$, representable when stored back to FP16. Likewise a large softmax reduction should widen the terms before summing. Subtracting the maximum logit avoids overflow in the exponential. In a multilayer network, a dense layer's input derivative is the incoming scaled derivative times the transposed rounded weight, using the same contraction policy. Each activation derivative passed to the previous layer is still scaled. The ordered casts are part of this reconstruction. A host may keep the output logits or the entire loss in FP32 when the cast itself would overflow. [Paper, Figure 1 and §3.3](https://arxiv.org/pdf/1710.03740v3)

### Apply one update, or skip it as a unit

Inputs are nonempty shards of one effective minibatch, each containing aligned features and labels. The global objective is the **mean over all rows**, including unequal shards. One shard recovers the paper-style single-batch caller. All shards use the same FP32 master matrix $W$, working copy $W_h$, and loss scale $S>0$ for the entire attempted update. The example optimizer uses FP32 momentum $V$, coefficient $0\le\mu<1$, a successful-update learning-rate schedule $\eta(t)>0$, and optional coupled weight decay $\lambda\ge0$ added after clipping the data gradient. Global norm clipping uses threshold $T>0$, or infinity to disable it. The counter $t$ counts committed optimizer updates. Dynamic mode also tracks consecutive successful updates $k$, growth interval $J\ge1$, and finite positive scale bounds $S_{\min}\le S\le S_{\max}$; choose powers of two within FP32 range. Static mode holds $S$ fixed. The two branches implement separate, explicitly chosen policies.

~~~
attempt(state,shards):
    W,Wh,V,t,S,k = state
    n = sum(number_of_rows(shard) for shard in shards); require n>0
    G = zeros_like(W,FP32); L = single(0); failed = false
    for X,y in shards with at least one row:
        status,result = scaled_grad(X,y,Wh,S,n)
        if status=="invalid forward": return "repair forward",state,empty
        if status=="invalid gradient": failed = true
        else:
            shard_loss,g = result
            G += g                           # sum in FP32; the denominator is already global
            L += shard_loss
    if not finite(L): return "repair forward",state,empty
    if failed or any_nonfinite(G):
        if mode=="dynamic":
            if S==S_min: return "inspect backward at minimum scale",state,empty
            return "skipped",(W,Wh,V,t,max(S_min,S/2),0),empty
        return "skipped at fixed scale",state,empty
    G = G / S                                # FP32, exactly once
    if any_nonfinite(G): return "inspect unscaled gradient",state,empty
    m = max(abs(G))
    if m>0 and T<infinity:
        r = sqrt(sum32((G/m)^2))              # sum over every parameter
        G *= min(1,(T/m)/r)
    Vnext = mu*V + G + lambda*W
    Wnext = W - eta(t)*Vnext
    Whnext = half(Wnext)
    if any_nonfinite(Vnext,Wnext,Whnext): return "repair optimizer or weight cast",state,empty
    knext,Snext = k,S
    if mode=="dynamic":
        knext = k+1
        if knext==J: Snext,knext = min(2*S,S_max),0
    return "updated",(Wnext,Whnext,Vnext,t+1,Snext,knext),L/n

fit(W0,batch_stream):
    W = single(W0); Wh = half(W)
    require finite(W) and finite(Wh)
    state = (W,Wh,zeros_like(W,FP32),0,S_initial,0)
    for shards in batch_stream:
        status,state,mean_loss = attempt(state,shards)
        if status=="updated": record mean_loss
        else if status starts with "skipped": record skipped batch and continue
        else: return status,state
    return "finished",state

predict(X,state):
    status,cache = forward(X,state.Wh)
    if status!="ok": return status,empty
    return "ok",argmax(cache.p,axis=classes,first_index_on_ties=true)
~~~

Take a true small derivative of $2^{-27}$ that first reaches FP16 storage in the backward pass. It rounds to zero directly. With $S=8$ it reaches that boundary at $2^{-24}$, then survives division in FP32. This assumes subnormal support and scaling **before** that storage. For a true gradient of 2, $S=8$ and $T=1$, the code receives 16, recovers 2, clips to 1 and applies the original learning rate. Clipping the scaled 16 to 1 first would give an update eight times too small. For a master of one and repeated increments of $2^{-12}$, three FP32 updates yield $1+3\cdot2^{-12}$; its working copy rounds to $1+2^{-10}$. Updating only the FP16 working copy would keep it at one on all three steps.

If one of two shards returns infinity, neither shard updates a weight or a momentum entry. With $S=16$, $S_{\min}=1$ and dynamic mode, the next minibatch begins with $S=8$, $k=0$ and the same successful-step count. A minimum-scale failure asks for diagnosis. With fixed scale the pseudocode logs the skip and keeps that scale for the next batch. A persistent stream of skips calls for a new scale or a different precision. A forward overflow at an FP16 output or an overflowing working weight cannot be remedied by shrinking the backward seed. The candidate-state checks and success-indexed schedule are engineering choices. Training consumes failed batches. An exact resume at an attempt boundary therefore saves the input cursor separately from $t$, as well as $W,V,t,S,k$, scale policy, schedule, and host random and normalization state if present. Rebuild $W_h$ from $W$ on load. An optimizer skip does not roll back dropout draws or running batch-normalization statistics already changed by a stateful host forward. [Paper, §§3.1–3.3 and 5](https://arxiv.org/pdf/1710.03740v3) · [NVIDIA dynamic scaling procedure](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html) · [PyTorch 2.9 accumulation and clipping examples](https://docs.pytorch.org/docs/2.9/notes/amp_examples.html)

## Use and adapt the method

**Convert an existing FP32 training job.** Keep the trained FP32 weights, parameter groups, tied-weight identities, optimizer moments and step counters. Build each working copy from its original FP32 weight. Widening an already rounded FP16 checkpoint cannot recover its lost low bits. A fresh run should initialize the FP32 master from the host initializer first. The conversion adds no learned branch or symmetry to break. Each trainable parameter with a gradient contributes to its original optimizer group on the first successful step. Frozen parameters stay outside those updates. Use a single shared master for a tied embedding and readout and sum both gradient contributions before unscaling and clipping. Check initial predictions against the original checkpoint, then compare loss and validation quality at unchanged peak rate, warmup, duration, decay, and effective batch size. Small rounding changes can alter predictions at score ties.

**Choose a scale from the vulnerable tensors.** Inspect activation gradients as well as parameter gradients on representative FP32 minibatches. If a relevant magnitude $g_{\min}>0$ should reach at least one FP16 subnormal and the observed largest magnitude is $g_{\max}$, a conservative interval is $2^{-24}/g_{\min}\le S<65504/g_{\max}$. These sample bounds do not cover unseen batches, intermediate sums or devices that flush subnormals. Start with a power of two inside the interval and monitor overflow, gradient zeros and held-out quality. The paper reports fixed scales from 8 to 32,768 among models that needed scaling. Dynamic control addresses drift: a later NVIDIA guide describes doubling after 2,000 successful iterations and halving on overflow. These values are choices to verify for a workload. The pinned Apex implementation's dynamic scaler has that same growth interval. Treat a change in skip rate as a change in the number of optimizer updates when comparing learning-rate schedules. [Paper, §§3.2, 4–5](https://arxiv.org/pdf/1710.03740v3) · [Apex scaler implementation](https://github.com/NVIDIA/apex/blob/9263bc8c6c16555bd55dd759f1a1b8c0cd187d10/apex/amp/scaler.py)

**Accumulate or distribute gradients.** The sample-weighted shard caller scales every contribution against the total row count and changes the scale only after the entire effective batch. In distributed execution the workers must agree on that count and scale, sum FP32 contributions across workers, and agree on a failure flag before any worker commits its step. A backend that averages across workers needs a compensating factor or equivalent per-rank weighting. This reproduces the sample mean for a separable loss with fixed weights, up to rounding. Training-mode batch normalization uses different statistics on split shards, so even perfectly weighted gradients can differ from a single full-batch forward. If a padded sequence objective averages over valid tokens, use the total valid-token count in both the derivative and reported loss, and omit empty shards. Skip the update if the global count is zero. Preserve the host's intended normalization.

## Specific limits and candidate improvements

A single global scale cannot protect a very small gradient and a very large one when their required scale intervals do not overlap. Locate the first failing tensor by comparing finite values and zero fractions at matched points in an FP32 run and a mixed run on the same batch. If a loss or normalization reduction overflows, compute that reduction in FP32 and keep its output wide until the next safe cast. If an activation gradient disappears at a layer boundary, widen **that stored derivative and the consumer that reads it**. The following narrow change shows the required data path for a dense layer; keeping only the accumulator wide would still round the final derivative away. Validate the isolated change at the same scale and budget against full FP32 and the original mixed recipe. It increases traffic and may lose the fast contraction kernel.

Inputs are the same features, labels and scale as in the original caller. The model now has two dense linear layers. Rows are examples. Both variants round the scaled output derivative and both parameter gradients to FP16 before widening for the optimizer. `matmul32` promotes operands to FP32 and uses the same index order and FP32 fused multiply-add as `contract`, returning the accumulator before output rounding. Both variants use this routine so a kernel change cannot explain their difference. The Boolean `keep_dH_wide` selects only the cast between the two backward layers. Flatten each weight matrix in row-major order and concatenate layer 1 then layer 2. Save both shapes to split the master and working vectors. Use the same packing for optimizer state and gradients.

~~~
scaled_grad_two_layers(X,y,packed_Wh,S,total_rows,keep_dH_wide):
    W1h,W2h = split_and_reshape(packed_Wh,saved_shapes)
    X1h = half(X); Hh = contract(X1h,W1h)
    status,cache = forward(Hh,W2h)
    if status!="ok" or any_nonfinite(X1h,Hh): return "invalid forward",empty
    _,_,p,logp = cache
    loss_sum = -sum32(logp[i,y[i]] for all rows i)
    if any_nonfinite(loss_sum,p): return "invalid forward",empty
    dYh = half((p-one_hot(y,C))*(single(S)/total_rows))
    dW2h = half(matmul32(transpose(Hh),dYh))
    dH = matmul32(dYh,transpose(W2h))
    if not keep_dH_wide: dH = single(half(dH))
    dW1h = half(matmul32(transpose(X1h),dH))
    if any_nonfinite(dYh,dH,dW1h,dW2h): return "invalid gradient",empty
    return "ok",(loss_sum,single(concatenate(flatten(dW1h),flatten(dW2h))))

# Call fit with packed weights, substituting scaled_grad_two_layers with the chosen Boolean inside attempt.
# For inference, split state.Wh with the same shapes and return the second layer's predictions.
predict_two_layers(X,state):
    W1h,W2h = split_and_reshape(state.Wh,saved_shapes)
    Xh = half(X); Hh = contract(Xh,W1h)
    if any_nonfinite(Xh,Hh): return "invalid forward",empty
    status,cache = forward(Hh,W2h)
    if status!="ok": return status,empty
    return "ok",argmax(cache.p,axis=classes,first_index_on_ties=true)
~~~

Consider a backward coordinate with one contributing product $2^{-14}\times 2^{-14}=2^{-28}$ for $dH$ and input activation $2^{10}$ in the previous layer. Rounding $dH$ to FP16 gives zero. Keeping it wide gives a first-layer parameter gradient of $2^{-18}$, which survives the ordinary FP16 parameter-gradient store. Both variants still lose a parameter gradient of $2^{-28}$ at that store if the interlayer derivative was already representable. This comparison isolates which narrowing boundary can change the optimizer input.

FP16 parameters plus a separate FP32 master require **six bytes per parameter** before gradients and optimizer slots, versus four for one FP32 copy. With $P$ weights and $A$ saved activation values, those two components alone take $6P+2A$ bytes versus $4P+4A$. Their ratio approaches one half only when activations dominate. Momentum or Adam state, workspaces, cached casts, FP32 gradient buffers and candidate-state copies can change the actual peak. Inference uses neither the optimizer nor loss scaling. It still needs adequate forward range and a useful low-precision kernel. For a model already overflowing in its unscaled FP16 forward, the fixed or dynamic loss-scale controller has no influence over the failing operation. [Paper, §§3.1, 3.3 and 5](https://arxiv.org/pdf/1710.03740v3)

## Remaining gaps and sources

A conference-era NVIDIA Caffe revision exposes separate storage and arithmetic types and applies the global scale to the softmax loss derivative. Its single-device, unclipped update path divides the parameter gradient by that scale before applying an update. This source corroborates the operation order, but no experiment-specific commit identifies all Table 1–3 runs. The later NVIDIA Apex wrapper builds FP32 master parameters, unscales gradients into them and bypasses its optimizer step on detected dynamic overflow. Its active scaler guards the skip in dynamic mode. The static branch above independently checks invalid gradients, following the option described in the paper. Native PyTorch automatic mixed precision can keep original trainable parameters in FP32 and select precision per operation. Its model-state layout therefore need not include the explicit persistent pair shown in Figure 1. The arithmetic example, multi-shard trainer and selective wide backward pass here are reconstructions. The authors' internal speech data, per-run seeds and full-job timing are unavailable from these sources. [Conference-era Caffe](https://github.com/NVIDIA/caffe/blob/2c6adf246af3d958b511e247365cc67538576d93/src/caffe/net.cpp) · [Apex optimizer](https://github.com/NVIDIA/apex/blob/9263bc8c6c16555bd55dd759f1a1b8c0cd187d10/apex/fp16_utils/fp16_optimizer.py)

## Review status

The worked examples are arithmetic traces. No model was trained and no performance measurement was run for this study.
