# Fixup initialization for residual networks

## Conclusion and scope

Zhang, Dauphin and Ma initialize a deep residual network so the branches can begin learning at an ordinary stochastic gradient descent (SGD) rate without normalizing activations. Their fixed-update initialization, or **Fixup**, gives each residual branch a zero output at construction, shrinks the preceding weight draws according to branch length and network depth, and adds a small number of trainable scalars. The classifier also starts at zero. These choices determine which parameters can receive a task gradient on the first three updates. The paper demonstrates early trainability up to 10,000 layers on CIFAR-10. Its full ImageNet results show a separate need for regularization. [ICLR 2019 paper, §§3–4](https://openreview.net/pdf?id=H1gsz30cKX)

## Method coverage

| Component | Role |
| --- | --- |
| Shortcut plus residual branch | The inherited ResNet shortcut carries information while the new branch initially contributes zero. A strided or channel-changing shortcut still transforms its input. |
| Depth-scaled random weights and a zero final branch map | The preceding factors control how large a change the last map makes when it starts learning. Zeroing every map would eliminate this feature signal. |
| Zero readout, unit branch multiplier, zero scalar shifts | The readout initially makes class probabilities uniform. The trainable scalar shifts move features relative to nonlinear thresholds. The multiplier changes branch amplitude during learning. |
| Translation adaptation | The authors' fairseq reimplementation replaces LayerNorm with shifts and multipliers, applies different scaling rules to attention and feed-forward weights, and supplies a separate output classifier by default. |
| Mixup, Cutout and dropout | Inherited regularizers. They change training inputs, targets or activations. Their effects on test performance must be distinguished from the initialization's effect on optimization. |

## Construction and development

In a simplified stack $x_{l+1}=x_l+F_l(x_l)$ with a conditionally zero-mean random branch, the variance over initialization obeys $\mathrm{Var}(x_{l+1})=\mathrm{Var}(x_l)+\mathbb{E}[\mathrm{Var}(F_l(x_l)\mid x_l)]$, interpreting vector variance as summed coordinate variances. If a conventional variance-preserving branch contributes variance comparable to that of its input, repeated additions can grow exponentially. In a positively homogeneous bias-free network with cross-entropy loss, the authors relate gradients of block inputs or homogeneous parameter sets to loss minus prediction entropy. Large logits can therefore threaten early optimization. The bounds depend on the stated homogeneity and initialization assumptions. They do not assert that every tensor's gradient explodes. [§2, Eqs. 1–4](https://openreview.net/pdf?id=H1gsz30cKX)

Instead of fixing activation variance alone, consider how one SGD step of size $\eta$ changes the *function*. Branches trained by the same loss can move the logits in correlated directions. With $L$ branches, the authors target a change of order $\eta/L$ per branch to obtain a total of order $\eta$. In the scalar model $F(x)=x\prod_{i=1}^{m}a_i$, a first-order SGD update changes $F$ by $-\eta(\partial\ell/\partial F)\sum_i (x\prod_{k\ne i}a_k)^2$. With bounded nonzero input and output derivative, set $a_m=0$ and each of the other $m-1$ factors to $L^{-1/(2m-2)}$. Only the derivative of the final factor survives and its square scales as $1/L$. For $m=2,L=16$, the surviving feature has relative magnitude $1/4$, giving a squared contribution of $1/16$. For $m=3$ the two preceding weights each receive $16^{-1/4}=1/2$. More generally, Eq. 5 gives an if-and-only-if condition in this scalar setting. For an index $j$ of a smallest factor, $x\prod_{i\ne j}a_i$ must be of order $L^{-1/2}$. With fixed $m$ this is the largest partial derivative, whose square bounds the sum of squared derivatives to within a factor $m$. The paper also suggests starting **all** $m$ factors at $L^{-1/(2m-2)}$. For $x=1$, $m=2$ and $L=16$, the all-small pair $(1/4,1/4)$ starts at $F=1/16$, with both derivatives equal to $1/4$ and their squares summing to $1/8$. The chosen pair $(1/4,0)$ starts at $F=0$, with derivatives $(0,1/4)$ summing in square to $1/16$. Both have the desired order. The authors prefer avoiding a random residual function that must be unlearned. They identify the scaling rule as essential in their extreme-depth experiments; those ablations do not establish necessity for all networks or optimizers. These factors multiply weight **standard deviations** once at construction. Dividing the branch output on every forward pass produces different parameter gradients. [§3 and Appendix B, Eqs. 5, 15–18](https://openreview.net/pdf?id=H1gsz30cKX)

The scalar argument assumes fixed finite branch length, nonnegative factors, an order-one loss derivative and a small step in a local region. A zero output head initially blocks the backbone's supervised gradient, so that first-step calculation describes a branch **once a gradient reaches it**. The shortest path retains ordinary initialization apart from the zero classifier. The added multiplier starts at one because setting both the multiplier and last weight to zero would close both paths to the hidden branch features.

## What the diagrams establish

Figure 1 reads bottom to top. In the basic block, the shortcut bypasses both convolutions. The first weight is shrunk, the last is zero, and the multiplier follows the second convolution. The branch adds its final scalar offset before the residual sum, then the block applies ReLU. The center drawing omits the biases and the right drawing restores them. Figure 2 highlights three different positively homogeneous parameter sets. Its third example includes one convolution on *each* side of a downsampling merge. Scaling just one path would leave the other summand unchanged. [Figures 1–2](https://openreview.net/pdf?id=H1gsz30cKX)

Figure 3 plots first-epoch **test** accuracy against depth on a logarithmic axis. Fixup and batch normalization remain trainable out to the rightmost point, with visible variation at 10,000 layers. Scaling each block output by $1/\sqrt{2}$ and layer-sequential unit-variance initialization lose ground at the same learning rate. The authors used width one, peak rate 0.1, decay $5\times10^{-4}$ and batch size 128 through 1,000 layers, then 64 at 10,000 layers. The plot measures one epoch, and does not give a converged accuracy at the deepest setting. Figure 4 tracks ten-minibatch-smoothed training accuracy in the first three epochs. Removing shifts or shrinking the recommended scale slows progress. With no biases and ten times the recommended scale the curve stays near chance. In Figures 5–6 the unregularized Fixup model has lower training error but higher test error, and the ImageNet test curves narrow with Mixup. [§4.1 and Appendix C, Figures 3–6](https://openreview.net/pdf?id=H1gsz30cKX)

## Evidence and possible causes

| Setting | Observed comparison | Decision supported |
| --- | --- | --- |
| CIFAR-10 ResNet-110 | Test error 6.61% with batch normalization, 7.78% with Xavier initialization, 7.24% with Fixup. The Xavier comparison used a smaller rate and different training conditions. | Fixup supported the large-rate recipe. A matched rate sweep and equal training budget are needed to isolate a generalization advantage. |
| ImageNet ResNet-50, 100 epochs | Test errors were 23.6% with batch normalization, 27.6% with Fixup and 31.5% with Xavier. With Mixup, batch normalization scored 23.3%, group normalization 23.9% and Fixup 24.0%. | Removing normalization changed regularization needs. The Mixup strengths were selected independently: 0.2, 0.1 and 0.7 respectively. |
| ImageNet ResNet-101, 200 epochs | With Mixup, Fixup and group normalization both scored 21.4% error. Batch normalization with Mixup scored 20.8%. | Comparable full recipes on one metric do not make their training dynamics equivalent. |
| Wide residual networks with Mixup and Cutout | CIFAR-10 error 2.3% Fixup versus 2.5% batch normalization. SVHN error 1.4% each. Architectures were WRN-40-10 and WRN-16-12 respectively. | Strong regularization can narrow the gap on these image tasks. |
| Machine translation | On IWSLT German–English the LayerNorm and Fixup models scored 34.2 and 34.5 BLEU. On WMT English–German both scored 29.3. The paper reports 200,000 updates and dropout 0.5 and 0.4 respectively. | The translation adaptation is viable in these settings. It also changes shifts, scales and initial weights, so it cannot isolate the effect of removing LayerNorm. |

The CIFAR-10 table describes results as means or medians over five runs. It does not provide the seed distribution needed for a paired uncertainty calculation. Reduced test error after Mixup is consistent with overfitting in the unregularized run. Differences in augmentations, schedules or architecture also matter when comparing across cited work. [Tables 1–4](https://openreview.net/pdf?id=H1gsz30cKX)

## Implement the method

### 1. Construct and apply image residual branches

Inputs are a choice of CIFAR basic, ImageNet basic or ImageNet bottleneck, ordered stage lengths $n_s>0$, class count $C>1$, and model input images of shape $[B,3,H,W]$. $L=\sum_s n_s$ counts residual branches, excluding the stem, classifier, and projection shortcuts. $m$ counts only the convolutions inside one branch. A convolution specification includes kernel size, channel widths, stride and padding. Normal weights use independent draws, and all convolution biases are disabled. The positional convolution arguments specify input channels, output channels, kernel, stride and padding. A fresh scalar is broadcast across batch, channels and space. The unscaled stem keeps the host default, uniform on $[-1/\sqrt{f_{in}},1/\sqrt{f_{in}}]$ with $f_{in}$ equal to input channels times kernel area in the specified PyTorch 1.0 host.

~~~text
make_block(spec, L):
    m = number of main-branch convolution specs; require m >= 2 and L >= 1
    for i from 1 to m:
        W[i] = convolution specified by spec[i]
        fanout = output_channels(W[i]) * kernel_height(W[i]) * kernel_width(W[i])
        W[i].weight = normal(0, sqrt(2/fanout) * L^(-1/(2*m-2))) if i<m else zeros
        pre[i], post[i] = new trainable scalar(0), new trainable scalar(0)
    a = new trainable scalar(1)
    if spec.shortcut == projection:
        P = bias-free 1-by-1 convolution with specified stride and output width
        P.weight = normal(0, sqrt(2/output_channels(P)))
    return block(W,pre,post,a,shortcut spec and P if used)

block(B, x):
    r = x
    for i from 1 to m-1:
        r = ReLU(B.W[i](r + B.pre[i]) + B.post[i])
    r = B.a * B.W[m](r + B.pre[m]) + B.post[m]
    if B.shortcut == identity: s = x
    if B.shortcut == projection: s = B.P(x + B.pre[1])
    if B.shortcut == cifar_double:
        v = (x + B.pre[1]) sampled every 2nd pixel along both spatial axes
        s = concatenate(v, zeros_like(v), along=channel)
    return ReLU(s + r)

build_image(host, stage_lengths, C):
    if host == CIFAR: stem = conv(3,16,3x3,stride=1,pad=1); widths = [16,32,64]
    else: stem = conv(3,64,7x7,stride=2,pad=3); widths = [64,128,256,512]
    require len(stage_lengths)==len(widths)
    for each stage s and its blocks in sequence, with c initially stem output channels and w the stage width:
        t = 2 for the first block of a stage after the first, else 1
        basic:      spec = [conv(c,w,3x3,t,1), conv(w,w,3x3,1,1)]
        bottleneck: spec = [conv(c,w,1x1,1,0), conv(w,w,3x3,t,1), conv(w,4*w,1x1,1,0)]
        choose identity if stride and channel count match, else cifar_double or ImageNet projection
        append spec including its shortcut, assign its output channels to next block input c
    B = [make_block(spec, sum(stage_lengths)) for spec in stage order]
    stem_shift, head_shift = new trainable scalar(0), new trainable scalar(0)
    Wclass = zeros(C, final stage output width); bclass = zeros(C)
    return model(stem, B, stem_shift, head_shift, Wclass, bclass, host)

image_logits(M, x):
    x = ReLU(M.stem(x) + M.stem_shift)
    if M.host belongs to ImageNet: x = maxpool(x, kernel=3, stride=2, padding=1)
    for B in M.B: x = block(B,x)
    h = spatial_mean(x) + M.head_shift
    return h @ transpose(M.Wclass) + M.bclass
~~~

For the CIFAR host use a $3\times3$ stride-one stem with 16 channels, then basic stages of widths 16, 32 and 64. Basic branches have two $3\times3$ kernels with padding one. The first convolution of the first block in each later stage takes stride two; its shortcut samples with a $1\times1$ stride-two average pool and appends zero channels. ResNet-110 uses 18 blocks per stage, so $L=54$, not 110. The input shift of a transition block is shared with its shortcut, which gives it a gradient path even while the last branch map is zero. For constant positive input at a transition, the initial output has the sampled original channels followed by zeros. This block cannot be described as an identity on the original tensor. [CIFAR model and stage constructors](https://github.com/hongyi-zhang/Fixup/blob/f3fa449fbb8906ccb7143cea822f8b964b3d9258/cifar/models/fixup_resnet_cifar.py)

For ImageNet the stem is $7\times7$, 64 channels, stride two, padding three. The four stage base widths are 64, 128, 256, 512. A basic branch has two $3\times3$ maps as above. A bottleneck has $1\times1$ to base width, $3\times3$ at base width, then $1\times1$ to four times base width. The middle bottleneck convolution takes the stage transition stride; the $1\times1$ maps have no padding. The first block in stages two through four downsamples, and any stride or channel change uses a learned $1\times1$ projection on the shortcut. All other strides are one. ResNet-50 uses bottleneck stage lengths $(3,4,6,3)$, so $L=16$ rather than the advertised network depth 50. ResNet-101 uses $(3,4,23,3)$. In both models, each ordinary branch starts with output zero before its shortcut sum even though its earlier convolutions are random. [ImageNet models](https://github.com/hongyi-zhang/Fixup/blob/f3fa449fbb8906ccb7143cea822f8b964b3d9258/imagenet/models/fixup_resnet_imagenet.py)

### 2. Train, predict and trace the first three updates

Inputs are a model from build_image, minibatch images $X$, aligned class indices $y$, Mixup concentration $\alpha\ge0$, learning rates by parameter group, momentum $0\le\mu<1$, coupled weight decay $\lambda\ge0$, and velocity $v$ initialized to zero on a new run. Distinct biases and multipliers belong to the scalar-rate group in the release, along with the classifier's vector bias because its name contains “bias.” Other kernels and the head weight use the weight rate. Validate using unmixed examples. Softmax cross-entropy accepts a probability vector as its target.

~~~text
image_step(M, X, y, alpha, rates, mu, decay, v):
    perm = random permutation of batch rows
    t = sample Beta(alpha, alpha) once for the batch if alpha>0 else 1
    U = t*X + (1-t)*X[perm]
    T = t*one_hot(y) + (1-t)*one_hot(y[perm])
    Z = image_logits(M,U)
    loss = mean_cross_entropy(Z,T)
    grad = differentiate(loss, all trainable parameters using this same forward)
    for each trainable parameter p:
        v[p] = mu*v[p] + grad[p] + decay*p
        p = p - rates[group(p)]*v[p]
    return M, v, loss

predict_image(M, X):
    probabilities = softmax(image_logits(M,X), over=classes)
    return probabilities, smallest class index attaining each row maximum
~~~

At initialization the class logits are zero for every image. The upstream derivative of the features is $W_{\rm class}^{\top}(p-y)=0$. On update 1 the head can learn if features and labels do not cancel. No upstream parameter receives a supervised gradient. On update 2 a nonzero head can transmit error through the shortcuts. The final branch weights, final branch shifts, stem and active shortcut parameters can now receive gradients. The multiplier still sees a zero pre-scaled branch output, and earlier branch-only weights are blocked by the zero final map. On update 3 a changed final map can transmit gradients to earlier branch weights and to a multiplier if the branch output is now nonzero. Dead ReLUs, cancellations or a degenerate batch can delay these events. Coupled decay moves nonzero weights and unit multipliers even with zero task gradient, and existing momentum can also move them. These are separate from the onset of learning from labels.

For a positive scalar toy block $h=x+w_2w_1x$, $x=1$, $w_1=1/4$, $w_2=0$, two-class head weights $(0,0)$ and label class 1, the first-step logit error is $(-1/2,1/2)$. Under plain SGD without biases or decay the next head is $(\eta/2,-\eta/2)$. Its gradient with respect to $h$ is now nonzero. The derivative through $w_2$ is $w_1x=1/4$, and through $w_1$ is $w_2x=0$. On the following pass $w_2$ can be nonzero, opening the earlier weight. A second zero weight in series would prevent either from opening through their product. [§3 and CIFAR training code](https://github.com/hongyi-zhang/Fixup/blob/f3fa449fbb8906ccb7143cea822f8b964b3d9258/cifar/cifar_train.py)

### 3. Apply the published translation adaptation

Inputs are encoder depth $E$, decoder depth $D$, a common model width divisible by head count, untied source/target lookup tables and a separate dense target readout, and the ordinary encoder–decoder translation host's masks, vocabulary, feed-forward width and dropout probabilities. Use nonempty source sequences with at least one visible key and right-padded targets whose last real token is the end-of-sentence token (EOS). The historical host reuses EOS as the starting decoder input. PAD denotes padding. Teacher input for a row with real labels [A,B,EOS] is [EOS,A,B], aligned with the same three labels. The portable teaching loops handle a single unpadded example during inference. A shift is the released $u-b$ with a learned scalar $b=0$ initially. Each call site has a distinct shift and branch multiplier $a=1$. A fresh Xavier-uniform draw uses the whole matrix's input and output widths. Dropout is applied only in training.

~~~text
init_translation(E,D,host):
    N = 2*E + 3*D                        # residual sublayers, including cross-attention
    for each encoder self, decoder self, and decoder cross-attention site:
        n = 12 if decoder cross-attention else N   # actual reimplementation default
        QKV = Xavier_uniform([3*width,width]) * n^(-1/6)
        O = zeros(width,width)           # no projection biases
        allocate one input shift and one output multiplier
    for each encoder or decoder feed-forward site:
        W1 = Xavier_uniform([ff_width,width]) * N^(-1/2); W2 = zeros(width,ff_width)
        allocate three shifts, one multiplier and no affine vector biases
    allocate trainable lookup weights normal(0,1/sqrt(width)), padding row initialized to zero
    allocate a final encoder shift and scale, final decoder shift, and zero output matrix H
    return model with these independent sites

att_site(A, x, memory, allow, is_self, train):
    qin = x - A.shift
    yin = qin if is_self else memory
    Q,K,V = apply respective rows of A.QKV to qin,yin,yin; split each into heads
    P = row_softmax((Q @ transpose_keys(K))/sqrt(head_width) over allowed keys)
    h = merge_heads(dropout(P,attn_rate,train) @ V)
    return x + A.scale * dropout(linear(h,A.O),residual_rate,train)

ff_site(F,x,train):
    r = ReLU(linear(x-F.shift1,F.W1)-F.shift2)
    r = dropout(r,relu_rate,train)-F.shift3
    return x + F.scale * dropout(linear(r,F.W2),residual_rate,train)

translation_logits(M, src, prefix, train):
    x = dropout(sqrt(width)*src_lookup(src) + source_positions, residual_rate,train)
    for encoder layer e:
        x = att_site(e.self,x,None,source_nonpad_keys,True,train)
        x = ff_site(e.ff,x,train)
    memory = M.enc_scale*(x-M.enc_shift)
    y = dropout(sqrt(width)*target_lookup(prefix) + target_positions, residual_rate,train)
    for decoder layer j:
        y = att_site(j.self,y,None,causal_visible_prefix,True,train)
        y = att_site(j.cross,y,memory,source_nonpad_keys,False,train)
        y = ff_site(j.ff,y,train)
    return linear(y-M.dec_shift,M.H)

translation_step(M, state, batches):
    # At a fresh start, moments and completed update count u are zero.
    numerator = 0; count = 0
    for each (src,target) participating in this optimizer update:
        for each target row, move its last real EOS to the front in a private teacher copy
        Z = translation_logits(M,src,teacher_copy,True); logp = log_softmax(Z,last_axis)
        for each nonpadding target y at aligned position r:
            numerator -= 0.9*logp[r,y] + (0.1/vocab_size)*sum(logp[r,:])
            count += 1              # every vocabulary column enters smoothing, including PAD
    require count > 0; loss = numerator/count       # sum across participants before dividing
    G = gradients(loss,M); norm = joint Euclidean norm of all gradient entries
    if norm > 25: multiply all G by 25/(norm+1e-6)
    u = state.completed_updates; t = u+1
    rate = 1e-7+(5e-4-1e-7)*u/4000 if u<4000 else 5e-4*sqrt(4000/u)
    for each parameter p receiving a gradient:
        m[p] = 0.9*m[p] + 0.1*G[p]; v[p] = 0.98*v[p] + 0.02*G[p]^2
        increment per-parameter step k[p] (initially zero)
        c = rate * sqrt(1-0.98^k[p])/(1-0.9^k[p])
        p = (1-rate*1e-4)*p - c*m[p]/(sqrt(v[p])+1e-8)
    state.completed_updates = t; return M, state (including m,v,k), loss

translate_one(M, src, max_tokens):
    prefix = [EOS]; require max_tokens positive and at least one non-PAD, non-EOS ID
    repeat up to max_tokens times:
        Z = translation_logits(M,src,prefix,False)
        allowed = all target vocabulary IDs except PAD
        if len(prefix)==1: exclude EOS also             # require one emitted token
        next = highest final-position logit over allowed (portable tie: smallest permitted ID)
        if next == EOS: break
        append next to prefix
    return prefix after its initial EOS
~~~

With six layers on each side, $N=30$. The main self-attention input projections use $30^{-1/6}$ and the first feed-forward weights use $30^{-1/2}$. The decoder's cross-attention constructor omits the count argument, so its packed query, key and value weights use the module default $12^{-1/6}$. Its output map is still zero. Encoder and decoder residual streams initially pass their embeddings through, but the untied vocabulary head returns zero logits. After the head opens, decoder branch endpoints can learn. The encoder's task signal through cross-attention also requires a nonzero cross-attention output projection. If the decoder readout is tied to its input table, the release uses the existing nonzero lookup matrix as the readout; zeroing it would erase the embeddings and change both paths. The algorithm above assumes the default untied dense case. The decoder illustration recomputes the prefix, excludes padding and permits EOS after one emitted token. The historical generator seeds with EOS too, masks PAD, defaults to a minimum output length of one before finalization, and supports beam search and cached inference. For target sentences with two and four real labels, the loss denominator is six. All six gold classes also receive their uniform $0.1/V$ smoothing share for vocabulary size $V$. Weight decay in this historical Adam update acts outside the moment accumulation. [Translation architecture](https://github.com/hongyi-zhang/Fixup/blob/f3fa449fbb8906ccb7143cea822f8b964b3d9258/fairseq/fairseq/models/transformer_zero.py) · [Attention initialization](https://github.com/hongyi-zhang/Fixup/blob/f3fa449fbb8906ccb7143cea822f8b964b3d9258/fairseq/fairseq/modules/multihead_attention_zero.py)

The IWSLT architecture in the release uses width 512, feed-forward width 1,024, four heads, and six encoder and six decoder layers. Its example command uses Adam with moments 0.9 and 0.98, peak rate $5\times10^{-4}$, 4,000 warmup steps starting at $10^{-7}$, inverse-square-root decay and a maximum of **226,000** updates. The paper reports **200,000**. The supplied file is the 16-page ICLR conference manuscript; the repository calls itself a reimplementation. Neither the script limit nor the attention constructor exception establishes what ran in every original experiment. [Example command](https://github.com/hongyi-zhang/Fixup/blob/f3fa449fbb8906ccb7143cea822f8b964b3d9258/fairseq/run.sh)

## Use and adapt the method

Start a fresh, deep image model with the architecture-specific count, then compare it with the same normalized model and a normalization-free conventional initialization at equal batch size, compute and rate schedule. Measure median and spread over seeds, instability rate, early function change on fixed examples and final validation error. The 0.1 CIFAR rate is evidence for the paper's batch-size regime. The image reimplementation uses momentum 0.9 and weight decay, with the initial ordinary weight rate proportional to batch size. Its scalar/bias group starts at one tenth of the configured base rate, so its ratio to the ordinary group depends on batch size. The authors specifically report benefit from the lower scalar rate under strong regularization. The CIFAR script defaults to Mixup concentration 1 and weight decay $10^{-4}$, distinct from the depth sweep. The CIFAR default step schedule drops rates at epochs 100 and 150, while its optional cosine schedule differs. The ImageNet script drops rates by ten every 30 epochs. Preserve each baseline's peak, warmup, duration, decay and augmentations in the first comparison. Then tune peak rate, scalar rate and Mixup strength under equal validation budgets. Retuning cannot by itself distinguish a beneficial impulse-size change from extra regularization. [CIFAR trainer](https://github.com/hongyi-zhang/Fixup/blob/f3fa449fbb8906ccb7143cea822f8b964b3d9258/cifar/cifar_train.py) · [ImageNet trainer](https://github.com/hongyi-zhang/Fixup/blob/f3fa449fbb8906ccb7143cea822f8b964b3d9258/imagenet/imagenet_train.py)

To deepen a trained model while preserving its predictions on the conversion pass, **retain its nonzero head, existing weights, normalization parameters and running statistics**. Insert new shape-preserving residual branches at specified features. Use a plain addition on the inserted shortcut so signed inputs survive. Applying the image block's final ReLU to an arbitrary signed feature would discard its negative coordinates. This is a proposed transfer procedure, not one of the reported experiments.

Inputs are a pretrained host with ordered insertion boundaries and equal input/output shape at each, fixed evaluation behavior for every retained module, a labeled adaptation split with the same output semantics, and a chosen positive branch count $L_*$ for initializing the new branches (initial trial: total number of old and new residual branches). Old features, downstream operations and output dimensions are unchanged. Each new two-map branch has a nonlinear hidden feature, unit multiplier, zero final map and scalar shifts. Only new branches are optimized in this trial.

~~~text
extend(old, insertion_specs, Lstar):
    M = copy old, including its readout and normalization buffers
    freeze retained parameters; keep all retained modules in evaluation mode on every call
    for spec in insertion_specs in forward order:
        require spec output shape equals boundary input shape
        B = make_block(spec.identity_two_convolutions, Lstar)
        insert after the boundary, before its former next operation:
            h = ReLU(B.W[1](x+B.pre[1]) + B.post[1])
            x = x + B.a*B.W[2](h+B.pre[2]) + B.post[2]
    return M, fresh optimizer over new parameters with zero momentum

adapt_step(M, opt, X, y):
    logits = M(X) through retained stem, inserted additions and retained head
    loss = mean_cross_entropy(logits,y)
    update new parameters with opt using gradients through frozen downstream operations
    return M, opt, loss
~~~

At conversion each inserted branch returns its input, including a value such as $-2$. Evaluation logits agree exactly in real arithmetic. The retained head already propagates task gradients, so the final map and post-branch shift can learn on update 1. The earlier map and multiplier can learn on update 2 if the terminal weight changed and downstream gradients are nonzero. This differs by one step from the fresh zero-head classifier. Freezing parameters must still allow differentiation through downstream operations with respect to the inserted activation. Do not change running statistics or activate old dropout when training the new branch. Save insertion positions, weights, optimizer state, schedule and random state for continuation. A new task with different output classes needs a separately aligned readout. Zeroing that readout breaks immediate output preservation and delays branch learning again.

## Specific limits and candidate improvements

A zero final branch layer removes its forward contribution, but post-add ReLU, downsampling and an incompatible shortcut can still change the host function. A one-weight branch has $m=1$ and the depth exponent is undefined. A pretrained normalization layer can also contain learned channel-specific scaling and offsets, and training-time batch normalization depends on the other examples. Replacing these operations by one scalar does not preserve a trained model. The insertion experiment leaves such layers intact. Reject that adaptation if held-out accuracy fails to improve over a frozen model or a matched-budget fine-tune, even when the initial equality holds.

An alternative is ReZero, which starts with a **zero gate and a live random branch**. A fair transfer comparison at one unchanged host boundary uses $x+aR(x)$ with $a=0$ and leaves the final map of $R$ randomly initialized. With nonzero upstream signal, the gate can move immediately, while branch weights initially receive zero task gradient. Fixup instead has a unit gate and zero final map. The first change can select an entire set of final-map coefficients rather than one shared direction. Using both zero rules simultaneously leaves a dead product unless another path opens it. Compare the two proposals on the same insertion sites, frozen host, validation split, active-parameter counts and update budget; track the branch output after steps one and two as well as downstream accuracy. [Bachlechner et al., ReZero, §3](https://proceedings.mlr.press/v161/bachlechner21a/bachlechner21a.pdf)

Fixup avoids training-time normalization reductions, synchronization and running-statistic state. Its scalars add $O(m)$ parameters per branch, plus elementwise broadcast operations and their gradient reductions. Dense convolutions, their backward passes and optimizer state remain. A zero-initialized endpoint still needs its input and gradient computed if it is to learn. An inserted frozen-host experiment saves optimizer state for old parameters, but still backpropagates through intervening frozen layers to every trained insertion. The paper's curves report convergence and accuracy under specific recipes. They do not quantify deployment latency or end-to-end memory savings on a new device.

## Remaining gaps and sources

The scalar derivation cannot choose an exponent for an arbitrary nonlinear or multiplicative graph. In particular, translation uses an implementation-specific one-sixth power on packed projections. Its score products and softmax do not meet the homogeneous scalar model. The paper provides no direct test of the default-12 cross-attention choice against the total-branch count, or of the pretrained insertion procedure above. Source and implementation record
