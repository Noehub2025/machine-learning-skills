# Normalizer-Free Networks for large-scale image recognition

## Conclusion and scope

Brock and colleagues trained residual image classifiers without using other examples in the minibatch to normalize a hidden activation. Their method combines an earlier variance-controlled residual block with **adaptive gradient clipping** (AGC). For each output unit, AGC caps the norm of the incoming data gradient relative to that unit's current weight norm. This allowed larger learning rates and stronger augmentation in the tested networks. A separate redesign of the bottleneck and stage widths improved accuracy at a given measured training latency.

On ImageNet, NFNet-F1 reached 84.7% single-crop top-1 accuracy, matching the authors' EfficientNet-B7 comparison at about one ninth its TPUv3 step time. NFNet-F6 reached 86.5% with an additional sharpness-aware training procedure. Transferring a larger model trained on 300 million extra images produced 89.2%. Those are three different comparisons. The supplied file is the 13-page 2021 International Conference on Machine Learning paper. The 22-page February 2021 preprint supplies the appendices referenced by that file. [Conference paper, §§5–6](https://proceedings.mlr.press/v139/brock21a/brock21a.pdf) · [Extended paper](https://arxiv.org/pdf/2102.06171v1)

## Method coverage

| Component | Decision it changes |
| --- | --- |
| Scaled weight standardization, fixed input and output multipliers, and a zero-initialized branch gain | Make the branch start quietly and control signal propagation without activation normalization. |
| Adaptive gradient clipping | Limit unusually large unit gradients after aggregation, before weight decay and momentum. Preserve smaller gradients. |
| Two grouped spatial convolutions, channel attention, stage widths and depths | Choose where to spend computation by timing complete training steps on the intended hardware. |
| Strong augmentation, stochastic depth, head dropout and averaging weights across updates | Regularize the classifier and choose weights for evaluation. These operate at different points in training. |
| Optional local sharpness-aware perturbations and transfer | Distinguish the standard released F0–F5 recipe from F6's additional training work and from pretraining on external data. |

## Construction and development

The immediate predecessor, NF-ResNet, already replaced activation normalization. Its authors observed that a nonlinearity with a positive mean can make different images activate the same channels. Centering each convolutional output filter over its inputs suppresses the response to a uniform input offset. Rescaling the centered filter and the activation helps preserve signal variance at initialization. A small multiplier $\alpha$ at the output of each residual branch limits growth with depth. An additional learnable scalar, initialized to zero, starts an ordinary residual block as the identity. The predicted input variance is a design calculation independent of the current minibatch. The actual network with all these gains at zero need not realize that predicted variance. [Earlier NF-ResNet study](https://arxiv.org/pdf/2101.08692) · [Conference paper, §3](https://proceedings.mlr.press/v139/brock21a/brock21a.pdf)

Large-batch training exposed another problem. A global norm threshold can suppress gradients for all units because one unit has a large gradient. A layer-wide norm can likewise hide an outsized change to a small output filter. AGC compares each unit to itself and only reduces gradients above the threshold. For plain gradient descent with no decay or momentum, this caps relative step size at approximately the learning rate times the clipping threshold, subject to the denominator floor. Momentum, decay and Nesterov's extra term alter the eventual update. Layer-wise adaptive rate scaling (LARS) rescales updates based on norms even when the gradient is small. The paper reports that it could stabilize large-batch training, but gave poorer performance in these experiments. [Conference paper, §4 and Eqs. 2–3](https://proceedings.mlr.press/v139/brock21a/brock21a.pdf)

## What the diagrams establish

- Figure 1 plots single-crop validation accuracy against **seconds per training step** on TPUv3 at 32 examples per device. It compares complete models with different architectures and resolutions. The plot cannot assign the horizontal difference to removing batch normalization alone.
- Figure 2 sweeps global batch size and clipping threshold on earlier NF-ResNet-50 and NF-ResNet-200 models trained for 90 epochs. The threshold sweep spans 0.01–0.16. Larger batches needed tighter clipping in that learning-rate schedule. The extended Appendix D reports the mean of the best four of five AGC runs, which can conceal one failed run per setting.
- Figure 3 reduces the bottleneck to a $1\times1$, two $3\times3$ and a $1\times1$ convolution. Extended Figures 5–6 show what the shortcut actually receives. A downsampling shortcut uses the scaled preactivation, pooling and a projection. An ordinary shortcut bypasses the scaling, nonlinearities and all four convolutions. The drawing places variance scaling before the first activation. The release applies it **after** the scaled activation. These differ for the Gaussian error linear unit (GELU). Extended Appendix C describes GELU inside the squeeze-and-excitation gate, whereas the released gate uses a rectified linear unit (ReLU). The implementation below follows the release on both points. [Conference Figures 1–3](https://proceedings.mlr.press/v139/brock21a/brock21a.pdf) · [Extended Figures 5–6 and Appendix D](https://arxiv.org/pdf/2102.06171v1) · [Released residual block](https://github.com/google-deepmind/deepmind-research/blob/6fcb84268e74af981ae1496bfc2cb9ba9d701ef2/nfnets/nfnet.py)

## Evidence and possible causes

On ImageNet, the full 360-epoch F0 recipe reached 83.6% top-1 across the Table 2 comparison, versus 80.4% for the starting architecture and 81.3% after changing stage widths and adding a second spatial convolution. F3 rose from 82.3% to 82.7% with those two architecture changes and to 85.7% after augmentation. The authors averaged three seeds. These are cumulative changes. The separate default-width-plus-augmentation row reached 83.1% on F0 and 85.5% on F3. The evidence attributes substantial gains to the training recipe, with smaller gains from the revised width pattern under that recipe. It does not measure all possible interactions independently. [Conference paper, Table 2](https://proceedings.mlr.press/v139/brock21a/brock21a.pdf)

F1 has 132.6 million parameters and took 158.5 ms per TPUv3 step in Table 3. F5 reached 86.0% without sharpness-aware minimization (SAM) and 86.3% with it. Step timing used the median over 5,000 steps with inputs on-device, 32 TPUv3 devices and 32 examples per device, including gradient synchronization. The separate V100 measurements used one GPU, sometimes with gradient accumulation. The TPUv3 speed ratio describes that setup. Deployment throughput, model storage and training on a bandwidth-limited host must be measured separately. The authors' batch-normalized versions were 20–40% slower and slightly less accurate in the stable comparisons; they report that F4/F5 batch-normalized training was unstable and offer reduced precision as a possible cause. This closer architecture control supports a smaller effect than the cross-family speed comparison. [Conference paper, §6 and Table 3](https://proceedings.mlr.press/v139/brock21a/brock21a.pdf) · [Extended Appendix A.2](https://arxiv.org/pdf/2102.06171v1)

## Implement the method

### Build and run the classifier

Inputs are minibatches in batch-height-width-channel order. A convolution kernel is stored as height, width, input channels **per group**, and output channels. Each output unit connects only to its group's inputs. Distinct named convolutions below own distinct raw kernels, gains and biases. All four stem convolutions have $3\times3$ kernels. All projection shortcuts have $1\times1$ kernels. Initialize raw convolution kernels with fan-in-scaled normal draws, gains to one and biases to zero. Initialize the classifier weight with independent normal draws of mean zero and standard deviation 0.01 and its bias to zero. Assign each spatial convolution its named kernel and each grouped spatial convolution a shape $[3,3,q,D]$, where $D$ is the bottleneck width and the published $q=128$. The gate's two dense maps have independent fan-in-scaled weights and zero biases. Use the released activation $A(x)=1.70150435\,\mathrm{GELU}(x)$ in the main path; the release calls JAX's GELU. For the reference approximation use $\mathrm{GELU}(x)=x[1+\tanh(\sqrt{2/\pi}(x+0.044715x^3))]/2$. All spatial convolutions and strided pooling use SAME output sizes. Averages in padded pooling count valid entries. The per-block scalar $s$ starts at zero. The learned affine parameters and the raw kernel all participate in differentiation through standardization. In the code, $v$ is predicted input **variance**; the preactivation multiplier is $1/\sqrt v$.

~~~
wsconv(X,layer,stride=1,groups=1):
    W,g,b = layer.raw_kernel,layer.gain,layer.bias
    for each output channel o:
        u = W[:,:,:,o]; z = u-mean(u)
        K[:,:,:,o] = g[o]*z/sqrt(max(sum(z*z),1e-4))
    return convolution(X,K,stride=stride,groups=groups,padding="SAME") + b

block(X,L,stride,v,p,train):
    H = A(X)/sqrt(v)
    if stride==2: skip = wsconv(avgpool2x2(H,stride=2),L.shortcut)
    else if channels(X)!=L.out_channels: skip = wsconv(H,L.shortcut)
    else: skip = X
    groups = channels_out(L.in_1x1)/shape(L.group3a.raw_kernel)[2]
    R = wsconv(H,L.in_1x1)
    R = wsconv(A(R),L.group3a,stride,groups)
    R = wsconv(A(R),L.group3b,1,groups)
    R = wsconv(A(R),L.out_1x1)
    U = mean(R,axes=[height,width])            # [B,Cout]
    gate = sigmoid(relu(U @ L.se0 + L.b0) @ L.se1 + L.b1)
    R = R * (2*gate[:,None,None,:])
    if train and p>0: R *= Bernoulli(1-p,shape=[B,1,1,1])
    return skip + 0.2*L.s*R

nfnet(X,theta,f,train):                       # f=0,...,6; all parameter references in theta
    for j,(c,stride) in enumerate([(16,2),(32,1),(64,1),(128,2)]):
        X = wsconv(X,theta.stem[j],stride)
        if j<3: X = A(X)
    counts = (f+1)*[1,2,6,3]                 # elementwise scalar multiplication
    n=sum(counts); i=0; v=1; stages=[]
    for stage in 0..3:
        C = [256,512,1536,1536][stage]
        D = 128 * floor((C/2)/128)          # fixed bottleneck width for published and trial models
        for j in 0..counts[stage]-1:
            stride = 2 if stage>0 and j==0 else 1
            L = theta.block[i]                # C output channels; 1x1 maps to D then back to C
            # Each 3x3 maps D to D with 'groups' groups; SE hidden width = floor(C/2).
            X = block(X,L,stride,v,0.25*i/n,train)
            if j==0: v=1                     # update AFTER this block used its incoming v
            v += 0.2^2; i += 1
        stages.append(X)
    H = mean(A(wsconv(X,theta.final_1x1)),axes=[height,width])    # 1536 -> 3072
    drop=[0.2,0.3,0.4,0.4,0.5,0.5,0.5][f]
    if train: H = H*Bernoulli(1-drop,shape=shape(H))/(1-drop)
    return H @ theta.class_weight + theta.class_bias, stages
~~~

The stochastic-depth mask drops a whole residual branch per example, with **no** division by its keep probability in the release. Head dropout does divide. Both are disabled at evaluation. The constructor's base stochastic-depth default is 0.1; the ImageNet experiment passes 0.25, multiplied by the zero-based block index divided by the total block count. The last block therefore has a rate just below 0.25. A $3\times3$ kernel in the 768-channel bottleneck has six groups with 128 inputs per output filter, giving fan-in $9\times128$. Normalizing over all 768 inputs or across output channels changes the map. A constant raw filter produces a zero effective kernel and still has its additive bias. No minibatch statistics enter any of these convolutions. [Released architecture](https://github.com/google-deepmind/deepmind-research/blob/6fcb84268e74af981ae1496bfc2cb9ba9d701ef2/nfnets/nfnet.py) · [Standardized convolutions, gates and masks](https://github.com/google-deepmind/deepmind-research/blob/6fcb84268e74af981ae1496bfc2cb9ba9d701ef2/nfnets/base.py)

For F0 at $192\times192$, the stem produces $48\times48\times128$. The first stage projects it to 256 channels without changing resolution. Subsequent stages produce $24\times24\times512$, $12\times12\times1536$ and $6\times6\times1536$. The final stage still projects its shortcut because its stride changes even though its channel count stays the same. The second block in stage two receives $v=1.04$ after the stage transition. The output of a zero-gain ordinary block equals its input. A transition still changes resolution or channels. With upstream gradient $dY$, the branch gain can receive $0.2\sum dY\,R$ while branch-internal task gradients vanish at $s=0$. Decay can move eligible raw weights independently. The nonzero random classifier weights (normal standard deviation 0.01, zero bias) and independent random branch features permit different gains to receive different signals. The paper's zero-start learning rate means the first optimizer call can change momentum without changing weights.

### Construct one training batch and one update

Inputs are four equally sized groups of cropped, randomly flipped RGB images at the model's training resolution and their integer class labels. They produce one output batch of twice the size of a single group. In the released pairing, the first two groups supply MixUp examples and the last two CutMix examples in matching row order. RandAugment is the standard random augmentation policy, applied after mixing with four operations and magnitude $[5,10,10,15,15,15,15]$ for F0–F6. Raw pixels are on the 0–255 scale. For math below, normalize each RGB channel by dividing by 255, subtracting $(0.485,0.456,0.406)$ and dividing by $(0.229,0.224,0.225)$. For training, each mixed image goes through the same clamp and integer conversion before RandAugment. Evaluation instead normalizes the floating bicubic crop directly. The one-hot target retains the same coefficient as the corresponding image contribution. For CutMix, $M$ is one **inside** the sampled rectangle and zero outside, following the release.

~~~
mix_batch(groups,f,C):
    rows=[]
    for aligned rows (x0,y0),(x1,y1),(x2,y2),(x3,y3) from the four groups:
        a = sample_beta(0.2,0.2)
        rows.append((a*x0+(1-a)*x1,y0,y1,a))
        t=uniform(0,1); cx,cy=uniform_integer_pixel(width,height)
        rw=floor(width*sqrt(1-t)); rh=floor(height*sqrt(1-t))
        M = pixel_mask([cx-floor(rw/2),cx+floor(rw/2)),
                       [cy-floor(rh/2),cy+floor(rh/2)),clipped_to_image=true)
        b = mean(M)
        rows.append((M*x2+(1-M)*x3,y2,y3,b))
    # Stable regrouping matches the release: all MixUp rows followed by all CutMix rows.
    rows = rows[0::2] followed by rows[1::2]
    for image,y,z,a in rows:
        pixels = unsigned_byte(truncate(clip(image,0,255)))
        aug = cast_to_original_float(RandAugment(pixels,4,magnitude[f]))
        X_row = normalize_RGB(aug)
        Y_row = 0.9*(a*one_hot(y,C)+(1-a)*one_hot(z,C))+0.1/C
        append X_row,Y_row to X,Y in the same order
    return X,Y
~~~

Inputs to the optimizer are model parameters $P$, velocity $V$ initially zero, and an exponential moving average $E$ initially equal to $P$. Each of the $D_r$ replicas has the same positive number of mixed rows, so the mean of the local mean gradients is the global sample mean. A loss is the row mean of $-\sum_c Y_c\log\mathrm{softmax}(z)_c$ with logits promoted to FP32. `gradient` differentiates this loss with respect to **raw** trainable parameters through the model. For optional SAM, $\rho$ is an independently specified positive perturbation radius when SAM is enabled. Cache augmented images and mixed labels and use the same selected rows for the local ascent and as part of the full descent batch. Selecting 20% uniformly without replacement (rounded up) and drawing fresh dropout masks for the second pass are portable choices. A zero ascent gradient produces zero perturbation. Global sums, norms, optimizer and EMA state use FP32; the TPU experiments used bfloat16 for activations and backward arithmetic. Use a finite global batch and parameters and stop before an invalid update. $t$ counts optimizer calls starting at zero, $T$ is the run length in updates, $0<U<T$ the warmup length and $h$ the peak learning rate.

~~~
unit_agc(P,G,lam):
    if count(dimension>1 for dimension in shape(P))<=1: axes=all           # one norm for a scalar or bias/gain vector
    else if rank(P) in [2,3]: axes=[0]             # dense IO, or release's three-axis convention
    else if rank(P)==4: axes=[0,1,2]               # HWIO convolution
    else: error("specify unit layout")
    cap = lam * max(sqrt(sum(P*P,axes,keepdims=true)),1e-3)
    gnorm = sqrt(sum(G*G,axes,keepdims=true))
    return where(gnorm>cap, G*cap/max(gnorm,1e-6), G)

loss(P,rows,f):
    X,Y=rows
    logits,_ = nfnet(X,P,f,train=true)
    return mean_rows(-sum_classes(Y*log_softmax(single(logits))))

step(P,V,E,t,replica_rows,f,use_sam,rho):
    if use_sam: require finite(rho) and rho>0
    for each replica r:
        rows = replica_rows[r]
        Q = P
        if use_sam:
            sub = uniform_subset_without_replacement(rows,max(1,ceil(0.2*len(rows))))
            g = gradient(loss,P,sub,f)
            a = sqrt(sum_over_all_trainable_entries(g*g))
            if not finite(g,a): return "invalid",P,V,E,t
            if a>0: Q = stop_gradient(P+rho*g/a)   # private temporary parameter values
        local[r] = gradient(loss,Q,rows,f)          # evaluated at Q; no differentiation through Q
    G = mean_replicas(single(local))
    if any_nonfinite(G): return "invalid",P,V,E,t
    lr = h*t/U if t<U else h*(1+cos(pi*(t-U)/(T-U)))/2
    for each trainable parameter name j:
        C = G[j] if j==class_weight else unit_agc(P[j],G[j],0.01)
        decay = 0 if j is any bias, affine gain, or SkipInit gain else 2e-5
        d = C+decay*P[j]
        Vnew[j] = 0.9*V[j]+d
        Pnew[j] = P[j]-lr*(d+0.9*Vnew[j])
    k=min(0.99999,(1+t)/(10+t))
    Enew=k*E+(1-k)*Pnew
    if any_nonfinite(Vnew,Pnew,Enew): return "invalid",P,V,E,t
    return "updated",Pnew,Vnew,Enew,t+1
~~~

With $\lambda=0.01$, take a unit with weight $(3,4)$ and gradient $(0.3,0.4)$. Its norm cap is 0.05 and the output is $(0.03,0.04)$. A neighboring unit with weight norm 10 and gradient norm 0.05 keeps its entire gradient. One layer-wide clipping coefficient would couple the two decisions. A zero scalar branch gain has a cap of $10^{-5}$, allowing a nonzero gradient to open the branch. Under the released grouping, a classifier **weight** is decayed and exempt from clipping, while its **bias** is clipped with all other biases and exempt from decay. Section 4 loosely describes excluding the classifier layer. Section 5.1, Appendix A.1 and the code identify its weight specifically. For replicated training AGC sees the averaged gradient. Clipping each replica first can produce a different answer even if the replica losses have equal size. [Conference paper, §§4–5](https://proceedings.mlr.press/v139/brock21a/brock21a.pdf) · [Unit norm and optimizer](https://github.com/google-deepmind/deepmind-research/blob/6fcb84268e74af981ae1496bfc2cb9ba9d701ef2/nfnets/optim.py) · [Parameter groups and experiment recipe](https://github.com/google-deepmind/deepmind-research/blob/6fcb84268e74af981ae1496bfc2cb9ba9d701ef2/nfnets/experiment_nfnets.py)

### Choose train and evaluation settings

Inputs are the F0–F6 index $f$, 1,281,167 ImageNet training images, class count 1,000, a stream of independent shuffled raw-image groups for each replica and validation examples. Train and evaluation side lengths respectively are $[192,224,256,320,384,416,448]$ and $[256,320,352,416,512,544,576]$. The full released training configuration uses a global mixed-example batch of 4,096. The input pipeline consumes two source images per mixed example. The schedule's epoch convention counts resulting training examples. For the paper recipe, $T=\lfloor360\times1281167/4096\rfloor$, $U=5\times1281167/4096$ and $h=1.6$. Initialize parameter trees at the sizes used by the forward pass. Store learned parameters in FP32 and give the unperturbed model one optimizer and one EMA. The released evaluation reports both ordinary and EMA metrics; the caller below explicitly selects EMA.

~~~
train_and_predict(P,f,train_stream,validation,use_sam=false,rho=unspecified):
    if use_sam: require rho is supplied and finite(rho) and rho>0
    V=zeros_like(P); E=copy(P); t=0
    while t<T:
        for replica in replicas:
            groups = next(train_stream[replica])    # crop/flip/bicubic resize to train side
            rows[replica]=mix_batch(groups,f,1000)
        status,P,V,E,t = step(P,V,E,t,rows,f,use_sam,rho)
        if status!="updated": return status,(P,V,E,t),empty
    preds=[]
    for original_id,image in validation:
        side = test_side[f]
        x = center_crop(bicubic_resize(image,[side+32,side+32]),side,side)
        z,_=nfnet(normalize_RGB(x)[None,:,:,:],E,f,train=false)
        preds.append((original_id,argmax(z[0],first_index_on_ties=true)))
    return "finished",(P,V,E,t),preds
~~~

When a predicted output is needed during training, run this same evaluation path on a snapshot. A resumable checkpoint includes parameters, velocity, EMA, step, training configuration, data cursor and random-generator state. SAM ascent parameters are temporary and do not enter the checkpoint. The standard experiment source implements the unperturbed path. The local-subset SAM path reconstructs the extended Appendix A.4 procedure. A local ascent followed by a synchronized descent differs from first averaging all ascent gradients and evaluating one shared perturbation. For example, when two replicas have equal and opposite ascent gradients, a shared direction is zero while their local evaluation points remain distinct. In the paper, using an unrelated ascent batch removed the benefit, and using a same-batch subset reduced extra training latency to 20–40%. The paper gives $\rho=0.05$ for its NFNet fine-tuning experiment; the scratch SAM radius is not established by that number. [Extended Appendices A.1–A.5](https://arxiv.org/pdf/2102.06171v1) · [Earlier SAM study and its implementation choices](sam-2021-sharpness-aware-minimization.md)

## Use and adapt the method

**Transfer a trained NFNet to new labels.** Preserve the raw convolution filters, gains, biases, branch gains, gate parameters, channel order and head feature dimension. A PyTorch port generally permutes released convolution kernels from HWIO to OIHW and transposes dense weights from input-output to output-input. Change the reduction axes for both weight standardization and AGC to match. Reloading effective standardized filters as if they were raw weights and applying learned gains again can alter predictions. Keep input preprocessing, evaluation flags and resolution fixed while checking old-head logits after conversion. A new random head changes the task output immediately. Normalizer-free blocks have no running batch statistics to initialize. [Released weight and layout notes](https://github.com/google-deepmind/deepmind-research/blob/6fcb84268e74af981ae1496bfc2cb9ba9d701ef2/nfnets/README.md)

Inputs are an existing NFNet parameter tree, the new class count $K$, target-domain training images with known integer class IDs, and positive tuning budget $T$. The target task here is single-label classification. Use the same forward dimensions up to the 3,072-feature pool. The base trainer fixes 1,000-way augmentation and a scratch learning-rate schedule. For this portable fine-tuning caller, use new targets, fresh optimizer state, a specified smaller peak rate and an explicit regularization policy. The following proposal uses ordinary augmented images and one-hot labels, omits SAM and preserves the backbone dropout rates. Set $0<U<T$. The curve and clipping threshold are candidates to validate on target data.

~~~
transfer(Pold,K,target_batches,test_images,f,h,U,T):
    P = copy(Pold)
    P.class_weight = normal(0,0.01,shape=[3072,K]); P.class_bias = zeros(K)
    V=zeros_like(P); E=copy(P); t=0
    for per_replica_batches in first_T_batches(target_batches):
        for r,(X,y) in per_replica_batches:
            rows[r]=(normalize_RGB(X),one_hot(y,K))
        status,P,V,E,t=step(P,V,E,t,rows,f,false,0) using h,U,T
        if status!="updated": return status,(P,V,E,t),empty
    for id,image in test_images:
        side=test_side[f]; x=center_crop(bicubic_resize(image,[side+32,side+32]),side,side)
        logits,_=nfnet(normalize_RGB(x)[None,:,:,:],E,f,false)
        output[id]=argmax(logits[0],first_index_on_ties=true)
    return "finished",(P,V,E,t),output
~~~

A nonzero randomly initialized head passes task gradients into the existing backbone on the first backward pass. Existing trained branch gains generally differ from zero. After a zero-rate warmup call, the first nonzero-rate call can update all unfrozen eligible parameters. Reusing the old classifier velocity or the old head's EMA would mix incompatible classes. Compare the initially frozen-feature classifier, full fine-tuning at a common budget, and budgeted retuning of the peak rate and regularization if the new domain shifts strongly.

The published transfer used the private JFT-300M image collection. NF-ResNet and batch-normalized ResNet comparisons pretrained for ten epochs and fine-tuned all layers for 15,000 steps at batch 2,048, peak rate 0.1 with 5,000 warmup steps, then cosine decay. At 384 pixels, their ResNet-50 comparison was 81.1% versus 79.9%. These are single pretrained seeds per architecture. F4+ instead widened stages to $[384,768,2048,2048]$ and pretrained for 20 epochs. Its fine-tuning used SAM, weight decay $10^{-5}$, dropout 0.25 and stochastic depth 0.1. With COCO object detection, replacing the backbone while retaining Mask R-CNN and a feature pyramid gave 46.7 box and 40.9 mask average precision for F0, versus 39.0 and 34.8 for ResNet-50, at higher measured latency. A detector needs the four spatial stage outputs and its own bounding-box and mask supervision. Class probabilities and image labels alone do not supply these targets. [Conference Tables 4–5](https://proceedings.mlr.press/v139/brock21a/brock21a.pdf) · [Extended Appendix A.5](https://arxiv.org/pdf/2102.06171v1)

## Specific limits and candidate improvements

**Separate a clipping failure from an architecture mismatch.** AGC acts on the data gradient, including the gradients of standardized filters in their raw coordinates. It cannot guarantee stability of optimizer momentum or correct an inappropriate rate schedule. Record the fraction of clipped units and actual relative parameter changes by stage. The extended threshold sweep suggests $0.01$ at large batch sizes under the reported rate. At a different batch size, vary the peak rate and clipping threshold together and compare against ordinary global clipping under the same tuning budget. Include failed seeds in the stability outcome. This distinguishes a gain from tighter clipping from a gain explained by lowering the effective learning rate.

**Fit the deployment budget directly.** Wider groups and an extra spatial convolution suit the training accelerators tested here. For a smaller accelerator, first measure F0 at its actual serving batch size and image dimensions. A useful intervention is to change the number of input channels per group while holding block and bottleneck widths fixed. This leaves stage and head interfaces intact, but changes which channels each kernel can access and the fan-in used by weight standardization. A grouped kernel imported across a different partition does not generally represent the same map. Compare separately trained candidates before investing in a checkpoint conversion.

Inputs are the same from-scratch training and validation setup, two candidate group widths $q$ that divide every bottleneck width $D$, a deployment latency ceiling, and a held-out evaluation set distinct from the final test set. In this trial change only the `groups` argument and both grouped kernel shapes in each block. All trials use the same initialized F0 parameter tree for unaffected parameters, training stream seed, example order, budget and optimizer recipe. Each run gets a fresh stream and optimizer. Initialize each changed kernel from its own raw fan-in and recompute its effective filter each forward pass. A candidate's inference latency includes the whole forward pass on the target device.

~~~
score={}; timing={}
for q in candidate_widths:
    P=copy(initial_F0_tree); require q>0
    for block in P.block:
        D=channels_out(block.in_1x1); require D%q==0
        for k in [block.group3a,block.group3b]:
            k.raw_kernel=normal(0,1/sqrt(9*q),shape=[3,3,q,D])
            k.gain=ones(D); k.bias=zeros(D)
    status,state,predictions=train_and_predict(P,0,reset_stream(common_seed),heldout_images)
    if status!="finished": continue
    _,_,E,_=state
    # On the target device: same input shape, batch and precision, after compilation/warmup.
    timing[q]=median_synchronized_wall_time_of(nfnet(serving_batch,E,0,false),repetitions)
    if timing[q]>ceiling: continue
    score[q]=mean(label==heldout_label[id] for (id,label) in predictions)
if score is empty: return no_candidate
return first q in keys(score) sorted by (-score[q],timing[q],q)
~~~

This design trial changes parameter count and arithmetic as well as receptive channel connectivity. Report those quantities alongside latency and accuracy. The authors explored heterogeneous group widths and bottleneck ratios and found inconsistent gains for manual design. Native batch normalization cannot simply be deleted from a trained network to obtain this architecture. It changes how weights, residual scales and learned offsets compose, and published results do not measure such an in-place conversion. [Extended Appendix E](https://arxiv.org/pdf/2102.06171v1)

## Remaining gaps and sources

The release provides ImageNet weights for F0–F5 without SAM and F6 with SAM. The private pretraining corpus and a complete public runner for all SAM, pretraining and detector comparisons were not identified in the released directory. The main training path above follows the released model, preprocessing and optimizer. The subset perturbation, new-label transfer and hardware trial are reconstructions with their choices stated. Kernel timings, memory use, stability and transfer accuracy remain reported results from the cited studies. Source record

## Review status

No model was trained or timed to prepare this report.
