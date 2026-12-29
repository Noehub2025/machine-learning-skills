# EDM2: control the scale of a denoiser and choose its weight average after training

## Conclusion and scope

Two decisions can be taken independently. **When building a diffusion denoiser**, control how much each convolution, residual branch and optimizer step can change the signal. An activation can stop growing even while its underlying weights continue to grow and learning slows. **When an expensive training run has several plausible uses**, save two running averages of its weights. Afterward, a small linear system can reconstruct networks with different amounts of averaging. Each reconstructed network can generate images on its own.

Karras, Aittala, Lehtinen, Hellsten, Aila and Laine demonstrated both ideas in *Analyzing and Improving the Training Dynamics of Diffusion Models* (CVPR 2024). Their exploratory ImageNet-512 denoiser improved from 8.00 to 2.56 in Fréchet inception distance (FID, lower is better) at similar work per evaluation. Scaling the final architecture reached 1.91, and a separate small unconditional guide brought that to 1.81. These numbers compare complete configurations. The evidence for particular mechanisms comes from intermediate configurations, parameter traces and controlled sampling comparisons. The supplied 39-page version, its figures and appendices, the March 2024 code, and the December release are identified in the source record.

## Start from the error that each change addresses

The predecessor combines the residual U-Net of Dhariwal and Nichol with preconditioning and a second-order sampler from *Elucidating the Design Space of Diffusion-Based Generative Models* (EDM). A U-Net reduces spatial resolution to exchange information across an image, then restores it while retrieving fine details from earlier layers. A clean example $y$, noise level $\sigma$ and independent standard Gaussian noise $\epsilon$ give the learning pair $(x=y+\sigma\epsilon,y)$. Under squared error the ideal denoiser predicts the conditional mean of $y$ given $x$, $\sigma$ and the class. Multiplying the prediction error by a positive function of $\sigma$ changes how limited capacity is allocated. The mathematical target at a given noise level stays the same in the unconstrained function class.

EDM2 retains that task, the codec and solver roles, and the coarse U-Net wiring. It changes the operations inside the network, the optimizer's control over their scale, and the weighting of errors at different noise levels. Weight normalization already separated length from direction with a learned scale. EDM2 fixes most such scales, explicitly resets the raw weight length during training, and allows learned gains at a few sites. Its noise-dependent loss applies the multitask uncertainty principle of Kendall et al. to a continuum of noise levels. The second independent contribution uses the training trajectory as a basis for choosing an average after the fact. Predecessor and related papers

| Table 1 step | What changed relative to the preceding configuration | Unguided FID | Million parameters / billions of operations per network evaluation |
| --- | --- | ---: | ---: |
| A | Adapt the EDM baseline to four-channel latents. | 8.00 | 295.9 / 110.4 |
| B | Retune batch, learning rate, Adam response, noise distribution and averaging. Remove attention at resolution 32 and learn noise-dependent loss weights. | 7.24 | 291.8 / 100.4 |
| C | Remove biases and conditioning offsets, add a constant input channel, simplify group normalization, change initialization and embeddings, normalize attention vectors and select width 0.075 (B used 0.090). | 6.96 | 277.8 / 100.3 |
| D | Normalize each learned output filter on use. Initialize unit-Gaussian raw weights, increase peak rate from 0.0002 to 0.0100, change loss scaling and select the average for D. | 3.75 | 277.8 / 101.2 |
| E | Also project stored filters before use, introduce explicit inverse-square-root decay and reselect the average. | 3.02 | 277.8 / 101.2 |
| F | Remove group normalizations, retain weaker channel normalization at each encoder pixel, simplify resampling, output and embedding paths, then select width 0.100 (E used 0.145). | 2.71 | 280.2 / 102.1 |
| G | Compensate for nonlinearities and branch merges, introduce learned gains, remove dropout for this size and reselect the average. | 2.56 | 280.2 / 102.2 |

The comparison held the ImageNet-512 task and 2,147.5 million training-image presentations fixed. A used batch 4,096, B–G used 2,048. Table 1 evaluated 50,000 generated images against all training images and reported the minimum of three sample evaluations **of the same trained network**. The spread in the plots measures sampling variation. It supplies no estimate of variation between independent training runs. Figures 16–22 list every recipe, including the changes in averaging width. [Table 1 and Appendix B](https://arxiv.org/pdf/2312.02696v2#page=2)

**What the measurements separate.** Figure 3 measures magnitude over time and depth, with separate vertical scales for C, D and E. C's large activations rise, D's stay bounded while its raw weight magnitudes grow, and E controls both. Appendix A.6 uses per-feature root mean squares and aggregates the features within resolution and encoder/decoder groups; Figure 3 shows maxima, Figure 15 also shows means. These plots use averaged networks. They support the distinction between activation and weight drift even though D's FID change also includes a new peak rate. Figure 23 explains why projecting weights alone leaves Adam with radial gradient information that the subsequent weight projection discards. Adam's coordinatewise update itself need not be tangent. [Figures 3, 15 and 23](https://arxiv.org/pdf/2312.02696v2#page=27)

**What can be tested on one trained run.** Figure 5b changes the averaging width of one selected weight tensor at a time. All other tensors keep the global optimum. Some B tensors give better scores with a shorter or longer window (7.24 to approximately 6.5); in G these individual departures confer little benefit. Figure 5c shifts the optimum even in units relative to elapsed training time. Figure 6 shows that choosing guidance also changes the preferred width. These sweeps directly change the evaluated weights without changing the optimization trajectory. They cannot establish that removing one normalization layer caused G's narrower optimum. A distinguishing training comparison would hold the raw initialization, optimized sample budget, schedule and validation budget fixed, cross forced projection with explicit decay, then plot raw row lengths, angular updates and FID both at fixed and tuned averaging widths.

## From an image to a denoising target

For 512-pixel images a frozen variational autoencoder (VAE) compresses each RGB image into a $4\times64\times64$ latent array. Precompute posterior means and standard deviations, then draw a new sample for each visit during training. A fixed per-channel affine map measured on the dataset brings the latents toward zero mean and standard deviation $s=0.5$. This differs from normalizing each individual image. Preconditioning keeps a direct path from the noisy input to the denoised output and a separate path through the learned network. The latter predicts a scaled residual in known units. [Appendix B.1 and D.3](https://arxiv.org/pdf/2312.02696v2#page=15) · [Encoder and decoder](https://github.com/NVlabs/edm2/blob/d8299d3c6a037da7e97a3feb013c679d4cde07ba/training/encoders.py)

**Inputs.** Images have channel-first layout. At 512, resize the short edge and center crop to the target square, without flips. The fixed codec is Stability AI’s sd-vae-ft-mse (release identifier stabilityai/sd-vae-ft-mse). It accepts RGB bytes divided by 255. At each resizing operation height and width refer to the current image; round to nearest, ties to even, as in the Python code. Arrays m and v below are stored posterior mean and standard deviation. Vectors mu and sd are dataset statistics broadcast by channel. At 64 the published alternative works directly on RGB pixels. The codec identity, mode and statistics travel with the model.

~~~text
prepare_record(rgb, class_id, mode):
    side = 512 if mode=="latent" else 64
    while shorter_edge(rgb)>=2*side:
        rgb = box_resize(rgb, floor(height/2), floor(width/2))
    ratio = side/shorter_edge(rgb)
    rgb = bicubic_resize(rgb,round(height*ratio),round(width*ratio))
    top = (height(rgb)-side)//2; left = (width(rgb)-side)//2
    rgb = rgb[:,top:top+side,left:left+side]
    if mode=="rgb": return (rgb, class_id)
    m,v = frozen_vae.encoder_distribution(float32(rgb)/255)
    return ((m,v), class_id)

training_coordinates(record, mode):
    payload,c = record
    if mode=="rgb": return (float32(payload)/127.5 - 1, c)
    m,v = payload
    z = m + v * independent_standard_normal(shape(m))
    mu = [5.81,3.25,0.12,-2.15]; sd = [4.17,4.62,3.71,3.28]
    return ((z-mu) * (0.5/sd), c)

pixels(y, mode):
    if mode=="rgb": return uint8(clip(127.5*y+128,0,255))
    z = y * (sd/0.5) + mu           # same four constants as above
    return uint8(255 * clip(frozen_vae.decoder(z),0,1))
~~~

## How the denoiser carries scale through a block

For a centered input vector with uncorrelated, equally variable entries, $\operatorname{Var}(w^\top x)=\|w\|_2^2\operatorname{Var}(x_1)$. This motivates unit-length **effective** weights per output channel. The stored row instead has root mean square (RMS) near one, so an elementwise optimizer step of a given size has a comparable relative effect across layers. The derivative of ideal $w/\|w\|_2$ sends an incoming gradient $h$ to $(I-\hat w\hat w^\top)h/\|w\|_2$. A tangent step still changes the length: from $(1,0)$ to $(1,\delta)$ the length becomes $\sqrt{1+\delta^2}$. A larger radius makes the same transverse displacement turn the filter by a smaller angle. Normalizing on the forward gradient path and separately overwriting the stored parameter solve different problems.

**Definitions.** Axis set A specifies every axis being reduced; retain singleton axes for broadcasting. The released stabilizer is added to the RMS, outside the square root. MP means magnitude-preserving in expectation. For each Fourier bank independently draw fixed_f from $2\pi\,\mathcal{N}(0,1)$ per channel and fixed_phase uniformly on $[0,2\pi)$. A distinct affine site owns an independent matrix or convolutional kernel W initialized with independent standard Gaussian entries, without bias. Gain g defaults to 1. Roman letters in capitalized layer names below denote separate, persistent parameter sets. Mode is training only for online weights. A trainable scalar gain is not a row subject to projection.

~~~text
unit_rms(x, A):
    r = sqrt(mean(float32(x)^2, axes=A, keep_dimensions=true))
    return x/(r + 0.0001)

affine(W, x, g=1):
    A = all_weight_axes_except_output
    n = product_of_sizes(W,A)                 # fan-in per output
    if mode==training: copy_into(W, stop_gradient(unit_rms(W,A)))
    K = (g / sqrt(n)) * unit_rms(W,A)        # differentiate numerator AND denominator
    K = cast_to_compute_type(K,x)
    if matrix(W): return x @ transpose(K)
    return spatial_convolution(x,K,stride=1,zero_padding=kernel_width//2)

act(x): return (x * sigmoid(x)) / 0.596
fourier(a, fixed_f, fixed_phase):
    return sqrt(2)*cos(outer(a,fixed_f) + fixed_phase)
add(a,b,t): return ((1-t)*a + t*b) / sqrt((1-t)^2+t^2)
cat(a,b,t):
    na,nb = channel_counts(a,b)
    k = sqrt((na+nb)/((1-t)^2+t^2))
    return concatenate_channels(k*(1-t)*a/sqrt(na), k*t*b/sqrt(nb))
~~~

The factors for add and cat follow different conservation goals. Add assumes unit second moments and negligible cross moment. If its two inputs are identical, a half-and-half blend amplifies by $\sqrt{2}$. Cat keeps the expected second moment across channels and lets the next layer receive equal expected energy from each side at $t=0.5$. With one channel on the left and three on the right, the multipliers are $\sqrt{2}$ and $\sqrt{2/3}$; both groups then contribute two units of total squared magnitude. The 0.596 divisor is the RMS of the sigmoid linear unit on a standard normal input. Each Fourier bank draws fixed angular frequencies $2\pi f$ with $f$ standard normal and phases uniform on $[0,2\pi)$. Fixed buffers and the constant input channel introduce no learned bias.

**Inputs.** A block receives x of shape [batch, channels, height, width], one embedding vector per image, an encoder/decoder flag, output width, resampling mode, optional attention and dropout probability p. Each block has its own gains and affine layers. With the release's default filter [1,1], downsampling averages nonoverlapping 2-by-2 squares and upsampling replicates each pixel to a 2-by-2 square. Channels per head d=64 for the published S architecture. Clip per coordinate at the end. The four width entries for S are [192,384,576,768], K=1000 on conditional ImageNet, and three encoder blocks repeat per level. Sites allocate persistent parameters once; repeated loop indices denote separate sites. A decoder skip concatenation happens in the caller.

~~~text
block(x,e,kind,width,resize,attention,p):
    x = down2_average(x) if resize==down else up2_repeat(x) if resize==up else x
    change = channels(x) != width
    if kind==encoder:
        if change: x = affine(Skip1x1,x)
        x = unit_rms(x,channel_axis)                    # one norm per image and pixel
    r = affine(Conv3a,act(x))
    scale = 1 + affine(Cond,e,g=block_gain)             # block_gain starts at zero
    r = act(r * broadcast_over_pixels(scale))
    if mode==training and p>0: r = r * Bernoulli(1-p, shape(r))/(1-p)
    r = affine(Conv3b,r)
    if kind==decoder and change: x = affine(Skip1x1,x)
    x = add(x,r,0.3)
    if attention:
        height,width_px = spatial_shape(x); Npix=height*width_px
        qkv = reshape(affine(QKV1x1,x), [batch,width//d,d,3,Npix])  # published widths divisible by d
        q,k,v = split_three(unit_rms(qkv,axis_of_d))
        o = empty([batch,width//d,d,Npix])
        for each image and head:                        # q,k,v,o below are that head's slices
            for every query pixel i:
                a[i,:] = softmax_over_key_pixels(transpose(q[:,i]) @ k / sqrt(d))
                o[:,i] = sum_over_j(a[i,j]*v[:,j])
        x = add(x,affine(AttnOut1x1,reshape_heads_and_pixels_like(o,x)),0.3)
    return clip(x,-256,256)

network(x,noise_label,c):
    e = affine(NoiseMap,fourier(noise_label,noise_freq,noise_phase))
    if model_has_K_classes: e = add(e, affine(ClassMap,sqrt(K)*one_hot(c,K)),0.5)
    e = act(e)
    x = concatenate_channels(x,ones_like_first_channel(x))
    stack = []
    for level in [0,1,2,3]:                         # 64, 32, 16, 8
        x = affine(Input3x3,x) if level==0 else block(x,e,encoder,channels(x),down,false,p)
        push(stack,x)
        for repeat in [1,2,3]:
            x = block(x,e,encoder,width[level],keep,resolution(x) in {16,8},p)
            push(stack,x)
    for level in [3,2,1,0]:
        if level==3:
            x = block(x,e,decoder,channels(x),keep,true,p)
            x = block(x,e,decoder,channels(x),keep,false,p)
        else: x = block(x,e,decoder,channels(x),up,false,p)
        for repeat in [1,2,3,4]:
            x = cat(x,pop(stack),0.5)
            x = block(x,e,decoder,width[level],keep,resolution(x) in {16,8},p)
    assert stack is empty
    return affine(Out3x3,x,g=output_gain)              # output_gain starts at zero
~~~

For S, the widths are 192, 384, 576 and 768, the noise bank has 192 features, and the embedding has width 768. Each loop invocation corresponds to a distinct layer instance at that site, reused across examples, training iterations and inference calls. The four encoder outputs at a resolution feed four decoder merges in reverse order. The two innermost decoder blocks precede the first pop. In an encoder width change, both branches see the projected, pixel-normalized input. In a decoder width change, its residual branch sees the full concatenation before the main path's projection. Attention normalizes **values as well as queries and keys** across the channels of each head and pixel in the release. [Figure 22](https://arxiv.org/pdf/2312.02696v2#page=25) · [Block and U-Net implementation](https://github.com/NVlabs/edm2/blob/d8299d3c6a037da7e97a3feb013c679d4cde07ba/training/networks_edm2.py#L114-L270)

## Train the network, loss head and averages in the right order

**Inputs.** A batch contains B equally shaped examples after codec conversion. s=0.5 and the noise distribution below are the ImageNet-512 settings. A scalar noise level is drawn independently *per image*. Broadcast noise levels and loss weights across all channels and pixels. The loss head has a separate bank of 128 fixed Fourier features and a trainable one-output affine. Only the head's training call requests u. T is the number of images processed before this batch. Adam maintains first and second moments and a step counter per participating parameter. For Config G at size S, B=2,048, peak=0.0100, ref_batches=70,000 and loss_scale=1. The caller repeatedly passes the returned count and the same live network, optimizer and two averages into the next batch until $T=2^{31}$ images.

~~~text
denoise(x,sigma,c,want_u):
    require sigma>0
    a = sigma^2 + s^2
    h = log(sigma)/4
    F = network(x/sqrt(a),h,c)
    D = (s^2/a)*x + (sigma*s/sqrt(a))*F
    if not want_u: return D
    u = affine(LossMap,fourier(h,loss_freq,loss_phase))
    return D,u

train_batch(records,T,online_averages):
    set model mode to training; clear accumulated gradients
    for each microbatch drawn without replacement from this logical batch:
        y,c = training_coordinates for each record
        sigma = exp(-0.4 + 1.0*independent_standard_normal_per_image())
        x = y + sigma*independent_standard_normal(shape(y))
        D,u = denoise(x,sigma,c,true)
        lam = (sigma^2+s^2)/(sigma*s)^2
        err = lam*exp(-u)*(D-y)^2 + u
        accumulate_gradient(sum_over_all_entries(err)*loss_scale/B)
    # Formula above is the global-batch equivalent of per-rank sums and rank averaging.
    lr = peak*min(T/10000000,1)/sqrt(max(T/(B*ref_batches),1))
    replace each nonfinite gradient entry by zero             # release default
    Adam_update_all_trainable_parameters(lr,betas=(0.9,0.99),epsilon=1e-8)
    T_next = T+B
    update_averages(online_averages,live_parameters,T_next,B) # next section
    return T_next,online_averages
~~~

The original loop **sums** over image coordinates and takes the mean over examples. The log-variance term is broadcast, so each coordinate contributes one copy. Dividing only the squared-error term by pixel count changes the optimum for $u$. For fixed $\sigma$ and fixed denoiser the per-coordinate population optimum is $u^*(\sigma)=\log(\lambda(\sigma)\,\mathbb E[\mathrm{mean}_{C,H,W}(D-y)^2\mid\sigma])$. It adjusts gradient strength across noise levels as their errors fall at different speeds. It need not equal a calibrated posterior uncertainty. This head is trained jointly without detaching its output from its own loss, and sampling never calls it. The authors tried removing the static $\lambda$ and observed little difference once the head could adapt; retaining it gives a useful scale at initialization. [Equations 13–28](https://arxiv.org/pdf/2312.02696v2#page=21) · [Loss, schedule and optimizer caller](https://github.com/NVlabs/edm2/blob/d8299d3c6a037da7e97a3feb013c679d4cde07ba/training/training_loop.py#L28-L272)

**First update.** At $\sigma=s=0.5$ the learned residual initially vanishes, so $D=x/2$. The sentence after Equation 104 says $D=x$; Equation 4 and the released preconditioner give $D=c_{\mathrm{skip}}x$. Loss gradients can reach the output gain and the independent loss-head weights immediately. With the output gain at zero the denoising loss sends zero gradient to the backbone and its conditioning gains. With the released warmup, the first optimizer call uses rate **zero**. The optimizer moments can change and the training forward can project stored weights even though the gradient step does not displace a parameter. At the first positive-rate update the output gain and loss head can move; subsequent batches can train upstream layers once the gain becomes nonzero. The conditioning projections behind each zero block gain also wait for their gain to open. These are possibilities; a particular minibatch can yield zero gradient.

The historical S run used peak 0.0100, 70,000 reference batches, 10 million warmup images, total batch 2,048 and loss scaling 1. Increasing the raw initial weight magnitude in D motivated a much larger numerical learning rate. The G peak is a poor starting prescription for unnormalized pretrained weights. The release keeps online master weights in float32 and normally runs convolutions on a GPU in float16. The no-gradient projection occurs on each executed training forward, hence once per microbatch at each participating site. With positive epsilon repeated projections differ slightly. For the ideal scale-free Jacobian a wholly radial upstream gradient is removed. The stabilizer leaves a small radial component, especially near a zero row. A port using activation recomputation can project once per original forward and reuse that projected input for its backward replay, with the differentiable normalization still connected to the parameter; this is a deliberate alternative. For frozen evaluation weights disable training mutation and dropout while preserving normalization on use. Resume a historical run with live weights, optimizer, both averages, processed count and matching loader/seed configuration. A standalone averaged snapshot cannot restore Adam's trajectory.

A portable fail-stop alternative is to take an intact checkpoint before an attempted update, check forward outputs, gradients, updated parameters, Adam moments and both updated averages for finiteness, and publish the new state only together. On failure restore the last intact state, including pre-forward parameters, counts and random state if replay is required. The release instead zeroes individual nonfinite gradient entries and steps. Even with a zero gradient entry Adam's retained momentum may move its parameter. [Appendix D.2](https://arxiv.org/pdf/2312.02696v2#page=35)

## Recover a chosen weight average after training

A running average smooths the noisy path taken by the optimizer. A fixed exponential decay has a time scale in updates; a long half-life can leave weight on random initialization. EDM2 uses a power law on elapsed time. For endpoint $T>0$ and exponent $\gamma>0$ its normalized response is

$$
p_{T,\gamma}(t)=\frac{\gamma+1}{T}\left(\frac{t}{T}\right)^\gamma,\qquad 0\leq t\leq T,
$$

and zero elsewhere. Its standard deviation divided by $T$ is $r=\sqrt{\gamma+1}/[(\gamma+2)\sqrt{\gamma+3}]$. Thus “5% EMA” is a width relative to elapsed training, not a retention factor of 0.95. EMA abbreviates exponential moving average; the paper uses the familiar name even though this particular kernel is a power function. The integral over each new training interval gives the exact update for a trajectory held at its new parameter value throughout that interval. [Sections 3.1–3.2 and Appendix C](https://arxiv.org/pdf/2312.02696v2#page=32)

**State.** The live trajectory has one consistent architecture, parameter naming/order, class and latent mapping, and fixed buffers. T is in images. Maintain one float32 parameter average per requested source width, initialized as a deep copy of the live network. Gradients and optimizer moments belong only to the live model. In these procedures r is a fraction strictly between zero and $1/\sqrt{12}$. Returned archives retain their training-run ID and endpoint.

~~~text
exponent(r):
    require 0 < r < 1/sqrt(12)
    z = 1/r^2
    return unique_positive_real_root_of_cubic(1,7,16-z,12-z)  # descending powers

update_averages(averages,live,T_next,B):
    for r,avg in averages:                              # release: r = .05 and .10
        beta = ((T_next-B)/T_next)^(exponent(r)+1)
        for each parameter name k: avg[k] = beta*avg[k] + (1-beta)*live[k]
    if T_next is a snapshot boundary:
        for r,avg in averages:
            save_fp16_eval_copy(avg, buffers=copied_from_live, codec, run_id, T_next,r)
    return averages
~~~

The source exponents are approximately 16.97 and 6.94. With $\gamma=1$, equal batch sizes and two successive scalar weights 2 and 6, the first update assigns 2 and the second retains $1/4$ of it, giving 5. Averaging before the optimizer step would shift the entire trajectory by one update.

For reconstruction, each saved checkpoint is an integral of the **same** parameter trajectory against its known response. A linear combination of the checkpoints integrates the trajectory against the same combination of responses. Fit the desired temporal shape once, then apply those coefficients to every parameter. The unrestricted least-squares solution minimizes the squared difference between kernels without inspecting images. The release then rescales that solution to sum to one. This preserves a constant parameter trajectory. Unless the unrestricted coefficients already sum to one, the rescaling can lose least-squares optimality and generally differs from solving a sum-one *constrained* least-squares problem. For endpoints $T_a\leq T_b$, the overlap integral is

$$
\langle p_a,p_b\rangle =
\frac{(\gamma_a+1)(\gamma_b+1)}{(\gamma_a+\gamma_b+1)T_b}
\left(\frac{T_a}{T_b}\right)^{\gamma_b}.
$$

Using endpoint ratios prevents an otherwise avoidable overflow. Fitting the response can be approximate even with perfect arithmetic. Figure 4's steep empirical decay in profile error with more snapshots is not a universal bound on parameter or image error.

**Inputs.** A list of (path, run, T, r) entries for a single training trajectory and a target endpoint and width. A valid target time in the released caller must match a stored time; default to the latest. Include both source widths when available. Every snapshot contains complete named parameters, the fixed architecture/buffers and codec description. The float16 archive format rounds the stored values, including floating buffers. Perform the weighted sum in float32 even when individual files were written in float16. Archive times in rounded names are decoded using the release's multiple-of-1024 convention; use exact image counts in a new format.

~~~text
inner((Ta,ga),(Tb,gb)):
    if Ta>Tb: return inner((Tb,gb),(Ta,ga))
    return ((ga+1)*(gb+1)/((ga+gb+1)*Tb)) * (Ta/Tb)^gb

reconstruct(entries,target_time,target_width):
    require entries all describe one run and compatible parameter coordinates
    I = entries with 0 < T <= target_time, sorted by (T,r)
    require I nonempty and at least one T equals target_time
    require distinct (T,r) pairs in I
    P = [(i.T,exponent(i.r)) for i in I]; goal=(target_time,exponent(target_width))
    A[i,j]=inner(P[i],P[j]); b[i]=inner(P[i],goal)      # all entries in float64
    v=linear_solve(A,b)
    require solvable, finite v and finite nonzero sum(v)
    v=v/sum(v)                                          # released convention
    out = float32 network clone from first included snapshot, parameters zeroed
    for i in order of I:
        snap=read(I[i].path)
        require matching parameter names/shapes, finite tensors and compatible codec
        for k in out.parameter_names: out[k] += v[i]*float32(snap[k])
        out.buffers = copy(snap.buffers)                # final copy from latest input
    require all output parameters finite before AND after conversion to float16
    bundle = frozen_eval_bundle(out_as_float16,codec_from_first_snapshot,target_time,target_width)
    return bundle,v,P                                   # coefficients and ordered (time,exponent) pairs
~~~

The coefficients may be negative. Clamping them to a probability simplex changes the solution. Appendix C solves the normal equations; the public code additionally divides each coefficient column by its sum. The pseudocode adds explicit validation to the release. Inspect the fit residual $v^\top A v-2v^\top b+\langle p_*,p_*\rangle$ for an unfamiliar spacing or width. Negative values close to zero can come from rounding. A singular system with duplicate inputs requires removing the duplicate or changing the basis. A single final EMA can reproduce itself but cannot identify all earlier weights. As a hand check, choose two independent kernels and target the first one at their shared endpoint. The right-hand side is column one of $A$, giving $(1,0)$, hence the first parameter tensor and the copied final buffers. For a nontrivial fit take $T=1$ for both inputs, exponents 1 and 2, target exponent 3. The Gram matrix has entries $4/3,3/2,9/5$ (upper triangle) and the right side is $(8/5,2)$. The unrestricted solution is $(-4/5,16/9)$, whose sum is $44/45$. The released unit-sum coefficients are $(-9/11,20/11)$. If a stored scalar output gain is 1 and 2 respectively, the synthesized gain is $31/11$. A unit raw output feature scaled by that gain contributes $c_{\mathrm{out}}31/11$ to the denoised value. Blending model *predictions* instead would usually differ because other reconstructed weights lie inside nonlinear layers. Linear averaging can also shrink a filter row, but evaluation normalizes that row on use. One trained run keeps its fixed Fourier buffers consistent between copies. Mixing networks from independent runs violates that premise. [Parameter and buffer reconstruction](https://github.com/NVlabs/edm2/blob/d8299d3c6a037da7e97a3feb013c679d4cde07ba/reconstruct_phema.py#L75-L161)

## Generate and evaluate an image

**Inputs.** Use a frozen conditional bundle with the selected width, a seed per requested image, a matching class per seed, and optionally a separately trained unconditional guide with its own selected weights. Instantiate denoise with the bundle's own parameters, fixed Fourier buffers and eval mode. Pixel and latent models use their matching codec. At 512 the standard normal per seed has shape [4,64,64]. For RGB-64 use [3,64,64]. Pair each output with its original seed and label.

~~~text
guided(bundle,guide,w,x,t,c):
    primary = bundle.denoise(x,t,c,false)
    if w==1: return primary
    require guide supplied with compatible noisy coordinates and class mapping as applicable
    reference = guide.denoise(x,t,no_label,false)
    return reference + w*(primary-reference)

generate(bundle,guide,requests,N=32,w=1):
    require N>=2; sigma_hi=80; sigma_lo=0.002; rho=7
    for i=0..N-1:
        a=i/(N-1)
        times[i]=((1-a)*sigma_hi^(1/rho) + a*sigma_lo^(1/rho))^rho
    times[N]=0
    for id,seed,c in requests:
        x = times[0]*seeded_standard_normal(seed,model_shape)
        for i=0..N-1:
            t=times[i]; next=times[i+1]; dt=next-t
            d1=(x-guided(bundle,guide,w,x,t,c))/t
            trial=x+dt*d1
            if next>0:
                d2=(trial-guided(bundle,guide,w,trial,next,c))/next
                x=x+(dt/2)*(d1+d2)
            else: x=trial
        emit id,seed,c,pixels(x,bundle.codec_mode)

use_archive(entries,requests,T,r):
    main,_,_=reconstruct(entries,T,r)
    return generate(main,no_guide,requests,N=32,w=1)
~~~

An explicitly requested class overrides the original generator’s class draw. The final Euler step ends at zero noise but never evaluates a network there. For two positive times and a constant denoiser returning $a$, the final step maps any current $x$ to $a$, which the matching codec then decodes. The published 32 steps require 63 calls to the possibly guided denoising function. Each guided call evaluates both models, so the total is 63 primary and 63 smaller guide passes before one VAE decode. The historical score does not use stochastic churn. At guidance 1 the unconditional model incurs no work. The March release calls the guide without labels; later autoguidance feeds the same class to a smaller, less-trained conditional denoiser. Its ImageNet-512 FID of 1.25 belongs to that later method. [Original sampler and presets](https://github.com/NVlabs/edm2/blob/d8299d3c6a037da7e97a3feb013c679d4cde07ba/generate_images.py) · [Subsequent study, Section 5](https://arxiv.org/html/2406.02507v3#S5)

To reproduce a published metric, each seed supplies both its standard normal tensor and, for a conditional evaluation, a uniform random class as the next draw from that seed’s generator. A convenient implementation precomputes the (seed, class) requests with that draw order and lets generate recreate the Gaussian tensor from the seed. The March training-image reference uses the same RGB crop as preparation, before compression. The following evaluation also works with supplied paired requests and held-out reference images for a new task.

**Inputs.** Choose one fixed extractor and its official image preprocessing for both real and generated images. The author release uses Inception-v3 features (2,048 dimensions) for FID and DINOv2 ViT-L/14 features (1,024) for the alternative distance. Supply the frozen bundle, matching optional guide, weight, and actual list of requests. Nimg is the count of generated images per estimate. The real statistics can be cached under the dataset, crop, resolution and extractor identity.

~~~text
moments(images,extractor):
    features = extractor(images)                         # one row per decoded RGB image
    n = number_of_rows(features); require n>=2
    mu = sum_rows(float64(features))/n
    cov = transpose(features-mu) @ (features-mu)/(n-1)
    return mu,cov

feature_distance(images,real_stats,extractor):
    a,A = moments(images,extractor); b,B = real_stats
    S = principal_matrix_square_root(A @ B)
    return real_part(sum((a-b)^2) + trace(A+B-2*S))

paper_evaluate(bundle,guide,w,extractor,real_RGB,seed_groups):
    scores=[]; real_stats=moments(real_RGB,extractor)
    repeats=3 if extractor is Inception_v3 else 1         # DINOv2 in Appendix A.5
    require repeats groups, 50000 independent seeds per group
    for group in seed_groups:
        requests=[]
        for seed in group:
            rng=generator(seed); draw_normal(rng,bundle.model_shape)  # advance same stream
            c=uniform_integer(rng,0,K-1) if conditional else no_label
            append(requests,(seed,seed,c))
        images=generate(bundle,guide,requests,N=32,w=w)
        scores.append(feature_distance(decoded_pixels(images),real_stats,extractor))
    return min(scores)                                   # single value for DINOv2
~~~

Stream row sums and cross-products to compute the same covariance without holding all features in memory. The crop and RGB decoder, representation used by the feature extractor, sample count and choice of repeats all affect comparison. [Author metrics and accumulation](https://github.com/NVlabs/edm2/blob/d8299d3c6a037da7e97a3feb013c679d4cde07ba/calculate_metrics.py#L171-L200)

**Choosing a model costs sampling compute.** In Table 6, S used 5.3 days on 32 A100 GPUs, 0.66 zettaflops of training and 2.2 MWh. Unguided synthesis cost 7.70 teraflops per decoded image and attained 2.56 with width 0.130. Its guided result used strength 1.4, width 0.025 for both networks, cost 10.57 teraflops and attained 2.23. XXL used 939.5 million images, 10% dropout, peak rate 0.0065, 9.1 days and 1.56 zettaflops for the primary. Its scores were 1.91 at width 0.070 without guidance and 1.81 at strength 1.2 and width 0.015 with an XS guide. Evaluation runs used eight A100s. Larger models changed width, training length, rate and sometimes dropout. Figure 12 isolates the latter more closely: the XXL run without dropout began to overfit after about 537 million presentations; enabling 10% delayed that deterioration. [Appendix A.2 and Table 6](https://arxiv.org/pdf/2312.02696v2#page=35)

**Which metric, which guide?** Appendix A.5 computed the DINOv2 feature distance once per 50,000 uniformly class-sampled generated images against all 1,281,167 real images. Figure 14 and Table 6 give S a different optimum under this feature distance (68.64 unguided at width 0.190; 52.32 guided at strength 1.9, width 0.085). Table 4 fixes the XXL primary training run and guidance strength 1.2. It uses width 0.015 for both networks with XS, S and M guides, and 0.020 for both with L, XL and XXL guides. The change from XS to S holds this width fixed; the change from XS to XXL includes different averaged primary and guide parameters. The XS guide yields FID 1.81 at 38.9 teraflops per image versus 1.80 at 42.5 for an S guide and 1.85 at 70.8 for XXL. Repeating each sampling evaluation addresses metric noise near such small differences. The paper also demonstrates the architecture in RGB space: S scores 1.58 and L and XL score 1.33 on ImageNet-64 with the deterministic solver. Its different noise distribution has log mean $-0.8$ and standard deviation $1.6$. Table 3 puts prior stochastic evaluations in their own column. The selected image montage and the class-specific uncurated examples illustrate appearance without quantifying coverage. [Tables 3–5](https://arxiv.org/pdf/2312.02696v2#page=12)

**What an archive costs.** With $P$ parameters and two source widths, the running averages add roughly $8P$ bytes in float32; two float16 snapshots occupy roughly $4P$ bytes per saved time, before buffers and metadata. This is separate from the live weights, gradients, Adam moments, activations and resume checkpoints. For $M$ input models and $J$ target widths at the same endpoint, the dense Gram solve costs roughly $O(M^3+M^2J)$ and the blends $O(MJP)$. Stream the snapshots and batch the target networks to fit memory. Each target then costs a normal model's inference time plus evaluation samples, and needs no retraining. In the paper the two profiles were stored every $8\times2^{20}$ images, costing 118–635 GB per run. The March README described public archives sampled every $64\times2^{20}$ images (15–79 GB); the December README describes every $32\times2^{20}$ (30–159 GB). Appendix C.5 reports close reconstruction for widths 0.015–0.250 at the paper's spacing. That claim does not determine the accuracy of a narrower target on a sparse custom archive. [March archive description](https://github.com/NVlabs/edm2/blob/d8299d3c6a037da7e97a3feb013c679d4cde07ba/README.md#post-hoc-ema-reconstruction) · [December archive description](https://github.com/NVlabs/edm2/blob/4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc/README.md#post-hoc-ema-reconstruction)

## Adapt a pretrained model without losing its initial output

**Proposed transfer.** Suppose a team owns a pretrained unconditional EDM2 image denoiser and newly labeled images in the same codec space. It wants class control under a limited training budget. Replacing every convolution and conditioning pathway of a pretrained conventional U-Net would change row lengths, biases, normalization and residual mixing at once. Even copying the tensors by shape would generally change its output. A smaller experiment preserves the existing EDM2 unconditional function and trains a class-dependent residual from its final spatial features. The frozen unconditional model can also serve as a reference at inference. This proposal has no published score in the EDM2 paper.

**Inputs.** The host exposes the last decoder feature H before its output layer as well as its raw residual F0. Keep the entire host and its fixed buffers in eval mode. Give the new model a K-by-C trainable embedding E and a C_out-by-C trainable one-pixel convolution V. Initialize rows independently with standard normals, scale V by $1/\sqrt C$ at construction, set scalar g to zero, and use ordinary trainable tensors for this adapter. Both old and new models see identical scaled x and h. No class ID is replaced by an arbitrary default.

~~~text
adapt_denoise(x,sigma,c):
    a=s^2+sigma^2; h=log(sigma)/4
    F0,H = frozen_host.network_returning_final_feature(x/sqrt(a),h,no_label)
    if c is absent: residual = F0
    else:
        q = stop_gradient(H)*broadcast_over_pixels(E[c])
        correction = conv1x1_without_bias(q,V)
        residual = F0 + g*correction
    return (s^2/a)*x + sigma*s/sqrt(a)*residual

fit_adapter(batch,T,adapter,optimizer,averages):
    form y,c,sigma,x as in train_batch; require known c for each training image
    D = adapt_denoise(x,sigma,c)
    L = mean_over_examples(sum_over_coordinates((sigma^2+s^2)/(sigma*s)^2*(D-y)^2))
    differentiate L with respect to E,V,g; use a fresh gradient accumulator per batch
    k = T/B; lr = peak * min(k/500,1) / sqrt(max(k/5000,1))  # proposed retune
    optimizer.Adam_step([E,V,g],lr=lr,betas=(0.9,0.99),epsilon=1e-8)
    averages = update_averages(averages,[E,V,g],T+B,B)     # snapshot includes host ID/codec
    return T+B,adapter,optimizer,averages
sample_adapter(adapter_entries,T,r,host,requests,w):
    selected,_,_ = reconstruct(adapter_entries,T,r)        # reconstruct E,V,g only
    require selected.host_id==identity(host) and selected.codec==host.codec
    primary = attach selected E,V,g and host to adapt_denoise; retain host codec and shape
    # Sampling requests want_u=false; the adapter returns its denoised output directly.
    return generate(primary,host if w!=1 else no_guide,requests,N=32,w=w)
~~~

Initially $g=0$ preserves the host exactly with or without class labels, including its original output gain, normalization and direct skip. On the first positive-rate step $g$ can move because the random class embeddings and projection already produce distinct, generally nonzero corrections. $E$ and $V$ receive zero loss gradient until $g$ moves. Initializing $V$ to zero as well would prevent both $g$ and $V$ from opening. With a missing class the path remains the frozen unconditional output even after training. The proposal discards the pretrained uncertainty head from its training objective ($u=0$); it does not update a shared normalization statistic. Store and average only adapter parameters, keyed to the immutable host and codec. The adapter archive stores its three parameter arrays with host identity and codec metadata. Reconstruct those named tensors using the same profile solver, then attach them before binding the inference caller. For the adapter, snapshot initialization clones only its three arrays. Channel statistics and Fourier buffers remain in the shared host. A new independently drawn host or a changed codec breaks that mapping.

**Trial budget and selection.** First compare host and converted model at identical inputs and seeds to check immediate preservation. For a budgeted engineering trial, run three configurations for 20,000 updates each, with the same labels, examples, effective batch and trainable parameter groups. Arm one uses the host’s recorded schedule from a fresh clock. Arms two and three use fresh Adam moments, the same noise distribution, 500-update linear warmup, decay after 5,000 updates and peak rates $10^{-4}$ and $10^{-3}$. These are proposed starts for ordinary adapter weights. The held-out budget per configuration is the same: one endpoint, the same two predeclared averaging widths (for example 0.05 and 0.10), guidance 1, one equally sized set of paired validation seeds per width. The frozen host is a fourth, zero-training control. Report all three arms, not just the winner from the two retuned trials. Use a separate final seed set once for the selected width and model. Shrink the peak or extend warmup in a subsequent budget if the adapter’s output perturbations explode across noise bands. A persistently zero gain calls for a gradient-path check before spending another trial.

**Inputs.** For a proposed class-control evaluation, use K≥2 classes with a trusted fixed classifier that was developed separately from the adapter. Validate its mapping and per-class recall on held-out, truly labeled real images in the target domain. If it cannot discriminate the relevant classes, use blinded human labels with the same class definitions or leave class control unresolved. Construct the same number of held-out requests per intended class. Here classify means the fixed assessor’s top-scoring class, using a fixed class order to break ties. Label shifts below are negative controls, never training labels.

~~~text
class_control(primary,host,balanced_requests,real_stats):
    # Each request is (id,seed,intended_class); same seeds in both generations.
    shifted = [(id,seed,(c+1) mod K) for id,seed,c in balanced_requests]
    for main in [primary,host]:
        for requested in [balanced_requests,shifted]:
            output=generate(main,no_guide,requested,N=32,w=1)
            pred[id]=classify(image) for each (id,seed,label,image) in output
            for c=0..K-1:
                ids=[id for (id,seed,intended) in balanced_requests if intended==c]
                recall[c]=count(pred[id]==c for id in ids)/length(ids)
            record main,requested,mean(recall),recall,feature_distance(decoded_pixels(output),real_stats,Inception_v3)
    return the four paired results
~~~

Always score against the **original intended class**, including on shifted requests. A model that ignores labels gives the same images and scores on both requests at a given seed; a systematic class permutation appears in per-class outcomes or a confusion table. Select using a predeclared minimum class-control gain over both its shifted-label score and the frozen host, with a maximum allowed degradation in held-out FID and a per-class recall floor. If no model meets these criteria, keep the host or report that the requested control was not achieved. Inspect failures by class, since aggregate FID alone cannot reveal a label swap. An earlier spatial adapter is a follow-up if the classes are distinguishable but the last-layer features appear insufficient. Count the frozen host forward, the adapter forward/backward, snapshots and validation images. The host features require no backward pass. Failure at this budget leaves both representation and optimization as possible limits.

**Archive-only transfer.** Any single training trajectory with compatible parameters can support this averaging experiment, even for a classifier that has no diffusion sampler. Its consumer loads the reconstructed parameters and runs the original inference rule; tune width on the classifier's held-out metric. Batch-normalization running statistics introduce a new dependency: copying the last buffers may mismatch synthesized weights. Recompute those statistics on permitted training inputs with weights frozen, or reject the transfer if a trustworthy recalibration set is unavailable. Rank order and timing of independent training runs do not create a shared trajectory. Averaging separately trained class heads with permuted labels can even swap the meaning of an output coordinate.

## Limits and a lower-storage experiment

The learned-layer variance argument assumes modest correlations. Highly correlated channels, different marginal scales and attention with a few dominant locations can invalidate its prediction. Per-pixel normalization on the encoder path can also remove a scale that carries physical information. For a task requiring absolute intensity, retain a calibrated intensity input or bypass and measure errors stratified by intensity. A latent codec that destroys the target detail cannot recover that detail through better weight scaling or longer averaging. Neither ImageNet experiment demonstrates accurate physical reconstruction or transfer to text-conditioned transformers.

**A proposed storage test.** Before reducing snapshot frequency in a new training run, use an existing dense archive from one trajectory. Withhold whole saved times, keeping the desired endpoint available for the release-style solver. Compare dense versus sparse reconstruction of new widths, and use a direct target-width average as a separate reference when selecting a spacing in the proposed pilot. An exact match to an input width at its own retained endpoint mostly verifies bookkeeping.

**Inputs.** The proposed pilot uses files from one run, a shared endpoint T and at least one *off-basis* target width. With source widths 0.05 and 0.10, for example, track an additional direct 0.13 online average and keep every snapshot from that series outside both bases. Predeclare a maximum relative kernel error Ktol and a maximum tolerated increase Ftol in held-out FID. Supply the same class-balanced (ID, seed, class) requests, Inception-v3 preprocessing and held-out real statistics for all models. If a direct target average is unavailable, the score comparison against the dense archive tests relative agreement only; leave absolute adequacy unresolved.

~~~text
test_spacing(archive,T,target_widths,requests,real_stats,Ktol,Ftol):
    require target_widths nonempty; dense = ordinary basis profiles through T
    times = sorted distinct positive timestamps of dense; require T in times
    sparse = entries in dense at times[1::2] or at T       # zero-based, keep both widths
    sparse_ok=true
    for r in target_widths:
        require r absent from ordinary source widths
        direct=load_separate_online_average(T,r)           # pilot; never enters dense or sparse
        ref_images=generate(direct,no_guide,requests,N=32,w=1)
        ref_FID=feature_distance(decoded_pixels(ref_images),real_stats,Inception_v3)
        for name,basis in [("dense",dense),("sparse",sparse)]:
            model,v,P=reconstruct(basis,T,r)
            target=(T,exponent(r)); a=inner(target,target)
            cross[i]=2*v[i]*inner(P[i],target)
            gram[i,j]=v[i]*v[j]*inner(P[i],P[j])
            sq=a-sum(cross)+sum(gram)                      # final, normalized coefficients
            m=length(v); u=machine_epsilon(float64); n=m*m+m+2
            require n*u < 0.1
            tol=10*n*u/(1-n*u)*(abs(a)+sum(abs(cross))+sum(abs(gram)))
            if nonfinite(sq) or nonfinite(tol) or sq < -tol: return invalid_fit
            relative=sqrt(max(0,sq)/a)
            images=generate(model,no_guide,requests,N=32,w=1)
            score[name]=feature_distance(decoded_pixels(images),real_stats,Inception_v3)
            require finite scores and real_stats matching extractor and domain
            ok[name]=(relative <= Ktol and score[name]-ref_FID <= Ftol)
        if not ok["dense"]: return neither_spacing_qualified
        sparse_ok = sparse_ok and ok["sparse"] and score["sparse"]-score["dense"] <= Ftol
    return sparse_spacing if sparse_ok else dense_spacing
~~~

Dropping half the saved times roughly halves snapshot storage and reading work per target for a long run; online averaging cost is identical. A very short target width can concentrate weight into the final interval that the sparse archive cannot resolve. A small kernel residual alone supplies no task-level error bound when the parameters change rapidly. Using matched seeds reduces sampling noise in the comparison; confirm the chosen spacing and width on fresh samples. Per-tensor width optimization adds many selection choices. Figure 5b gives a reason to investigate selected B-like tensors, but little reason to start there in G. Changing one global archive setting first also costs fewer image evaluations.

## Review and use limits

The examples are hand calculations and original pseudocode. No checkpoint, training run, sample generation or proposed transfer was executed for this study.
