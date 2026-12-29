# Density estimation using Real NVP

Laurent Dinh, Jascha Sohl-Dickstein and Samy Bengio, International Conference on Learning Representations, 2017. Real-valued non-volume preserving (Real NVP) transformations let a model give a continuous observation a density and generate a sample using the same weights. One set of coordinates determines how to stretch and shift the others. The unchanged coordinates make both the inverse and the volume change inexpensive. Alternating which coordinates can change gives the complete model more freedom. The paper reports 3.49 bits per dimension on the CIFAR-10 test images, compared with 3.00 for PixelRNN. Its practical distinction is that sampling does not have to generate one pixel after another. For integer-valued images the reported score estimates a bound involving pixel bins. [Paper, §§3–4, Table 1](https://arxiv.org/pdf/1605.08803v3#page=3)

## What changed and what the figures show

The earlier Non-linear Independent Components Estimation (NICE) model trained a bijection, a map that has one inverse for every output. It alternated additive coupling layers and applied a learned diagonal scaling at the end. Every addition had determinant one. The final scale could differ by coordinate but stayed the same across examples. NICE already described a possible affine coupling law. Real NVP developed this option into a convolutional image model. A learned scale can now depend on each example at each layer. Coupling, composition, change of variables and the idea of an affine law predate this paper. A related classifier, the Reversible Residual Network, uses additive coupling to reconstruct training activations for backpropagation. Its supervised loss has no density or log-determinant term. [NICE, §§3.2–3.3](https://arxiv.org/pdf/1410.8516v6#page=4) · [Real NVP, §§3.2–3.7](https://arxiv.org/pdf/1605.08803v3#page=4) · [Reversible Residual Network study](revnet-2017-reversible-residual-networks.md)

Figure 1 shows data on the left and latent coordinates on the right. Its upper arrow follows examples into a roughly round cloud. Its lower arrow takes fresh Gaussian draws back to the curved band. The deformed grid illustrates a change in local area. Figure 2 shows where the inverse gets its scale and shift. Both branches can read the unchanged coordinates again, so neither neural network needs an inverse. In Figure 3, four sites in a two-by-two neighborhood become four channels at one spatial site. The new half-channel partition cuts across the previous checkerboard coloring. Figure 4a switches which branch changes, while Figure 4b routes part of an intermediate tensor directly into the latent output. Exiting that path early saves later work and preserves its values for decoding. [Figures 1–4](https://arxiv.org/pdf/1605.08803v3#page=2)

## One layer and its density

Write $A$ for the coordinates that remain visible and $B$ for those to update. The scale $s$ and shift $t$ are functions of $x_A$ alone. In the paper's convention,

$$
y_A=x_A,\qquad y_B=x_B\odot\exp s(x_A)+t(x_A),\qquad
x_B=(y_B-t(y_A))\odot\exp[-s(y_A)].
$$

In the order $(A,B)$, the Jacobian, the matrix of output derivatives with respect to input coordinates, has an identity upper-left block, a zero upper-right block and diagonal entries $\exp(s)$ in its lower-right block. The lower-left block can be dense. It drops out of the determinant. An example therefore contributes $\sum_{i\in B}s_i$ to the log absolute determinant. Reordering coordinates to expose that structure has no effect on the absolute determinant. With multiple layers, add their contributions at the intermediate inputs they actually receive. For $z=f(x)$, the resulting log density is $\log p_Z(z)+\log|\det Df(x)|$. [Equations 2–12](https://arxiv.org/pdf/1605.08803v3#page=3)

The first author's public TensorFlow release uses $(x_B+u)\odot\exp(s)$ and inverts it with $y_B\odot\exp(-s)-u$. Thus a release checkpoint's effective paper shift is $t=u\odot\exp(s)$. Equal raw shift tensors produce different results. For $x_B=3$, scale factor 2 and raw shift 1, the paper gives 7 and the release gives 8. Both log determinants are $\log 2$. The public code also adds an output normalization on the changed coordinates. The following portable implementation uses the paper's affine order and explicitly fixed normalization state. It uses its own conditioner and packing convention. [First-author code, masked coupling](https://github.com/tensorflow/models/blob/e871d29598d538eb32dec3dc20f534ff833300b9/real_nvp/real_nvp_multiscale_dataset.py#L293-L380) · [Channel coupling](https://github.com/tensorflow/models/blob/e871d29598d538eb32dec3dc20f534ff833300b9/real_nvp/real_nvp_multiscale_dataset.py#L479-L560)

~~~text
# Tensors use [batch,height,width,channels]; E sums only height, width and channels.
# Layer L owns its kernels, mode (checker or channel), parity 0 or 1, and scale gain g.
# Fixed output offset mu[c] and positive divisor d[c] default to 0 and 1.
# Every conv includes a bias, same spatial padding and stride one. No dropout or batch moments.
# A nonempty batch and a nonempty changed and visible partition are required.
# All indices start at zero. Broadcast one mask to every row of the batch.
couple(v, L, inverse):
    C = channels(v)
    if L.mode == checker:
        M[i,j,c] = ((i+j) mod 2 == 1) XOR (L.parity == 1)
    else:
        require C is even
        M[i,j,c] = (c < C/2) XOR (L.parity == 1)
    require any(M) and any(not M)
    visible = where(M, v, 0)
    h = conv3x3(concat_channels(visible, broadcast_like(M, v)), L.stem)
    for U,V in L.residual_kernels:
        h = h + conv3x3(relu(conv3x3(relu(h), U)), V)
    h = relu(h)
    s = L.g * tanh(conv1x1(h, L.scale_head))
    t = conv1x1(h, L.shift_head)       # each head returns C channels
    require finite(v,L.mu,L.d) and all(L.d>0)
    idx = [(i,j,c) in row-major event order where M[i,j,c] is false]
    V,S,T = gather_event(v,idx), gather_event(s,idx), gather_event(t,idx)   # each [N,len(idx)]
    offset = [L.mu[c] for (i,j,c) in idx]; d = [L.d[c] for (i,j,c) in idx]
    require finite(S,T) and finite_positive(exp(S),exp(-S))
    if inverse:
        changed = ((V*d + offset) - T) * exp(-S)
        J = -sum(S-log(d),axis=1)
    else:
        changed = (V*exp(S) + T - offset)/d
        J = sum(S-log(d),axis=1)
    out = scatter_event(copy(v),idx,changed)     # restore positions in each original example
    require finite(out,J)
    return out,J                                # one determinant per row
~~~

A scalar gain times a hyperbolic tangent constrains the log scale at any given parameter setting. A trainable gain can grow. The release initializes the checkerboard gain to zero and the channel coupling gain to one. The translation has its own output. The release uses weight normalization, rectification, skip connections and normalization inside the conditioner. No Jacobian term is due for these *internal* operations because the transformed branch still has a diagonal derivative with the visible coordinates held fixed. The simple conditioner above omits these refinements. For a fresh portable fit, use independent variance-scaled random hidden kernels, zero biases, both output kernels initially zero, and gain one. This starts the flow at the identity when output normalization is also the identity. The output kernels can learn before hidden kernels receive any likelihood gradient through them. [Paper, §§3.3, 3.7, 4.1](https://arxiv.org/pdf/1605.08803v3#page=7) · [Release residual network](https://github.com/tensorflow/models/blob/e871d29598d538eb32dec3dc20f534ff833300b9/real_nvp/real_nvp_multiscale_dataset.py#L129-L238)

Normalization *on* the flow path has its own inverse and volume change. For fixed $d_c=\sqrt{v_c+\epsilon}$ each changed site subtracts $\log d_c$ in the forward direction. A channel scalar used at four changed sites counts four times. To reconstruct a checkpoint, use the same site statistics, gains, masks and operation order in both directions. Appendix E averages previous statistics with the current minibatch and differentiates through the current contribution. The pinned release defaults to current batch and spatial moments during training, stores a moving mean and variance for evaluation, and initializes these to zero and one. Its default lag is zero. Current-batch statistics inside a conditioner couple examples. Normalizing changed outputs by their *own current* batch moments additionally breaks the fixed-affine determinant argument. For instance, a common offset added to an entire normalized channel disappears when its current mean is subtracted. The reported training surrogate need not be the per-example log density of the frozen evaluation model. Detaching a current statistic would change the gradient without making the mapping independent of the other observations. [Paper, Equations 17–18 and Appendix E](https://arxiv.org/pdf/1605.08803v3#page=30) · [Release state and moment updates](https://github.com/tensorflow/models/blob/e871d29598d538eb32dec3dc20f534ff833300b9/real_nvp/real_nvp_utils.py#L242-L360)

The following one-layer example isolates the historical **whole-output** normalization of Equation 17 and the lagged statistics of Appendix E. A trainable log gain first stretches a continuous observation, then normalization feeds its result to the Gaussian score. The pinned release's checkerboard output computes moments over the full spatial grid after setting unchanged sites to zero. Its channelwise output computes moments directly over the channels it transforms. It applies the resulting normalization only on changed coordinates and also normalizes hidden activations. Each site owns its statistics. Here staging the update until the optimizer succeeds is a portable choice.

~~~text
# Continuous x is [N,H,W,C], E sums event axes, A=[batch,height,width].
# Per-channel state P holds mean m (initial 0), variance v (initial 1), theta (initial 0).
# theta is the trainable log gain; positive epsilon and momentum 0<=rho<1 are fixed.
historical_norm_step(x,P,rate):
    require finite(x,P) and P.v >= 0
    u = x * exp(P.theta)
    batch_m = mean(u,axis=A); batch_v = mean((u-batch_m)^2,axis=A)
    m = rho*stop(P.m) + (1-rho)*batch_m
    v = rho*stop(P.v) + (1-rho)*batch_v
    d = sqrt(v+epsilon); z = (u-m)/d
    # Broadcast channel terms across every spatial site before the event sum.
    Jproxy = E(broadcast_like(P.theta-log(d),z))
    loss = -mean(-0.5*E(z^2+log(2*pi)) + Jproxy)
    g = gradient(loss,P.theta)          # includes current batch moments via u
    theta1,opt1 = Adam.propose(P.optimizer,P.theta,g,rate)
    require finite(z,d,loss,g,theta1,opt1,m,v) and finite_positive(exp(theta1),exp(-theta1))
    commit together(P.theta=theta1, P.optimizer=opt1, P.m=stop(m), P.v=stop(v))
    return loss                        # failure commits no parameter, moment or running state

historical_frozen_score_or_draw(input,P,inverse):
    d = sqrt(P.v+epsilon)               # read the same committed state in both directions
    if inverse: return (input*d+P.m)*exp(-P.theta)     # caller supplies standard normal draws
    z = (input*exp(P.theta)-P.m)/d
    return -0.5*E(z^2+log(2*pi)) + E(broadcast_like(P.theta-log(d),z))

draw_from_frozen_example(N,H,W,C,P):
    return historical_frozen_score_or_draw(standard_normal([N,H,W,C]),P,true)
~~~

With a single channel, two rows containing 1 and 3, unit initial gain and $\rho=1/2$, the current mean is 2 and variance is 1. From the initial state the statistics used for training are 1 and 1. A successful update keeps these values for later calls. Recomputing a training forward for the same update must reuse its starting state and commit the pending moments only once. Evaluation or sampling from a fixed checkpoint does not update them. In the pinned release the unconditional sample grid calls the decoder with the training flag set. Reverse output normalization explicitly requests stored moments, while the conditioner receives the training flag and can depend on the other draws and update its own moments. That visualization path can therefore differ from the inverse of the encoder evaluated with frozen moments. Use frozen state throughout when testing reconstruction or drawing independent samples from the scored model. [Original sample call](https://github.com/tensorflow/models/blob/e871d29598d538eb32dec3dc20f534ff833300b9/real_nvp/real_nvp_multiscale_dataset.py#L1162-L1175) · [Flag forwarding and inverse normalization](https://github.com/tensorflow/models/blob/e871d29598d538eb32dec3dc20f534ff833300b9/real_nvp/real_nvp_multiscale_dataset.py#L315-L365)

## Arrange the image at several scales

Each ordinary scale applies three alternating checkerboard layers, squeezes four nearby pixels into channels, applies three alternating channel layers, and factors out half of the channels. Only the remainder continues. The last scale has four checkerboard layers and no split. Each coupling has separate parameters. The paper increases conditioner width at coarser resolutions. The release uses an additional change of order between the squeeze for channel coupling and the split for recursion. It also repacks the output into image shape. The tuple used below exposes the identity of each part. Changing that indexing in only the encoder or only the decoder would break reconstruction while leaving an isotropic Gaussian score insensitive to the permutation. [Paper, §3.6](https://arxiv.org/pdf/1605.08803v3#page=6) · [Released recursion and inverse](https://github.com/tensorflow/models/blob/e871d29598d538eb32dec3dc20f534ff833300b9/real_nvp/real_nvp_multiscale_dataset.py#L649-L900) · [Released ordered squeeze](https://github.com/tensorflow/models/blob/e871d29598d538eb32dec3dc20f534ff833300b9/real_nvp/real_nvp_utils.py#L427-L474)

~~~text
# Model has S >= 1 scales k=0..S-1. Only ordinary scales halve H,W.
# Require H,W positive multiples of 2^(S-1) and each checkerboard to use both colors.
# At ordinary scales checker[k] and channel[k] each have parities [0,1,0].
# At the last scale checker[k] has [0,1,0,1]. Every call reuses its own L in reverse. S=model.scale_count; H,W,C denote current event extents.
squeeze(x):                           # x [N,H,W,C]
    require H and W even
    for b in 0..N-1, i in 0..H/2-1, j in 0..W/2-1, c in 0..C-1:
        for (a,e) in [(0,0),(0,1),(1,0),(1,1)]:
            y[b,i,j,(2*a+e)*C+c] = x[b,2*i+a,2*j+e,c]
    return y                          # [N,H/2,W/2,4*C]

unsqueeze(y):                         # y [N,I,J,K], K divisible by 4
    C = K / 4
    for b in 0..N-1, i in 0..I-1, j in 0..J-1, c in 0..C-1:
        for (a,e) in [(0,0),(0,1),(1,0),(1,1)]:
            x[b,2*i+a,2*j+e,c] = y[b,i,j,(2*a+e)*C+c]
    return x

stack(v, layers, inverse):
    J = zeros(batch(v))
    for L in (reversed(layers) if inverse else layers):
        v, add = couple(v,L,inverse)
        J = J + add
    return v,J

encode(h, model):
    pieces = []; J = zeros(batch(h))
    for k = 0..S-1:
        h,a = stack(h,model.checker[k],false); J += a
        if k < S-1:
            h,a = stack(squeeze(h),model.channel[k],false); J += a
            early,h = split_equal_halves(h,axis=channels)   # first half exits
            append(pieces,early)
    append(pieces,h)
    return pieces,J

decode(pieces, model):
    require exactly S pieces in encoder order with model's event shapes and same batch
    h = pieces[S-1]; J = zeros(batch(h))
    for k = S-1 down to 0:
        if k < S-1:
            h = concat_channels(pieces[k],h)
            h,a = stack(h,model.channel[k],true); J += a
            h = unsqueeze(h)
        h,a = stack(h,model.checker[k],true); J += a
    return h,J

piece_shapes(H,W,C,S):
    shapes = []
    repeat S-1 times:
        H,W,C = H/2,W/2,2*C
        append(shapes,(H,W,C))        # same shape for the exiting and continuing halves
    append(shapes,(H,W,C))
    return shapes
~~~

For a single-channel tile with top row $(1,2)$ and bottom row $(3,4)$, squeeze places $(1,2,3,4)$ at the corresponding coarse site. The two channel halves are rows of the tile, each containing both checker colors. If all couplings are identities, the first half of this site contributes 1 and 2 to the early Gaussian score, and the second half contributes 3 and 4 later. Their squared-energy sum is 30. Swapping the halves in the decoding join reconstructs the upside-down tile and still gives 30. This local trace embeds in a larger image so that each subsequent checkerboard has both colors. A complete shape check on a $4\times4\times1$ input with two scales yields two $2\times2\times2$ pieces, exactly sixteen scalars. Squeeze, split and concatenation rearrange coordinates and have zero log absolute determinant.

## Train, score and generate

The observations here have integer pixels $k\in\{0,\ldots,255\}$ and $D=HWC$ scalar components. Dequantization draws independent $u\sim\mathrm{Uniform}[0,1)$ for each component. For $r=(k+u)/256$, the paper prints $q=0.05+0.95r$ and the released default uses $q=0.05+0.90r$. Both compute $h=\log(q)-\log(1-q)$. Write $q=a+cr$. The derivative from **integer-scale continuous coordinates** $k+u$ to $h$ is $c/[256q(1-q)]$. From $r$ to $h$ it is $c/[q(1-q)]$. Account for the factor of 256 exactly once. The following uses the former throughout. The release instead adds $D\log256$ to the negative log density of $r$ when calculating bits per dimension. [Printed procedure, §4.1](https://arxiv.org/pdf/1605.08803v3#page=7) · [Release input, cost and bits](https://github.com/tensorflow/models/blob/e871d29598d538eb32dec3dc20f534ff833300b9/real_nvp/real_nvp_multiscale_dataset.py#L1033-L1103)

~~~text
# Fixed input shape, D=H*W*C. R>0 is the number of dequantization draws per image.
# R is a positive integer. Use continuous floating-point Uniform[0,1) draws even for integer k.
# Draw independently per row and coordinate. All logs are natural.
# The portable path uses a=0.05, c=0.90. Here E sums non-batch axes of a tensor.
pixel_score(k,u,model):
    require integer pixels in [0,255], same-shaped u in [0,1), nonempty finite batch
    q = a + c*(float(k)+u)/256
    require 0 < q < 1 on every site
    h = log(q) - log1p(-q)
    Jprep = E(log(c) - log(256) - log(q) - log1p(-q))
    parts,Jflow = encode(h,model)
    base = zeros(batch(k))
    for part in parts:
        base += -0.5*E(part^2 + log(2*pi))
    log_density = base + Jflow + Jprep
    require all finite(log_density)
    return log_density,parts           # one score per image, in k+u units

train_step(k,model,optimizer,trainable,rate):
    u = uniform_float(shape(k),low=0,high_exclusive=1)
    ell,_ = pixel_score(k,u,model)
    loss = -sum(ell)/batch(k)
    g = gradient(loss,trainable)       # only trainable parameters, through base AND Jflow
    require finite(loss,g)
    trial_params,trial_state = Adam.propose(optimizer,trainable,g,rate)
    require finite(trial_params,trial_state) and finite(L.mu,L.d) and L.d>0 for every layer L
    commit together(trial_params,trial_state)   # advance step only with accepted update
    return loss                       # failure discards trial and preserves prior optimizer/model

evaluate(batches,model,R):
    total_expected = 0; total_mass_estimate = 0; n = 0
    require R is a positive integer
    for k in batches:
        L = new_float_array([R,batch(k)])
        for j = 0..R-1:
            u = uniform_float(shape(k),low=0,high_exclusive=1)
            L[j,:],_ = pixel_score(k,u,model)
        total_expected += sum(mean(L,axis=draw))              # benchmark convention
        total_mass_estimate += sum(logsumexp(L,axis=draw)-log(R))
        n += batch(k)
    require n > 0
    return -total_expected/(n*D*log(2)), -total_mass_estimate/(n*D*log(2))

generate(N,H,W,C,S,model):
    require N>0 and model event shape and scale count match H,W,C,S
    parts = [standard_normal([N]+shape) for shape in piece_shapes(H,W,C,S)]
    h,_ = decode(parts,model)
    raw = 256*(sigmoid(h)-a)/c           # continuous sample in k+u coordinates
    require finite(raw)
    display = clip(floor(raw),0,255)     # choose saturated endpoints for display only
    return raw,display
~~~

For an interior bin the model assigns $P(k)=\int_{[0,1)^D}p_{\rm raw}(k+u)\,du$. Jensen's inequality gives $\mathbb{E}_u\log p_{\rm raw}(k+u)\le\log P(k)$. Thus averaging negative log densities estimates an **upper** bound in bits on the negative log bin mass. A single draw need not satisfy the bound pointwise. The second evaluation result takes the log *after* averaging densities, a consistent bin-mass estimate as the draw count grows, still biased at finite count after the log. For density values $0.25$ and $1$ from two scalar draws, the first estimator gives 1 bit and the second $-\log_2(0.625)\approx0.678$ bits. Report draw count, split and aggregation. With $a=0.05,c=0.90$ the unrestricted inverse can generate raw values below zero or above 256. The masses of the ordinary 256 bins per component can sum to less than one. A normalized discrete display model that saturates endpoints gives those bins the corresponding tails. Its boundary masses differ from the ordinary unit-bin integrals, and its clipped output cannot be inverted. The release displays sigmoid intensities scaled by 255, whereas the raw sample above also undoes the affine contraction. [Theis et al., §3.1, Equations 3–6](https://arxiv.org/pdf/1511.01844v3#page=4) · [Release visualization](https://github.com/tensorflow/models/blob/e871d29598d538eb32dec3dc20f534ff833300b9/real_nvp/real_nvp_multiscale_dataset.py#L1161-L1175)

For two input coordinates $(2,3)$, let the first layer leave coordinate one visible and use factor 2 and shift 1 on the other. It returns $(2,7)$ and $\log 2$. A second layer keeps 7 visible and adds it to the first coordinate, giving $(9,7)$ and zero additional log determinant. With identity preprocessing the continuous log density is $-\tfrac12(81+49)-\log(2\pi)+\log 2$. Generation from that latent first subtracts 7 from 9, then subtracts 1 from 7 and divides by 2. In a batch containing another example with scale factor 3, that row must receive its own $\log 3$. Summing the entire batch's scale terms into both rows changes both the score and the scale gradient.

The published experiments used batch size 64, Adam and a squared penalty on weight-scale parameters with coefficient $5\times10^{-5}$. For CIFAR-10 the paper specifies eight residual blocks, 64 initial feature maps and one downscale. Other recipes differ by image size. The initial public release covers ImageNet, CelebA and Large-scale Scene Understanding (LSUN). Its defaults include learning rate 0.001, Adam coefficients 0.9 and 0.999, global gradient clipping at 100 and a penalty selected by parameter names. The pseudocode trains the simpler fixed-statistics model on unpenalized negative log density. Checkpoint its layout, normalization constants, all parameters, optimizer moments, step and random generator and data positions for exact continuation. Evaluation uses fixed weights and no optimizer or state updates. Save the noise if a failed step must replay the same draw. In the original batch-dependent training scheme, regrouping rows can change their transformations. In the portable fixed-state version with the same noise and example weighting, regrouping only changes the sequence of optimizer updates if the update batches change. [Paper, §4.1](https://arxiv.org/pdf/1605.08803v3#page=7) · [Release defaults](https://github.com/tensorflow/models/blob/e871d29598d538eb32dec3dc20f534ff833300b9/real_nvp/real_nvp_multiscale_dataset.py#L104-L125) · [Optimization and parameter filter](https://github.com/tensorflow/models/blob/e871d29598d538eb32dec3dc20f534ff833300b9/real_nvp/real_nvp_multiscale_dataset.py#L1090-L1159)

## What the evidence can support

Table 1 reports 3.49 on CIFAR-10 test and 4.28 and 3.98 on the 32- and 64-pixel ImageNet validation sets. For the same columns PixelRNN has 3.00, 3.86 and 3.63. Lower is better. The ImageNet training scores of 4.26 and 3.75 in parentheses are distinct from validation. Real NVP's LSUN bedroom, tower, church-outdoor and CelebA validation scores are 2.72, 2.81, 3.08 and 3.02 respectively. Those rows have no competitor in the table. CIFAR-10, CelebA and LSUN training used horizontal flips. LSUN used random crops after resizing and CelebA used near-central crops and resizing. The table has no repeated-run uncertainty or matched trial isolating scale prediction, factoring or normalization. Differences in architecture, model capacity, tuning, resolution and preprocessing limit causal attribution. The local determinant identity holds independently of those benchmarks. [Table 1 and protocol](https://arxiv.org/pdf/1605.08803v3#page=7)

Figures 5–6 compare sample grids with real images and interpolate between four encoded examples. Appendix D resamples finer latent groups while retaining successively smaller fractions of the original code. Coarse color or layout sometimes survives while small structures change. Appendix F conditions on known face attributes, encodes with the original labels and decodes after shuffling labels across examples. Some positions and backgrounds persist. These selected images support manipulation in the trained models. They supply no error rate for attributes or guarantee of disentangled factors. Larger generated faces in Appendix C also illustrate the cost of relying on local texture at unfamiliar image sizes. No likelihood value alone determines fidelity. [Figures 5–6](https://arxiv.org/pdf/1605.08803v3#page=8) · [Appendices C–F](https://arxiv.org/pdf/1605.08803v3#page=22) · [Theis et al., §3.2](https://arxiv.org/pdf/1511.01844v3#page=4)

## Adapt an additive flow when the spread depends on context

Consider a trained continuous sensor-density model. It already uses alternating additive coupling with deterministic, row-local conditioners, the same dimension in both directions and a final fixed or learned global scaling. When one sensor's conditional spread changes with the other readings, an additive layer can move its center, while a single such layer cannot adjust its conditional width. A stack could already model part of that structure through other layers. Test inserting an input-dependent scale at an existing addition. Preserve the sensors' units, order, missing-value policy, base density and the downstream global scaling. Use the original continuous likelihood, including any existing preprocessing Jacobian. Training needs complete observations. No integer pixel jitter is appropriate for these continuous sensors. A classifier that already pooled an image into a smaller vector cannot use this construction to assign a density to the original image: its lost coordinates have no recoverable values. Retain them in an invertible representation or define the modeled observation to be the smaller vector.

The following proposal upgrades one host layer that already computes a nonconstant hidden feature $h$ from visible coordinates and a shift from $h$. Each event is a vector, with batch rows independent. An affine output head has a kernel and a bias. Use ordinary per-example matrix multiplication, or a pointwise convolution on a host image feature map. The host must expose its exact hidden feature before the shift projection and preserve its old normalization in frozen evaluation mode. The pseudocode uses the paper's post-scale shift. A pre-scale release checkpoint would need its own matching forward and inverse order. [NICE additive and final scale](https://arxiv.org/pdf/1410.8516v6#page=4) · [Real NVP scale function](https://arxiv.org/pdf/1605.08803v3#page=7)

~~~text
# Host.layers is the complete invertible data-to-base pipeline, in order. Each existing layer
# has apply(v,inverse) returning its output and exact per-row signed log determinant.
# old.split(v) selects fixed coordinate lists A,B; old.join scatters them into original slots.
# old.features(A) and old.shift(h) are the host's existing deterministic functions.
convert(host,index):
    copy = deep_copy_checkpoint(host); old = copy.layers[index]   # retain original comparator
    verify old implements B -> B + old.shift(old.features(A)), with the split and join above
    U = new layer record(old=old, W=zeros(old.hidden_width,old.changed_width),
                         b=zeros(old.changed_width), apply=upgraded)
    U.optimizer = Adam.zero_state([U.W,U.b])       # independent zero moments and step
    copy.layers[index] = U; copy.upgrade_index = index
    return copy                                  # each converted host owns its new group

upgraded(U,v,inverse):                           # bound method U.apply(v,inverse)
    old = U.old; A,B = old.split(v); h = old.features(A); t = old.shift(h)
    s = tanh(h @ U.W + U.b)
    if inverse: B = (B-t)*exp(-s); J = -sum_event(s)
    else:       B = B*exp(s)+t;    J =  sum_event(s)
    require finite(B,J)
    return old.join(A,B),J

host_pass(host,v,inverse):
    J = zeros(batch(v))
    for T in (reversed(host.layers) if inverse else host.layers):
        v,inc = T.apply(v,inverse); J += inc
    return v,J

adapt_step(host,continuous_batch,rate):
    # Input is already in raw continuous observation units. Host.layers includes preprocessing.
    U = host.layers[host.upgrade_index]
    z,J = host_pass(host,continuous_batch,false)
    ell = host.prior.log_density_per_row(z) + J
    loss = -mean(ell); g = gradient(loss,[U.W,U.b])
    require finite(z,J,loss,g)
    (W1,b1),state = Adam.propose(U.optimizer,[U.W,U.b],g,rate)
    require finite(W1,b1,state)
    commit together(U.W=W1,U.b=b1,U.optimizer=state); return loss          # original weights, moments and state frozen

adapted_draw(host,N):
    z = host.prior.draw(N)
    data,_ = host_pass(host,z,true)
    return data
~~~

At conversion, $s=0$ for every row. Both direction maps, the base score, the log determinant, and every downstream input agree with the old model. Keeping a trainable scale multiplier at zero *and* a zero scale head would block the first likelihood gradient in both. Here the multiplier is one. For one transformed coordinate with $B=3,t=1$, an identity remainder and a standard Gaussian, the derivative of negative log likelihood with respect to $s$ at zero is $(3+1)3-1=11$. A hidden value of 2 gives first gradients 22 for its scale weight and 11 for its bias. With two independently converted copies, updating the first copy changes only that copy's bound head and optimizer counter. The reference and the second copy still return the additive output and zero coupling log determinant. A zero or canceling minibatch gradient can still leave an individual weight unchanged. No update reaches the frozen host. Distinct hidden features allow the initially identical zero outputs to specialize. A constant feature can learn only a constant scale. At completion, save the upgrade index, old layer, both heads, new optimizer state and the original final scaling in the checkpoint. Restore the upgrade's bound method and state together before resuming or drawing samples. The learned change deliberately removes the initial equality in the changed branch.

Before fitting, compare forward latents, per-row scores and decoded fixed latents with the original checkpoint, including nontrivial masks and a nonzero old translation. Then compare with the unmodified model, a learned constant scale with the same frozen host, and extra translation capacity using the same features. Use the same train/validation split, examples, steps, noise if relevant and evaluations. Check scores and conditional residual spread across held-out ranges of the visible sensors. Keep the inherited optimizer schedule in a first continuation comparator. For a separately tuned new head, bracket candidate rates using the host's last stable rate and a lower rate, on equally long warmup and decay budgets chosen from the host's update history. Start with a short reduced-rate ramp if the first updates make $|s|$ or reconstruction error jump, then compare steady peak rates and decay within the same update budget. Retain zero weight decay for the new head in the first comparison to isolate the likelihood gradient. Keep old groups frozen. Report wall time as well as steps. Reject the practical change if equal-budget retuning fails the required held-out density or inversion tolerance, or if constant scale achieves the same improvement within run variation. A failed retune alone does not identify why.

The additional head costs one matrix product and elementwise scaling in each direction, gradient and optimizer storage for its weights, and backward work through the new forward path. Frozen feature weights need no parameter gradients, although the loss still propagates through downstream frozen layers to the head. A full Real NVP pass runs one conditioner per coupling in sequence and parallelizes within each transformed set. The Gaussian and log-determinant reductions are linear in the number of affected scalars. Squeezing saves no elements. Early factoring reduces the size of later inputs, while wider conditioners can offset those savings. Ordinary training still stores or recomputes activations, and costs more than a single scoring or sampling pass. Repeating dequantization draws multiplies the scoring work. Measure memory, update time, fixed-batch generation latency and validation separately.

Two later results change which improvement deserves a trial. Glow replaces batch-dependent normalization with trainable per-channel scales and offsets initialized from one batch, and learns an invertible channel mixing matrix. This addresses small-batch dependence and restricted partitions. It does not repair an inconsistent encoder/decoder layout. Flow++ learns a noise distribution inside each pixel bin and uses a more flexible coupling law. At 400 epochs, its approximately parameter-matched CIFAR-10 comparison reports 3.165 bits per dimension for the full model, 3.292 for uniform dequantization and 3.200 for affine coupling. The three models had 31.4, 32.3 and 32.0 million parameters respectively and had not converged. When the concern is integer bin likelihood, first compare the two estimators above with increasing draw counts and matched draws. A substantial gap makes the dequantization distribution worth investigating before expanding sensor-style scale heads. For an application that requires low inverse latency, retain the closed-form affine inverse as a timed baseline. [Glow, §3 and Table 1](https://arxiv.org/html/1807.03039#S3) · [Flow++, §§3–4, Table 2](https://proceedings.mlr.press/v97/ho19a/ho19a.pdf#page=5)

## Source and review record

The supplied 32-page conference paper includes its appendices. The initial public source was committed by Laurent Dinh on January 11, 2017. It documents several data pipelines but does not identify the exact checkpoints and settings behind every Table 1 cell. This reconstruction checks the operations and their implications by reading sources and tracing examples. There was no model execution, checkpoint conversion or benchmark reproduction. The proposed sensor adaptation has no measured outcome. Source inspection and provenance
