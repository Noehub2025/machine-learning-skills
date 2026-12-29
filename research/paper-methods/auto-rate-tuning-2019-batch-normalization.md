# Batch normalization and the learning rate of a weight direction

Sanjeev Arora, Zhiyuan Li and Kaifeng Lyu. The supplied 22-page manuscript is arXiv v1, dated December 10, 2018. The International Conference on Learning Representations (ICLR) published a separate version in 2019. Its experiment captions add information about repeated runs and numerical failures. [Supplied edition](https://arxiv.org/pdf/1812.03981v1) · [Conference paper](https://openreview.net/pdf?id=rkxQ-nA9FX)

## Conclusion and scope

When multiplying a weight vector by any positive constant leaves **every training-batch loss** unchanged, ordinary gradient descent has a built-in way to reduce the step taken by its **direction**. Each nonzero gradient is perpendicular to that vector. A gradient step therefore increases its squared length $G$, and the next directional step uses the nominal learning rate divided by $G$. This is a separate adjustment for each invariant vector. It does not automatically tune a classifier, a batch-normalization scale or any other parameter whose magnitude changes the objective.

The paper proves a bound on how quickly the **best intrinsic gradient norm** becomes small, under smoothness assumptions and a suitable rate for the remaining parameters. Its rectified-network experiment tests the mechanism under a different set of conditions. The theorem gives neither a best finite-time learning rate nor a guarantee about test accuracy. [Supplied paper, §§2–4 and Appendix D](https://arxiv.org/pdf/1812.03981v1)

## Method coverage

| Decision | What the paper contributes |
| --- | --- |
| Find invariant parameter blocks | Test the symmetry of the whole training objective under positive rescaling of a complete block. In a linear layer immediately followed by ideal per-channel batch normalization (BN), one output filter can be such a block. |
| Understand the optimizer | Express the same ordinary gradient step using a unit direction and its evolving squared length. Projecting the raw parameter back to its old radius removes the accumulation and gives an experimental control. |
| Avoid division by zero without breaking the symmetry | Add a term proportional to the filter's squared length inside the variance-plus-stabilizer denominator. Keep its derivative with respect to the filter. |
| Decide what to tune | Separate nominal rates for invariant blocks and remaining weights, and record starting lengths. Evaluate training loss, intrinsic gradients and held-out performance separately. |

## Construction and development

Ioffe and Szegedy observed that rescaling weights before BN can leave activations unchanged and inversely scale gradients. Arora and colleagues show how that observation yields a projected adaptive update and a nonconvex stationarity rate for classes of losses. Weight normalization also creates directional scale invariance through an explicit unit vector. WNGrad uses related norm growth to construct an optimizer. Neither requires the batch statistics that a BN forward pass uses. Santurkar and colleagues study changes in smoothness and gradient predictiveness. The present result assumes smoothness and identifies what follows **given a scale symmetry**. It does not establish that the symmetry explains every optimization benefit of BN. [Original BN](https://proceedings.mlr.press/v37/ioffe15.pdf) · [Weight normalization](https://arxiv.org/abs/1602.07868) · [WNGrad](https://arxiv.org/abs/1803.02865) · [Santurkar et al.](https://proceedings.neurips.cc/paper_files/paper/2018/hash/905056c1ac1dad141560467e0a99e1cf-Abstract.html)

In the fully normalized chain of §2.1, positive rescaling of one **entire** pre-BN filter scales its channel's batch mean and standard deviation together. A connection that also consumes the raw filter or its unnormalized output can break this property. General BN gains and offsets are scale-variant. In the authors' specific rectified chain with zero stabilizer, jointly rescaling **all** gains and offsets of an internal layer rescales its activations, and the next BN cancels that common factor. Each such concatenated vector can form a block. This does not justify treating each gain independently, or extending the argument to the last BN. [Supplied paper, §§2.1–2.4](https://arxiv.org/pdf/1812.03981v1)

## What the diagrams establish

The supplied paper has three result figures and no separate architecture diagram. Figure 1 fixes the scale-variant rate at 0.1 and sweeps invariant rates on a logarithmic axis from 0.01 to 100. The left panel averages the last five epochs. The right follows training loss over 100 epochs. The solid ordinary-SGD curves reach low loss across this sweep, while dotted projected-SGD curves remain high at the largest rates. Figure 2 uses a common rate for both groups and adds the network without BN. In the supplied edition, large or nonfinite losses can fall outside the plotted range. Figure 3 plots **test accuracy**, showing that fitted networks can still differ and that the projected networks' losses of accuracy coincide with underfitting. The caption says some nonfinite outputs yield an apparent 10% accuracy in TensorFlow. This number cannot be interpreted as a functioning classifier's score. [Supplied Figures 1–3](https://arxiv.org/pdf/1812.03981v1)

The conference captions identify ten experiments per point in the left panels and a single run per curve on the right. They report rare nonfinite ordinary-SGD losses at separate rates above 10. Figure 2 specifically says that nonfinite losses for some runs *without* BN were removed from its average. These details qualify the supplied Appendix D's description of convergence at every tested rate. Ten runs provide the attempted count at each left-panel setting. The captions omit the per-rate failure counts, so the number retained after omissions and the failure fraction cannot be recovered. [Conference Appendix D, Figures 1–3](https://openreview.net/pdf?id=rkxQ-nA9FX)

## Evidence and possible causes

For full-batch gradient descent, Theorem 3.1 bounds $\min_{0\le t<T}\|\nabla L(V_t,g_t)\|_2$ by order $T^{-1/2}$ at fixed positive invariant rate. Here $V$ contains unit vectors and $g$ contains other parameters. For independent stochastic batches, Theorem 4.2 bounds the **minimum expected squared intrinsic gradient norm** by order $\log(T)/\sqrt T$ when $0\le\alpha<1/2$, and $(\log T)^{3/2}/\sqrt T$ when $\alpha=1/2$, up to the stated parameter-dependent factors. Taking square roots gives the corresponding $T^{-1/4}$ norm rate with logarithmic factors. The rates used are $\eta_{w,t}=\eta_w(t+1)^{-\alpha}$ and $\eta_{g,t}=\eta_g(t+1)^{-1/2}$. A constant invariant rate is included. The constants depend on the starting norms and rates. A small raw gradient alone is inconclusive because increasing a weight's norm shrinks that gradient without changing the loss. [Supplied Theorems 3.1 and 4.2](https://arxiv.org/pdf/1812.03981v1)

Both theorems require a lower-bounded loss, nonzero invariant weights, twice-continuously differentiable batch losses away from zero, and bounds on the block Hessians in intrinsic coordinates. The stochastic setting also bounds the variance of the gradient on $g$. The theorem statements set $\eta_g=2(1-c_g)/L^{gg}$ with $0<c_g<1$, where $L^{gg}$ bounds curvature in $g$. The preceding prose in both sections uses $(1-c_g)/L^{gg}$; the two descriptions have overlapping ranges as $c_g$ varies. Both require a curvature-dependent choice. Appendix C gives conditions for bounding scale-variant parameters with a penalty on $g$. Applying that penalty to $W$ would change the symmetry. An empirical tuning run cannot certify the curvature bound. [Supplied §§2.4, 3.1, 4.1 and Appendix C](https://arxiv.org/pdf/1812.03981v1)

Appendix D uses a modified VGG-style convolutional classifier with ten outputs, Glorot uniform weights, gains initialized to one and offsets to zero. It places BN before each rectified linear unit. It compares plain stochastic gradient descent (SGD) with the same gradient step followed by a projection of each invariant block back to its previous radius. It uses neither momentum, rate decay, weight decay nor dropout. The authors report test accuracy above 75% for ordinary SGD across the plotted rate sweep in the supplied edition. The result suggests that radius growth helps an overly large nominal rate recover. Fixing the radii also changes every subsequent gradient trajectory, so the comparison does not isolate an independent generalization effect. The experiment uses nonsmooth activations and zero smoothing, outside the smooth theorem. The supplied paper does not name the dataset in Appendix D. Ten output classes cannot identify it. [Supplied Appendix D](https://arxiv.org/pdf/1812.03981v1)

The conference version adds a fourth comparison in Appendix D.2. With BN removed, the authors adjusted the initial per-neuron scale and bias using the first batch to give zero mean and unit variance. Later batches receive no normalization. Loss approached zero below a common rate of 0.01, but at $10^{-1.8}\approx0.01585$ it failed to reach zero and sometimes became nonfinite. This control shows that matching initial moments alone did not reproduce BN’s robustness in this setup. The authors do not give exact failure counts. [Conference Appendix D.2](https://openreview.net/pdf?id=rkxQ-nA9FX)

## Implement the method

### Normalize an output channel and maintain inference state

Inputs are a matrix $X$ of examples or convolutional patches in rows, a nonzero weight vector $w$ with one element per column, gain $\gamma$, offset $\beta$, and a chosen stabilizer. For a convolution, gather all batch and spatial locations in the channel's normalization group, then scatter its outputs back to the same locations. Use a nonempty group. The state stores the raw preactivation mean $M$ and variance $S$ for each channel. The reference below chooses an exponential moving average of population-denominator batch variances, initialized at $(0,1)$, with old-state weight $0\le\rho<1$. This explicit inference convention is portable; the historical TensorFlow statistics configuration was not recovered. Exact training symmetry applies to mode "relative", or to mode "ideal" when its variance is positive.

~~~
channel(X,w,gain,offset,mode,e,state,training,rho):
    require finite inputs and norm(w)>0
    z = X @ w
    if training:
        m = mean(z)
        s = mean((z-m)^2)
    else:
        m,s = state
    if mode == "ideal": added = 0
    if mode == "constant": added = e
    if mode == "relative": added = e*dot(w,w)     # keep differentiable
    require finite(s+added) and s+added > 0
    y = gain*(z-m)/sqrt(s+added) + offset
    next_state = (rho*state.M+(1-rho)*m, rho*state.S+(1-rho)*s) if training else state
    require finite(y,next_state)
    return y,next_state
~~~

For $X=(0,2)^\top,w=1,\gamma=1,\beta=0,e=1$, the two relative-mode outputs are $\pm1/\sqrt2$. Doubling $w$ produces the same values since the variance and the added term both quadruple. Fixed $e=1$ instead gives $\pm2/\sqrt5$ after rescaling. If all training inputs are equal, relative smoothing remains defined for a nonzero $w$ and $e>0$. It returns $\beta$ for every entry, while the unsmoothed denominator is zero. Equation 8 is equivalent to $w^\top(S_X+eI)w$ inside the square root, with $S_X$ the covariance of input patches. It requires no dense covariance computation. [Supplied Eqs. 3, 7–8](https://arxiv.org/pdf/1812.03981v1)

### Reconstruct the experimental host and the matched-initialization control

Inputs are a fixed order of affine layers and intervening pooling operations, a first training batch with its original example and spatial grouping, and fresh Glorot-uniform weights. For the documented experimental host use five convolutional groups with (number of layers, output channels) equal to $(2,64),(3,128),(3,256),(3,512),(3,512)$. Each convolution has a $3\times3$ kernel and stride one. Pool after each group, flatten, then use fully connected layers of 512 and 10 outputs. Pooling windows, padding and the loss implementation are unspecified. A portable reconstruction must supply them. The literal Appendix D host applies a rectified linear unit after every affine layer, including the last one. Equation 2 instead uses the last normalized output directly. Choose the head explicitly. "matched" below means the conference Appendix D.2 variant with BN removed. The additional biases in this control absorb the first batch's channel means.

~~~
forward_host(X,layers,variant,head,first_calibration,training,states):
    H = X; stats_next = {}
    for layer in layers in graph order:
        if layer is pooling or flattening:
            H = layer(H)
            continue
        Z = affine(H,layer.weights,layer.bias)     # dense or convolution
        if variant == "BN":
            P,sites = rows_of_dense_inputs_or_convolution_patches(H,layer)
            for output filter j:
                w = flatten(layer.weights[j])
                column,moments = channel(P,w,layer.gain[j],layer.offset[j],layer.mode,
                                         layer.e[j],states[layer,j],training,rho)
                Z[sites,j] = column             # restore each example/spatial site
                stats_next[layer,j] = moments
        else if variant == "matched" and first_calibration:
            m,s = channelwise_mean_and_variance(Z)  # examples and spatial sites, per output
            if any(s<=0) or any_nonfinite(m,s): reject this initialization
            for output j:
                layer.weights[j] /= sqrt(s[j])
                layer.bias[j] = (layer.bias[j]-m[j])/sqrt(s[j])
            Z = affine(H,layer.weights,layer.bias)
        H = Z if layer is final and head=="Eq2" else relu(Z)
    return H,layers,stats_next                     # empty statistics for both no-BN variants

matched_model = copy(fresh_no_BN_model_with_zero_biases)
_,matched_model,_ = forward_host(first_batch,matched_model,"matched","Appendix D",true,true,{})
# Keep these weights and biases as the SGD start. On every later call first_calibration=false.
~~~

The BN branch uses zero affine bias; the no-BN branches use the affine biases stored in their layers. Patch rows carry the output example and spatial site according to the chosen padding and stride. Dense rows carry their example indices. The channel operation uses the state averaging coefficient $\rho$ specified above. For two class scores $(-2,-1)$ the Equation 2 head selects class 1, whereas the literal final rectification produces $(0,0)$ and selects class 0 under the stated tie rule. The historical code and exact output/loss configuration remain unverified. For the normalized experimental host the invariant groups are each complete filter (or row) and each nonfinal BN layer's **joint** gain-and-offset vector; only the final BN's gains and offsets make up the scale-variant group in the authors' description. The unnormalized control uses ordinary SGD on its trainable weights and biases. [Supplied Eq. 2 and Appendix D](https://arxiv.org/pdf/1812.03981v1) · [Conference Appendix D.2](https://openreview.net/pdf?id=rkxQ-nA9FX)

### Train ordinarily, or run the projection control

Inputs are a differentiable network that uses the channel operation above, a partition into disjoint nonzero invariant blocks $w_i$ and all remaining parameters $g$, a finite sequence of nonempty labeled batches, schedule values $\eta_{w,t},\eta_{g,t}>0$, and a test input. In the fully normalized dense host of Eq. 2, start with the examples as rows. At each layer apply the preceding channel operation to each output filter, preserve column order, concatenate its output columns, and apply the chosen elementwise activation between layers. The final channel outputs are logits for this Equation 2 host. For the literal Appendix D experiment, use the alternative head defined above for training, testing and both projection arms. The analogous convolutional host scatters patches back before the activation and any pooling. Collect the proposed moments in their original layer/channel slots and leave stored statistics untouched until commit. Loss is mean cross-entropy over rows. One “full-batch” step in the theorem differentiates the complete objective $L$; when $L$ averages losses of predefined BN groups, retain those groups when averaging their gradients. Pooling all examples into one BN group can define a different objective.

~~~
train(W,g,S,batches,projected,test_input):
    for t,(X,Y) in enumerate(batches):
        logits,S_next = model_forward(X,W,g,S,training=true)
        h,q = gradient(mean_cross_entropy(logits,Y), (W,g))
        for block i:
            candidate[i] = W[i] - eta_w[t]*h[i]
            if projected:
                require norm(candidate[i])>0
                candidate[i] *= norm(W[i])/norm(candidate[i])
        g_next = g - eta_g[t]*q
        if any_zero_norm(candidate) or any_nonfinite(logits,h,q,candidate,g_next,S_next): fail_and_keep(W,g,S,t)
        W,g,S = candidate,g_next,S_next          # simultaneous gradient step
    test_logits,_ = model_forward(test_input,W,g,S,training=false)
    return W,g,S,row_argmax(test_logits,ties="lowest class index")
~~~

A proposed statistic belongs to the forward pass at the pre-update weights, as in ordinary training-mode BN. Copy model and statistics before branching into ordinary and projected controls. On a failed operation discard the proposed updates and stop; a resumed run needs the same batch index, random stream and schedule. The paper's theory concerns the per-batch training function and does not require inference statistics to satisfy the same invariance while held fixed. [Supplied Eq. 4 and Appendix D](https://arxiv.org/pdf/1812.03981v1) · [Original BN training and inference](https://proceedings.mlr.press/v37/ioffe15.pdf)

### Express the same training step in intrinsic coordinates

Inputs are initial positive squared lengths $G_i=\|w_i\|^2$, unit directions $v_i=w_i/\sqrt{G_i}$, and $g$. Every differentiable training-batch loss $F$ must be invariant to positive scaling of each block separately. Gradients are ordinary derivatives of this scale-invariant function evaluated at the unit directions. The block below computes the training-parameter recurrence, with no moving-average statistics. It returns raw weights to a caller whose prediction uses either the batch function or separately calibrated statistics. The optional fixed-radius mode reproduces the projection control.

~~~
intrinsic(v,G,g,batches,fixed_radius):
    for t,batch in enumerate(batches):
        h,q = gradient(F(batch,v,g), (v,g))
        for i:
            a = eta_w[t]/G[i]
            u = v[i] - a*h[i]
            v_next[i] = u/norm(u)
            G_next[i] = G[i] if fixed_radius else G[i] + eta_w[t]^2*dot(h[i],h[i])/G[i]
        g_next = g - eta_g[t]*q
        if any_nonfinite(v_next,G_next,g_next): fail_and_keep(v,G,g,t)
        v,G,g = v_next,G_next,g_next
    return [sqrt(G[i])*v[i] for i],g,v,G
~~~

Differentiate $F(cw)=F(w)$ at $c=1$ to get $w^\top\nabla_w F=0$. Since $\nabla_w F=\nabla_v F/\sqrt G$, Pythagoras gives the new $G$ above. Take $w=(2,0)$, unit-coordinate gradient $(0,2)$ and $\eta_w=1$. The raw gradient is $(0,1)$ and ordinary SGD yields $(2,-1)$ with squared length 5. The intrinsic step normalizes $(1,-1/2)$, then reconstructs exactly $(2,-1)$. The projected control initially has the same direction but keeps squared length 4. On the next nonzero intrinsic gradient it uses a multiplier of $1/4$, while the ordinary path uses $1/5$. This difference disappears if one mistakenly normalizes every raw weight after an “ordinary” update. [Supplied Lemmas 2.2 and 2.4 and Theorem 2.5](https://arxiv.org/pdf/1812.03981v1)

## Use and adapt the method

**Compare starting rates fairly.** For a network trained from scratch, hold the initialization distribution, batch group, optimizer and budget fixed when sweeping rates. Log block norms and $\eta_w/G_i$ alongside raw and intrinsic gradient norms and held-out accuracy. The paper's 0.1 rate for the scale-variant group is an experimental setting. Choose that group's rate on the target task. When changing warmup, peak rate or decay duration, track their effect through the same fraction; the radius can damp a rate but cannot undo a schedule that already decays too fast. Momentum, adaptive per-coordinate updates and decay applied to the invariant blocks require a new update analysis.

**Preserve a pretrained BN layer while introducing relative smoothing.** At a checkpoint with fixed stabilizer $e_0>0$, choose a per-filter coefficient $e_i=e_0/\|w_i\|^2$ once. Reuse all filters, gains, offsets and stored statistics. Both training and evaluation outputs agree at conversion because the added variance is identical for each filter. Thereafter treat $e_i$ as a constant and differentiate the actual product $e_i\|w_i\|^2$. The gradient now loses the original radial component. Other parameters may change on the first update as their loss gradients dictate. Existing optimizer moments need a separate treatment; the comparison below starts both continuations with plain SGD and empty optimizer state. The conversion establishes immediate equality, while later predictions and accuracy need a matched continuation and equal-budget retuning comparison.

Inputs are a trained network with constant BN stabilizer $e_0$, nonzero pre-BN filters $w_i$, and frozen evaluation buffers. The host's other operations, reductions and inference order are unchanged. Each converted channel takes its own coefficient. Compare training outputs on a copy of the state to avoid updating it twice. The test label is not required for the conversion check.

~~~
candidate = copy(original)
for converted filter i:
    require finite(dot(w[i],w[i])) and dot(w[i],w[i]) > 0
    candidate.channel[i].mode = "relative"
    candidate.channel[i].e = stop_gradient(e0/dot(w[i],w[i]))
for training in [false,true]:
    A,_ = model_forward(probe,original.weights,original.other,copy(original.stats),training)
    B,_ = model_forward(probe,candidate.weights,candidate.other,copy(candidate.stats),training,
                        channel_configuration=candidate.channels)
    if any_nonfinite(A,B) or not close(A,B): return original,"conversion rejected"
return candidate                                   # its caller trains with the new channel formula
~~~

**Invalid transfer.** A shared filter feeding an unnormalized residual path does not have the requisite symmetry merely because another branch normalizes it. Prove symmetry through both paths or assign that filter to $g$. With fixed stabilizers and very small channel variance, the usual BN implementation can also depart substantially from the exact geometry. A training-mode scale check on a representative batch can falsify a proposed grouping, but equality on one batch cannot prove it for every batch. [Supplied Definition 2.1 and §2.4](https://arxiv.org/pdf/1812.03981v1)

## Specific limits and candidate improvements

Ordinary SGD already implements the adaptive recurrence implicitly. Computing group norms costs a pass over the monitored weights; storing every unit-vector copy or materializing an input covariance is unnecessary. The projected control adds one norm and one rescaling per block per step. Relative smoothing adds a differentiable sum of squared weights per filter; it needs a framework operation that can take a per-filter differentiable stabilizer. A stock BN layer with a fixed scalar epsilon implements a different backward pass. Each comparison still pays for full training, validation, and inference with the chosen statistics. [Keras BN documentation](https://keras.io/api/layers/normalization_layers/batch_normalization/) · [Supplied Eq. 8](https://arxiv.org/pdf/1812.03981v1)

A cheaper diagnostic is to log the angle predicted from the current tangent gradient. For ordinary SGD on an exactly invariant block, $\tan(\Delta\theta)=\eta_w\|\nabla_w F\|/\|w\|$. It distinguishes a large nominal rate that still makes small directional steps from one that makes large turns. Zero gradients give zero angle. Use the normalized raw gradient and the full update to check orthogonality first. Persistent disagreement identifies a broken assumption or a different optimizer. Report failure frequency along with held-out accuracy when comparing settings, since dropping nonfinite runs can make a high rate appear reliable.

Inputs are the old nonzero block $w$, its gradient $h$, the actual plain-SGD candidate $u$, a positive scheduled rate $\eta$ and a nonnegative numerical tolerance. All vector products and norms use the whole block.

~~~
if any_nonfinite(w,h,u) or min(norm(w),norm(u)) == 0: return "invalid"
if abs(dot(w,h)) > tolerance*norm(w)*norm(h): return "radial gradient present"
predicted = atan(eta*norm(h)/norm(w))
observed = acos(clamp(dot(w,u)/(norm(w)*norm(u)),-1,1))
return predicted,observed,abs(observed-predicted)
~~~

For the raw step $(2,0)\to(2,-1)$ above, both angles equal $\arctan(1/2)$. Rescaling the candidate after its creation preserves the angle on that step, so subsequent radii must also be recorded to distinguish the control. This diagnostic tests update geometry. A stable angular trajectory alone says nothing about accuracy.

## Remaining gaps and sources

The supplied text and conference record document the TensorFlow experiment. The authors' publication pages did not identify a historical code release, dataset name, minibatch size, or inference-statistics policy for the plotted run. The training algorithms are reconstructions from the formulas. The checkpoint conversion, failure handling and angle check are derived proposals. Source record
