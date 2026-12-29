# GradNorm for balancing losses in a shared network

## Conclusion and scope

When several outputs share a trainable layer, a large loss need not give that layer a large gradient. GradNorm measures the gradient from **each task at the same parameters**, then learns one scalar per loss. With a positive balancing exponent and a nonzero mean gradient norm, a task that retains more of its starting loss gets a higher target norm. The model still learns from a weighted sum of ordinary task losses. At prediction time, keep the trained network and read each output directly.

Try this when the training losses have meaningful reference levels, the shared parameters participate in every task and useful tasks appear to compete on very different scales. Compare against equal weights first. If continued adaptation is expensive, try a separate training run with the average learned weights fixed. In one published indoor scene model, this static run beat adaptive weighting on two of three reported errors. A task that always predicts the majority class may attract increasing weight without learning anything useful. [Main paper, Sections 3–5 and Table 2](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf) and [supplement, Section 7.2](https://proceedings.mlr.press/v80/chen18a/chen18a-supp.pdf).

This study covers the supplied 2018 International Conference on Machine Learning paper by Zhao Chen, Vijay Badrinarayanan, Chen-Yu Lee and Andrew Rabinovich, plus its separately published two-page supplement. I could verify three independent implementations. I could not establish that the authors released their original TensorFlow 1.2.1 implementation. The algorithms here reconstruct the paper and make additional choices explicit. No training or implementation test was performed.

## What changes in training

| Operation | Origin and role | Coverage |
|---|---|---|
| Shared features, private output layers and scalar task losses | Existing multitask design | The same training and prediction interfaces cover vector regression, classification and dense outputs. |
| Trainable task weights | Earlier work already learned scalars for loss weighting | Compare the source of the signal, the objective, the optimizer and the constraints. |
| Relative progress, weighted gradient norms, detached targets and weight updates | GradNorm's coupled operation | Keep these together. Changing the parameter subset or the timing changes the signal. |
| Ordinary model update | Uses every current coefficient before any update | Cover both shared and private parameters, immutable inputs to the step and failure handling. |
| Fixed coefficients from a completed dynamic run | GradNorm Static | Export a time average and train afresh. Keep this separate from deploying the adaptive run. |
| Host model design, data annotation and evaluation | Experimental context | Give concrete portable hosts and decision rules. Exact historical scene decoding and facial preprocessing remain incomplete. |
| A bound on large coefficients and a separate reference calibration | Proposed safeguards | Compare each against the unmodified rule and account for the extra work. |

### From uncertainty to measured influence

Start from the complete model parameter vector $\theta$, including the private heads, and $T$ scalar losses $L_i$. A fixed weighted sum already gives the model gradient $\sum_i w_i\nabla_\theta L_i$. Simply optimizing that same sum over unrestricted weights supplies $\partial L/\partial w_i=L_i$. Positive losses would drive every coefficient down.

Chen et al. identify Kendall, Gal and Cipolla as their closest comparison in Section 2. For Gaussian regression, write the latter's log variance as $s_i=\log \sigma_i^2$. Its contribution is $\tfrac12 e^{-s_i} L_i + \tfrac12 s_i$. Holding a positive loss fixed gives a stationary point at $e^{s_i}=L_i$. Thus the apparent inverse-loss rule is a fixed-loss calculation. A learned parameter follows an optimization trajectory. The authors use an approximation for classification and describe compensating for increasing overall weights through rate decay. [Uncertainty weighting, Section 3, Equation 7 and Appendix B](https://arxiv.org/pdf/1705.07115).

GradNorm keeps the linear model objective, measures actual gradients on a shared subset and trains the coefficients against a **different objective**. No noise likelihood is required. The coefficient sum stays fixed. This addresses one way the overall scale can drift. The size of the combined update can still change through direction, norm, optimizer history and the distribution of mass among tasks. Ordinary normalization of activations or clipping one combined gradient supplies none of the individual task measurements.

### Reading the method diagram

In [Figure 1](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf#page=3), one image passes through shared layers into depth, keypoint and surface-normal filters. The arrows back from the outputs carry task gradients. The extra feedback path changes the three loss coefficients. The green circles of equal size illustrate a special target. In [Algorithm 1](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf#page=4), the desired norms can differ, the optimizer may move only partway, and the new weights affect the **next** model update. The diagram does not specify which tensors at the branch point to use. Section 3.1 names shared parameters, usually the final shared layer.

## What was measured

### Changes of scale in a controlled problem

[Section 4](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf#page=4) and [Figure 2](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf#page=5) use a 250-dimensional input, four shared layers of width 100 with rectified linear activation and a separate affine 100-vector prediction for each task. The target generator shares a matrix $B$ across tasks and adds a fixed perturbation $E_i$ before the elementwise hyperbolic tangent.

$$
y_i(x)=\sigma_i\tanh((B+E_i)x).
$$

The two-task case sets the scales to 1 and 100. The ten-task diagram gives absolute scales of 48, 3, 54, 16, 9, 30, 52, 26, 47 and 81. The authors match initial model values and the data seed across comparisons. They choose $\alpha=0.12$. Small-scale tasks gain weight, especially the task at scale 3 in the ten-task plot. Through about 25,000 steps, uncertainty weighting initially descends quickly and GradNorm finishes lower on the plotted normalized errors. The upper right axis says training error while the title, caption and Section 4 describe test performance. Treat the intended evaluation as test loss ratios and the plotted labeling as inconsistent. The vertical ranges differ across panels.

The reported criterion adds test loss divided by starting loss across tasks. Normalizing the sum to 100% at the start also divides it by $T$ and multiplies by 100. Equivalence to weighting by inverse output variance requires proportional starting losses. Initial predictions and finite test samples can break that proportionality. A fair repeat would save the evaluation split's initial per-task errors separately and compare input-normalized or unit-normalized targets as a control. The paper changes output scale, which also changes gradient scale and fitting difficulty. It does not isolate those effects.

### Indoor scenes

[Sections 5–5.2 and Tables 1–2](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf#page=5) describe two versions of New York University Depth Dataset V2 (NYUv2). The segmentation version has 795 training and 654 test images with 13 semantic classes. The keypoint version adds video frames and flips, has about 90,000 images and uses a 90/10 split by scene. Here human room annotations replace unavailable segmentation labels, and an algorithm generates surface normals. Both use $320\times320$ inputs and $80\times80$ outputs.

A symmetric Visual Geometry Group 16-layer (VGG16) SegNet reuses max-pooling indices to upsample. A thinner residual network (ResNet) uses a modified 50-layer encoder and a shallow fully convolutional decoder with learned upsampling. These have about 29 million and 15 million parameters respectively. Sharing ends at the output layer. Cross-entropy supervises segmentation, squared error supervises depth and 48 Gaussian heatmaps, and a cosine objective supervises normals. The paper does not fully specify masks, heatmap construction or orientation handling.

The following triples are test errors, lower is better. The first component is root mean square depth error in metres. The middle component is either 100 minus intersection over union expressed as a percentage or keypoint error in percent. The last is the reported $1-|\cos|$ error. Each single-task row combines results from three separate networks.

| Dataset and backbone | Single tasks | Equal | Uncertainty | GradNorm Static | GradNorm, $\alpha=1.5$ |
|---|---|---|---|---|---|
| Segmentation, VGG16 | 1.038 / 70.0 / 0.169 | 0.944 / 70.1 / 0.192 | Unreported | 0.939 / 67.5 / 0.171 | 0.925 / 67.8 / 0.174 |
| Keypoints, ResNet | 0.725 / 7.90 / 0.155 | 0.697 / 7.80 / 0.172 | 0.702 / 7.96 / 0.182 | 0.695 / 7.63 / 0.156 | 0.663 / 7.32 / 0.155 |
| Keypoints, VGG16 | 0.689 / 8.39 / 0.142 | 0.658 / 8.39 / 0.155 | 0.649 / 8.00 / 0.158 | 0.638 / 7.69 / 0.137 | 0.629 / 7.73 / 0.139 |

Adaptive weighting improves all nine entries over equal weights in these comparisons. On the segmentation set the separate normals model has a lower error. Static weighting beats adaptive weighting for the middle and last columns of both VGG16 experiments, with a prior adaptive run charged to its cost. The tables give no seed dispersion or uncertainty bounds to establish equivalence to the best individual model. [Figure 6](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf#page=8) illustrates selected predictions from the different models, including better room layouts and segmentation boundaries in highlighted examples. These images give no frequency estimate.

For VGG16 with keypoints, depth error drops by about 4.4% relative to equal weighting. [Figure 3](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf#page=6) shows a higher late training error for depth and keypoints despite lower test error, while normals improve on both. Reduced overfitting is plausible. Reallocating effective training effort, changing head updates or finding better static scales could also produce this pattern. Compare fixed averages and a replay of the adaptive trajectory on an independently seeded run at matched updates. A replay that matches live adaptation would weaken the case for needing current-batch feedback.

### How much search was avoided

[Section 5.3 and Figure 4](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf#page=7) compare 100 VGG16 networks trained from scratch with uniformly sampled weights rescaled to sum to three. Each gets 15,000 steps of the usual 80,000. The reference is adaptive GradNorm at the same 15,000 steps. Points below its zero line show lower average relative performance, increasingly scattered at large Euclidean distances from the time-averaged coefficients. The supplied description does not settle the exact averaging window for the plotted distance. A finite random sample over a shortened schedule cannot establish a global optimum or the winning full-length static vector. Normalizing independent uniform draws also need not sample the simplex uniformly.

In [Figure 5 and Section 5.4](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf#page=7), increasing $\alpha$ from 1 to 1.5 widens the gap between the already higher weight for normals and the other two weights. The text reports depth weight below 0.02 at 1.75. [Supplement Figure 7](https://proceedings.mlr.press/v80/chen18a/chen18a-supp.pdf) plots average test gains against equal weights, peaking near 1.5. It omits VGG16 beyond 2 because of instability. The dashed ResNet curve reaches 3. The note about near-zero weights at 3 or above does not establish a shared cutoff. Use held-out development data for tuning in a new study. The figure itself reports test results and the paper gives insufficient detail to assess selection bias.

### A task can stall

[Figure 8 of the supplement](https://proceedings.mlr.press/v80/chen18a/chen18a-supp.pdf) and [Table 3](https://proceedings.mlr.press/v80/chen18a/chen18a-supp.pdf#page=2) cover approximately 10,000 training and 3,000 test faces. Five landmark pairs and four two-score classifiers give 18 outputs. At $40\times40$, $\alpha=0.3$ lowers reported gender and smile classification errors from 20.3% and 19.2% to 17.3% and 16.9% versus equal weights. At $160\times160$, a deeper network with $\alpha=0.2$ reports 14.4% and 15.4%, versus 18.6% and 17.4%. Resolution, architecture and exponent move together across these two experiments.

Mean landmark distance as a percentage of eye separation changes from 8.3 to 8.0 and from 6.8 to 6.5. The percentage above 10% changes from 27.4 to 25.0 and from 15.2 to 14.3. The authors flag the small differences. No variation is tabulated. Glasses and pose errors stay at 8.1% and 38.9% with majority predictions. A persistent residual can flag poor labels, missing information or a hard optimization problem. GradNorm cannot identify which one. Small coefficients alone also cannot establish how much a trained head contributed to shared parameters.

## Implement GradNorm

### Quantities and ownership

Let $\theta$ denote **all** trainable model parameters. Let $W$ denote the measured subset of shared parameters, called the probe below. Choose a fixed, ordered set of tensor identities. Flatten all its gradients with consistent coordinates and take one Euclidean norm per task. A probe using only a kernel and a probe including the bias are both possible but measure different quantities. A gradient with respect to features is different again. For an affine map $h=Wx$, the kernel gradient from one row is $(\nabla_h L)x^\top$. Even its norm depends on the input. With several rows, outer products can cancel.

For each task, freeze the positive starting loss $b_i$. Compute current unweighted losses $L_i$, their ratios $q_i$ and the relative inverse training rates $r_i$. A high $r_i$ means the task retains a larger fraction of its original loss. This compares levels since initialization, without estimating a time derivative.

$$
q_i=\frac{L_i}{b_i},\qquad
r_i=\frac{q_i}{T^{-1}\sum_j q_j},\qquad
a_i=\|\nabla_W L_i\|_2,\qquad
G_i=\|\nabla_W(w_i L_i)\|_2=|w_i|a_i.
$$

Take the mean of individual weighted norms, $\bar G=T^{-1}\sum_i G_i$. The target $H_i$ and auxiliary loss $J$ follow [Section 3.1](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf#page=2) and [Section 3.2, Equations 1–2](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf#page=3).

$$
H_i=\operatorname{stop}(\bar G r_i^\alpha), \qquad
J=\sum_i |G_i-H_i| .
$$

Here $\operatorname{stop}$ keeps the numerical value and cuts all gradient paths. Treat each coefficient as an independent scalar at this step. Neither the forward network nor the raw task losses depend on these scalars. With positive coefficients the derivative is therefore

$$
d_i=\partial_{w_i}J=a_i\,\operatorname{sign}(w_i a_i-H_i),
\qquad
g_\theta=\nabla_\theta\sum_i\operatorname{stop}(w_i)L_i .
$$

Choose zero as the subgradient at equality. Computing $a_i$ once and treating it as a number is exact here. No derivative of a model gradient with respect to the model is needed. Differentiating through the target mean instead subtracts $a_i T^{-1}\sum_j r_j^\alpha\operatorname{sign}(G_j-H_j)$ from $d_i$ away from ties. The difference can reverse a decision or erase a step. Differentiating $J$ into the model can introduce second derivatives. Minimizing the ordinary task loss over the coefficients adds the unwanted $L_i$ term.

For $\alpha=0$ the text defines equal targets, including when a current loss is zero. A positive exponent gives slower tasks higher targets, subject to the current norm. At $\alpha=1$ the targets sum to the current total norm. In general they do not. Do not rescale the targets after exponentiation. At a fixed nonzero common mean, matching them all exactly would require the mean of $r_i^\alpha$ to equal one. GradNorm is a moving objective.

### Data, features and losses

The following original pseudocode is a complete training design for a deterministic host. Standard matrix multiplication, stable log-softmax, pseudorandom draws, automatic differentiation and named host feature layers are primitives. Definitions needed by the caller appear inside the blocks. The scene variant accepts a specified trainable dense feature extractor and precomputed label maps. It does not claim to reproduce historical resizing or room geometry. The four-layer option is sufficient to run the vector design without a separate feature extractor.

```text
# All indices start at 1. A row has (unique object key, site, input, targets, valid).
# The row index p is (object key,site). T is the number of named tasks.
# Fields such as kind, width, theta, W and plan refer to the current model,
# state or specification. Configuration fields can omit the config prefix.
# A vector object has one site. For a dense image each site is an output pixel.
# Every prediction request supplies the vector or image and the ordered keys.
# Keep all sites of one object together. One object key occurs once per batch.
# Each task has a stable name, kind and width c. Input rows and labels share keys.
# Each valid target is a finite vector of width c, or a class in 1..c.
# "normal" has c=3 and a nonzero unit target. "class" has c>=2.
# "square" includes a scalar, a coordinate pair, a vector or heatmap channels.
# The mask is one bit per task and site. Invalid labels need not contain numbers.
# All real inputs and configured scalars must be finite. All widths are positive.
# Arithmetic is checked at each operation. Fail before using a nonfinite result,
# zero divisor, invalid power or unavailable derivative. Failure unwinds to caller.
# norm(v) uses max-absolute rescaling, returning zero for an all-zero vector.
# stop copies a value without retaining the gradient graph.

toy_data(scale[1..T], split_sizes, seed):
    B = normal_matrix(100,250, mean=0, standard_deviation=10, stream=seed.shared)
    for i in 1..T:
        E[i] = normal_matrix(100,250, 0,3.5, stream=seed.task[i])
    for split in (train, development, test):
        for k in 1..split_sizes[split]:
            repeat x = uniform_vector(250,-1,1,stream=seed.split[split]) until norm(x)>0
            x = x / norm(x)
            for i in 1..T:
                y[i] = scale[i] * tanh((B+E[i]) @ x)
            append ((split,k),1,x,y,all_true) to rows[split]
    return rows

# Parameters use independent recorded streams per layer and task.
# affine_init(f,c) returns a c by f matrix drawn independently from a
# zero-mean normal of standard deviation 1/sqrt(f), plus c zeros for bias.
# dense_host is a supplied differentiable encoder-decoder with fixed tensor names.
# It maps each image to [height,width,f], with one vector per output site.
# It has no stochastic layers or mutable statistics in this design.
# X holds each original input once together with its ordered site keys.
# F contains the trunk tensors including any fixed buffers. A and b are private heads.
# A model retains its spec, task names, signatures, frozen buffers and probe names
# on export. Only trainable tensors enter theta and the optimizer.
make_model(spec, seed):
    if spec.trunk == "vector":
        f = spec.input_width
        for k in 1..4:
            F[k] = affine_init(f,100)
            f = 100
        W = [F[4].matrix, F[4].bias]
    else:
        F = copy(spec.dense_host.initial_parameters)
        f,W = spec.dense_host.output_width, spec.dense_host.probe_names
    for i in spec.tasks:
        A[i],b[i] = affine_init(f,spec.width[i])
        if spec.kind[i] == "normal" and spec.initial_direction[i] supplied:
            require a finite unit vector of width 3 and spec.normal_min < 1
            b[i] = copy(spec.initial_direction[i])
    return (spec,F,A,b,W)    # W names existing tensors, without allocating copies

outputs(model,X,requested=model.spec.tasks):
    require nonempty list of distinct requested task names present in model.spec
    if model.spec.trunk == "vector":
        for row p:
            h[p] = X[p]
            for k in 1..4:
                h[p] = max(0, F[k].matrix @ h[p] + F[k].bias)
    else:
        for object o:
            map = dense_host(F,X[o])
            for site s of o: h[o,s] = map[s]
    for task i in requested and row p:
        z[i,p] = A[i] @ h[p] + b[i]
        if kind[i] == "normal":
            require norm(z[i,p]) > spec.normal_min > 0
            z[i,p] = z[i,p] / norm(z[i,p])
    return z    # keyed raw scores, unit vectors or regression outputs

totals(model,batch):
    z = outputs(model,batch.X)
    for task i:
        S[i],N[i] = 0,0
        for row p with valid[i,p]:
            y = target[i,p]
            if kind[i] == "square":
                S[i] += sum_j (z[i,p,j] - y[j])^2
                N[i] += width[i]
            if kind[i] == "class":
                S[i] -= log_softmax(z[i,p], axis=class)[y]
                N[i] += 1
            if kind[i] == "normal":
                S[i] += 0.5 * sum_j (z[i,p,j] - y[j])^2
                N[i] += 1
    return S,N

# A group is a predeclared list of disjoint batches forming one logical batch.
# S remains differentiable for training. Missing tasks in a part contribute zero.
losses(model,group):
    total,count = zeros(T),zeros(T)
    for part in group:
        S,N = totals(model,part)
        total += S
        count += N
    require all(count > 0)
    return total / count     # elementwise
```

For unit normals, half the squared distance equals $1-\cos$, a portable oriented training choice. Opposite unit vectors incur loss 2 even though the table's absolute-cosine metric would give zero error. Decide whether orientation is observable before transferring the method. Targets for heatmaps must include the intended zero background. Their channel mean is one task, so 48 maps do not get 48 votes in the progress mean. The example uses complete vectors at valid sites. Per-channel masks would require matching counts per scalar.

For the toy data, one independent implementation uses [a standard deviation of 10 for the shared matrix and a normalized uniform input](https://github.com/brianlan/pytorch-grad-norm/blob/975ee855bde691cd5a102823e2575fcec6469a20/dataset.py#L21-L50) and [a standard deviation of 3.5 for the perturbations](https://github.com/brianlan/pytorch-grad-norm/blob/975ee855bde691cd5a102823e2575fcec6469a20/train.py#L27-L31). Section 4 gives Gaussian notation without specifying the input distribution or resolving that convention for this reconstruction. Use disjoint streams for matrix draws, model initialization, training and evaluation. Share the target matrices across splits. A zero prediction against $(1,3)$ contributes squared sum 10 and count 2, hence loss 5. Combining it with three two-coordinate rows of zero error produces $10/8$. Simply averaging the two batch means would give 2.5.

### Select and measure shared parameters

```text
# theta is the full ordered list of distinct trainable model tensors.
# W is a nonempty ordered subset of theta shared on all task paths.
# Validate this structurally. A connected zero derivative is allowed.
# grad(scalar, parameters) returns partials from this graph, keeping it for other
# calls. It never writes to a model gradient buffer or constructs a second graph.
# At zero the rectified linear unit has derivative zero by convention.
# flatten joins tensors in declared order.
# b0 holds frozen unweighted losses. min_loss is a vector in each task's loss units.
# min_ratio is a dimensionless nonnegative threshold. min_weight is in [0,1).
# sign(0)=0. alpha>=0. All vector operations over tasks are elementwise.

measure(L,b0,w,W,alpha,min_loss,min_ratio):
    require all(b0 > min_loss) and all(L >= 0)
    if alpha == 0:
        powers = ones(T)
    else:
        q = stop(L) / b0
        require mean(q) > min_ratio
        r = q / mean(q)
        for i in 1..T:
            powers[i] = 0 if r[i] == 0 else r[i]^alpha
    for i in 1..T:
        a[i] = norm(flatten(grad(L[i],W)))
        G[i] = w[i] * a[i]    # require positive w on entry
    H = stop(mean(G) * powers)
    J = sum_i abs(G[i] - H[i])
    d = a * sign(G - H)
    return d,(a,G,H,J)

# config.schedule specifies peak>0, integer warmup>=0, factor in (0,1]
# and an ordered list of completed-step counts at which to multiply by factor.
rate(schedule,t):
    fraction = 1 if schedule.warmup == 0 else min(1,(t+1)/schedule.warmup)
    n = count(k in schedule.milestones where k <= t)
    return schedule.peak * fraction * schedule.factor^n

# zero_state(x) returns (zeros_like(x),zeros_like(x),0) for fields (m,v,n).
# beta1=0.9, beta2=0.999, epsilon=1e-8. Plain descent is a selectable control.
propose(x,g,O,eta,rule):
    require eta > 0
    if rule == "descent": return x - eta*g, (O.m,O.v,O.n+1)
    require rule == "Adam"
    n = O.n + 1
    m = beta1 * O.m + (1-beta1) * g
    v = beta2 * O.v + (1-beta2) * g^2
    require all(v >= 0)
    a = m / (1-beta1^n)
    b = v / (1-beta2^n)
    return x - eta * a / (sqrt(b) + epsilon), (m,v,n)

# cap is absent or strictly between 1 and T. tol is the allowed absolute
# error on the sum. min_sum>=0. Test candidate values in their storage precision.
normalize(raw,config):
    require all(raw > 0)
    mass = sum(raw)
    require mass > config.min_sum
    w = T * (raw / mass)
    if config.cap present and max(w) > config.cap:
        rho = (config.cap - 1) / (max(w) - 1)
        w = 1 + rho * (w - 1)
    require all(w > config.min_weight) and abs(sum(w)-T) <= config.tol
    if config.cap present: require max(w) <= config.cap + config.tol
    return w
```

The cap is an optional change derived below. With the cap absent, the only transformation of a valid proposal is the paper's normalization to $T$. The paper does not prescribe a positivity projection. For negative $w_i$ the norm would involve $|w_i|$ and the model would ascend that task's loss contribution. At zero, the norm has a kink for a nonzero probe gradient. Rejecting such candidates is a deliberate guard. Substituting a softmax would couple the derivatives even before normalization.

Use the same full logical batch for $L$, $a$ and the final model derivative. If a task's scalar probe gradients from two equally sized parts are $+2$ and $-2$, its combined norm is zero. Averaging norms gives 2 and changes the controller. In a distributed implementation combine counts, loss sums and **gradient vectors** with the same global denominators before taking norms. A worker missing a task supplies zero numerator and count. Every worker must agree to commit or reject. Splitting with live batch statistics or a new random mask changes the host computation. The code keeps the graphs until the final derivative. An equivalent memory tradeoff for this deterministic host is to sum derivatives of each part's numerators before dividing by the global counts and to recompute the same forward values for the ordinary derivative.

### One update, including rejection

```text
# state S contains model, w, frozen b0 or EMPTY, two optimizer states Ow and Om,
# t completed steps, sum_used, and an immutable configuration and input plan.
# plan[1..K] holds deterministic logical training batches. All arrays use copies.
# K>=1. Dynamic mode updates w. Fixed mode uses a supplied positive vector summing
# to T. Equal weighting is fixed with ones. W is resolved against S.model each step.
# A failed check or arithmetic error discards all private proposals. It returns
# FAIL(reason,S) to fit, including if a gradient or an optimizer square overflows.
# These examples use unscaled arithmetic, 64-bit floating point for reductions,
# coefficients and moments, and checked conversion to model storage precision.
# Validate every step's stored arrays and all derived quantities before use.

step(S,config):
    L = losses(S.model,plan[S.t+1])
    b0 = S.b0
    if config.mode == "dynamic":
        if b0 == EMPTY: b0 = stop(L)
        d,log = measure(L,b0,S.w,W,config.alpha,config.min_loss,config.min_ratio)
    loss = sum_i stop(S.w[i]) * L[i]
    g = grad(loss,theta)
    if config.mode == "dynamic":
        raw,Ow = propose(S.w,d,S.Ow,rate(config.weight_schedule,S.t),config.weight_rule)
    theta2,Om = propose(theta,g,S.Om,rate(config.model_schedule,S.t),config.model_rule)
    model2 = copy(S.model) with trainable tensors replaced by theta2 in declared order
    if config.mode == "dynamic":
        w2 = normalize(raw,config)
    else:
        w2,Ow,log = S.w,S.Ow,EMPTY
    if config.mode == "replay" and S.t+1 < K: w2 = config.trace[S.t+2]
    next = (model2,w2,b0,Ow,Om,S.t+1,S.sum_used+S.w,config,plan)
    require finite stored numeric fields, nonnegative second moments and valid dimensions
    require Om.n == next.t and (config.mode != "dynamic" or Ow.n == next.t)
    require abs(sum(next.sum_used) - T*next.t) <= config.total_tol
    return OK(next,(S.w,log))    # persist S.w per step only if a trace is requested

# Reference options are first, supplied and calibration. supplied is a positive
# task vector fixed before fitting. calibration uses only fixed training groups.
# Controller-specific fields need validation only in dynamic mode.
start(initial,config,plan):
    require known mode, valid task order, masks, schedules, plan and model dimensions
    require nonnegative tolerances and floors, T >= 1 and K >= 1
    w,b0 = ones(T),EMPTY
    if config.mode == "replay":
        require K saved pre-update vectors aligned by step, task name and units
        for v in config.trace: require all(v>0) and abs(sum(v)-T)<=config.tol
        w = config.trace[1]
    else if config.mode == "fixed":
        w = copy(config.fixed)
        require all(w > 0) and abs(sum(w)-T) <= config.tol
    else:
        require T >= 2, valid W, alpha >= 0 and min_weight < 1
        require config.reference in {"first","supplied","calibration"}
        if config.cap present: require 1 < config.cap < T
        if config.reference == "supplied": b0 = copy(config.supplied)
        if config.reference == "calibration":
            require pairwise disjoint training objects across calibration groups
            b0 = stop(losses(initial, concatenate(config.calibration_groups)))
        if b0 != EMPTY: require all(b0 > config.min_loss)
    return (copy(initial),w,b0,zero_state(w),zero_state(initial.trainable),0,zeros(T),config,plan)
```

In the pseudocode `zero_state` allocates two zero arrays shaped like its argument and a zero integer counter. Configuration fields used without a prefix come from the current call's configuration. All task arrays follow the model's task order. The controller and model use separate optimizer states. The example keeps the coefficient moments after rescaling the coefficients. Recreating an adaptive moment estimation (Adam) optimizer discards those moments. The paper specifies Adam for NYUv2 and leaves several implementation details open. The bias correction and constants above follow [Kingma and Ba, Section 2, Algorithm 1](https://arxiv.org/pdf/1412.6980).

An exactly zero $a_i$ makes $d_i=0$, even if $H_i>0$. Old momentum and the joint rescaling can still change $w_i$. A nonzero private derivative can still train the head. If every $a_i$ is zero, the auxiliary loss vanishes and supplies no new signal. Check actual graph connectivity, frozen layers and cancellation before changing $\alpha$. The implementation permits connected zeros and rejects absent derivatives.

For the mathematical limit, set minimum losses, ratio, mass and weight to zero and reject invalid denominators. For finite precision, estimate uncertainty in the initial losses from repeated training-only groups before setting minimum losses in their native units. Use an independently specified reference if a starting loss is indistinguishable from zero. For ordinary mean cross-entropy with $C$ classes, uniform probabilities imply $\log C$ as in Section 3.1, footnote 2. Class weights, sums or a strong pretrained head change its meaning. The controller with $\alpha=0$ bypasses the rate division, though this implementation still checks the saved references for consistent comparisons.

Choose sum tolerances from the representation and number of additions. For a short double-precision trial with $T\leq10$ and $K\leq80{,}000$, proposed absolute checks are $10^{-12}$ per coefficient sum and $10^{-4}$ on the accumulated sum. These are diagnostics, without evidence of an optimal threshold. Check near-zero weights against the planned proposal scale as well as representability. For instance, a coefficient at 0.01 can cross zero under an initial Adam step of roughly 0.025. If normal predictions can be near zero, set `normal_min` in the raw output units before training, for example $10^{-8}$ for order-one double-precision outputs. Treat a failure as a reason to inspect initialization and units. Do not silently replace a denominator with a constant.

### Training, static extraction, selection and prediction

```text
# A fixed input plan includes the order, grouping, transformed data or replay seeds,
# split identities and label conventions. Keep the original initial model immutable.
# At entry check task order and dimensions, parameter names and shapes, available
# masks, config, plan identity and all finite input values. Optional objects
# marked EMPTY are skipped. OK names the returned state S or next as indicated.
# A run takes a fixed K, with no early checkpoint search. Batch keys may repeat
# across steps. Model selection uses disjoint development objects with one pass each.
# Any error propagates to the current trial, which returns no candidate. Only
# committed states are resumable. A failed resume check leaves the input untouched.
# Each candidate has a unique run key, including its repetition. Phases get distinct
# keys. The checkpoint store verifies reads against a trusted immutable commit
# record. Refuse unverified or missing records before using any returned fields.
# An optional trace is a list of pre-update vectors indexed by phase and step.

fit(initial,config,plan,phase,resume=EMPTY):
    if resume == EMPTY:
        S = start(initial,config,plan)
        save immutable S atomically with initial identity under (phase,0)
    else:
        require verified committed record for (phase,resume.step)
        require matching immutable settings, dataset and initial identity
        S = copy of that stored state
        require 0 <= S.t == resume.step <= K and S.Om.n == S.t
        require finite tensors, correct shapes and nonnegative second moments
        require all(S.w>0) and abs(sum(S.w)-T)<=config.tol
        require abs(sum(S.sum_used)-S.t*T)<=config.total_tol
        if S.t == 0: require all(S.sum_used == 0)
        else: require all(S.sum_used > 0)
        if config.mode == "dynamic":
            require S.Ow.n == S.t and all(S.w>config.min_weight)
            if S.t == 1: require all(S.sum_used == 1)
            if config.cap present:
                require max(S.w) <= config.cap + config.tol
                require max(S.sum_used) <= S.t * config.cap + config.total_tol
            if S.t > 0 or config.reference != "first":
                require S.b0 present and all(S.b0>config.min_loss)
            else: require S.b0 == EMPTY
        else if config.mode == "replay":
            require S.w == config.trace[min(K,S.t+1)] and S.Ow.n == 0
        else: require S.w == config.fixed and S.Ow.n == 0
    while S.t < K:
        result = step(S,config)
        if result failed: return FAIL(result.reason,S)
        atomically save result.next and diagnostics under (phase,result.next.t)
            including S.w as trace[result.next.t] if config.record_trace
        S = result.next
    return OK(S)

# candidate.kind is "equal", "fixed", "adaptive", "replay" or "static".
# For replay, source_phase names an earlier completed fit with record_trace=true.
# Read an immutable trace in original order from that source. A different seed is
# allowed in the new fit. Never read weights from a later development evaluation.
# settings specify model schedule and rule, and controller options if needed.
# For a static run the pilot and fresh fit share initial values, plan and model rule.
train_candidate(initial,candidate,plan):
    cfg = copy(candidate.settings)
    require candidate.kind in {"equal","fixed","adaptive","replay","static"}
    if candidate.kind == "replay":
        cfg.mode = "replay"
        require verified completed source_phase with K steps and compatible task order
        cfg.trace = [stored trace[j] from candidate.source_phase for j in 1..K]
    else if candidate.kind in {"equal","fixed"}:
        cfg.mode = "fixed"
        if candidate.kind == "equal": cfg.fixed = ones(T)
    else:
        cfg.mode = "dynamic"
        pilot = fit(initial,cfg,plan,(candidate.run_key,"pilot"))
        if pilot failed: return FAIL
        if candidate.kind == "adaptive": return pilot.S.model
        average = pilot.S.sum_used / K
        require all(average > 0) and abs(sum(average)-T)<=cfg.total_tol/K
        cfg = copy(cfg)
        cfg.mode = "fixed"
        cfg.fixed = T * (average / sum(average))
    result = fit(initial,cfg,plan,(candidate.run_key,"fit"))
    if result failed: return FAIL
    return result.S.model

# The proposed development criterion uses unweighted losses in fixed units.
# scale[i]>0 and priority[i]>=0 are set before comparing candidates.
# At least one priority must be positive. upper[i] is an optional hard loss limit.
# Prediction requires input features and ordered object and site keys, no labels.
# Class ties use the smallest index. Failed prediction returns an error, no partial list.
predict(model,inputs,requested=model.spec.tasks):
    require unique object keys and unique site keys within each object
    if inputs empty: return []
    z = outputs(model,inputs,requested)
    answers = []
    for object key in requested order:
        record = empty mapping
        for site in original order and task i in requested:
            v = z[i,(key,site)]
            if kind[i] == "class":
                record[site,i] = (softmax(v), smallest_argmax(v))
            else: record[site,i] = v
        append (key,record) to answers
    return answers

select_and_predict(initial,candidates,plan,development,inputs,scale,priority,upper):
    require nonempty development and valid decision constants
    best = EMPTY
    for candidate in supplied order:
        M = train_candidate(initial,candidate,plan)
        if failed: record rejection and continue
        e = losses(M,development)      # one logical group, no gradient or update
        if invalid or any supplied upper bound exceeded: record rejection and continue
        score = sum_i priority[i] * e[i] / scale[i]
        if invalid: record rejection and continue
        if best == EMPTY or score < best.score:
            best = (score,candidate,M,e)
    if best == EMPTY: return NO_ELIGIBLE_MODEL
    answers = predict(best.M,inputs)
    return (candidate=best.candidate,errors=best.e,model=best.M,answers=answers)
```

In this example the object and site pair is the row index `p` even for a single vector. `smallest_argmax` chooses the smallest class index with the largest logit. Class outputs include probabilities and a class label. Regression outputs stay in the declared target coordinates. A scene head can return all 48 heatmaps as its prediction. Layout decoding and the historical percentage error require a definition of which room types, visibility masks and corner assignments are valid. Those details are outside the supplied algorithm. For a deployment that needs geometry, define a decoder and metric first, then replace the development criterion with that metric. Do not infer a geometric improvement from a lower heatmap loss alone.

The score above is one proposed screening rule. Fix units from task tolerances or a common training-only reference. Fix priorities according to application costs before looking at candidate scores. In the toy experiment one can use the untrained model's per-task losses on the same development set as denominators, provided they are positive, and use equal priorities. After choosing once, compute the analogous ratios on the untouched test set for reporting. The test set supplies no feedback to the controller. Two candidates with equal scores retain the earlier one. Give a hard requirement its own bound so a large unrelated gain cannot hide a failure.

This design resumes only a specific fit. Give each candidate, repetition and training phase its own checkpoint name so a static retraining cannot replace its pilot. Keep the unmodified initialization and all split and transformation identities. There are no hidden mutable buffers in the example. For a stateful host, a retry also needs a staged copy of normalization statistics, sampler position and random state. Rejecting only a weight update while committing a model, schedule or running-statistic change would implement another process. If limited precision requires scaling gradients, remove that scale before measuring or updating. On an overflow, discard both proposals and the staged reference, reduce only the numerical scale outside the model state and replay the same data under a bounded retry policy. The pseudocode chooses immediate rejection and a diagnostic over automatic retry.

### Hand checks through the caller

**Which gradient gets used?** Suppose two tasks begin with positive losses, $w=(1,1)$, and one shared scalar has derivatives $(1,-3)$. With the first batch as reference, both relative rates are 1. Both targets are 2. Then $J=2$, $d=(-1,3)$ and the model gradient is $-2$. Plain descent at weight rate 0.1 and model rate 0.01 proposes weights $(1.1,0.7)$ and raises the parameter by 0.02. The next weights are $(11/9,7/9)$. Using those immediately would give gradient $-10/9$ and a different model. A private parameter with derivative 4 in the second loss gets gradient 4 on this step, even though it is absent from the probe. Starting from zero moments with Adam, the same $d$ would instead give raw weights close to $(1.1,0.9)$, and model movement close to 0.01. The step size and optimizer matter.

**Why freeze the target?** On a later batch, take $q=(0.25,0.75)$, $w=(1,1)$, $a=(1,3)$ and $\alpha=2$. The rates are $(0.5,1.5)$ and the targets are $(0.5,4.5)$. The auxiliary loss is 2. With fixed targets the derivative is $(1,-3)$. Keeping the mean differentiable would add $(1,3)$, giving $(2,0)$. Plain descent at 0.1 then gives normalized coefficients $(9/11,13/11)$ in the intended path versus $(8/9,10/9)$ in the other. Identical current norms are insufficient to reconstruct the next update without the reference, exponent and detach rule.

**Which weights are exported?** If the first check is step one of a two-step pilot, the model uses $(1,1)$, then $(11/9,7/9)$. The static training run starts from the original parameters, zero optimizer moments and fixed weights $(10/9,8/9)$. The pilot's final proposal is never used by its model. Section 5.2 does not specify endpoints or burn-in. This convention gives one vote per successful model update. At inference, if a selected two-class head emits $(2,2)$ for object 17, the result under key 17 is probabilities $(0.5,0.5)$ and class 1 regardless of the average coefficient.

**Reject a broken update.** Changing the first check's weight rate to 0.4 gives a negative second proposal. The model candidate, tentative $b_i$, step number, moments and average accumulator all remain uncommitted. A finite gradient of order $10^{200}$ can have a finite scaled Euclidean norm but overflow on squaring in double-precision Adam. Checking the derivative alone is insufficient. If any optimizer moment overflows, no task gets a partial update. No mask or identity may silently disappear on retry.

## What the public implementations actually do

A repository title alone cannot establish provenance. The [publisher record](https://proceedings.mlr.press/v80/chen18a.html) links the two papers. The checks documented in sources did not establish an author-maintained release. These independently authored implementations illustrate why a versioned training path matters.

- [brianlan, `train_toy_example`](https://github.com/brianlan/pytorch-grad-norm/blob/975ee855bde691cd5a102823e2575fcec6469a20/train.py#L63-L150) multiplies the first returned shared derivative by the scalar coefficient. It overwrites the coefficient derivatives from the task loss with those of the auxiliary objective. The [model](https://github.com/brianlan/pytorch-grad-norm/blob/975ee855bde691cd5a102823e2575fcec6469a20/model.py#L65-L91) selects the fourth layer. Only its first parameter tensor enters the norm. One optimizer uses a common rate. The outer iteration currently receives one batch because the [dataset length](https://github.com/brianlan/pytorch-grad-norm/blob/975ee855bde691cd5a102823e2575fcec6469a20/dataset.py#L33-L34) is 100 and the batch size is 200. Increasing that length beyond 200 would overwrite the reference during the first outer iteration and normalize less often than the optimizer steps.
- [LucasBoTang, `gradNorm`](https://github.com/LucasBoTang/GradNorm/blob/a12e5d01245761dd83c743510e62906ec6274619/gradnorm.py#L49-L87) detaches the target and again takes the first returned tensor. It rebuilds both the coefficient parameter and its Adam optimizer after normalization. It creates a differentiable gradient graph, clears the coefficient optimizer and then runs an unrestricted auxiliary backward pass before stepping the network. Since [PyTorch accumulates derivatives in graph leaves](https://docs.pytorch.org/docs/main/generated/torch.autograd.backward.html), model parameters can receive extra derivatives wherever those gradient norms depend on the model. For $L(\theta)=\theta^2/2$ and positive $\theta,w$, the norm is $w\theta$. Away from a tie that task alone could add $\pm w$ to the ordinary $w\theta$ derivative. Limiting the auxiliary derivative to the coefficients avoids that path.
- [LibMTL, `GradNorm.backward`](https://github.com/median-research-group/LibMTL/blob/4336804847eaa5e0b924b743d76beec7ac3fdc97/LibMTL/weighting/GradNorm.py#L21-L49) uses equal weighting in the first epoch and then a scaled softmax over trainable scores. Its denominator comes from the [first epoch buffer](https://github.com/median-research-group/LibMTL/blob/4336804847eaa5e0b924b743d76beec7ac3fdc97/LibMTL/trainer.py#L247-L289). Its [gradient helper](https://github.com/median-research-group/LibMTL/blob/4336804847eaa5e0b924b743d76beec7ac3fdc97/LibMTL/weighting/abstract_weighting.py#L37-L122) can use shared parameters or summed representation derivatives. With [the default encoder parameter scope](https://github.com/median-research-group/LibMTL/blob/4336804847eaa5e0b924b743d76beec7ac3fdc97/LibMTL/architecture/abstract_arch.py#L57-L65) and separate private heads, it rebuilds the shared gradient after raw per-task backward calls. Private heads retain their unweighted derivatives on that path. With a coefficient of 0.2 and a private derivative of 5, this gives 5 where Algorithm 1 gives 1. For softmax scores $u$, the derivative becomes $\partial J/\partial u_i=w_i(d_i-\sum_j w_jd_j/T)$. A small coefficient now attenuates its own score gradient.

These differences can be evaluated separately. On a common saved state, check $b_i$, each tensor in the probe, $a_i$, $G_i$, the detached targets, the model and coefficient derivatives, and the second optimizer step. A first-step comparison alone cannot reveal a lost moment.

## Adopt, adapt and evaluate

### Choose a task definition before turning the controller on

For comparable regression tasks, try the toy case with $T=2$, scales $(1,100)$, output width 100 and the vector trunk. For a second trial, use the ten absolute scales above as positive values. This reproduces the visible scales, without recovering the signs or the original random stream. If scaling is purely a choice of units, compare against direct unit conversion with an inverse conversion at prediction. Ratios $q_i$ cancel a fixed positive multiplier of a loss, but its gradients and weight updates still change. An additive loss offset can alter $q_i$ while leaving every model derivative unchanged. A loss with a negative optimum or arbitrary zero needs a defensible reference and lower bound before using fractional progress.

For aligned indoor scenes, reuse the common decoder and attach output maps at each shared site. Use a scalar for depth, three components for a normal and either 13 logits for classes or 48 squared-error channels for annotated corner maps. Keep one entry per task. For facial landmarks, a vector host can have five width-two square heads and four two-logit heads. That is one way to match the nine-task description, conditional on a valid binary label mapping. The supplement does not specify how all poses become two scores. Pooling five landmarks into one loss would change $T$, the averaging of progress and the scale of the network gradient. Neither host should transfer the learned scene coefficients to a face task.

A different proposed use is a fixed-dimensional sensor reading with an observed machine state and a continuous quantity. The same observation key supplies one class target and one scalar. Keep acquisition sessions disjoint across splits. Inspect whether the continuous signal plateaus at measurement noise before using its residual as a demand for weight. In contrast, two independent models with no common trainable parameter have no shared probe. A single fused prediction with one label and no defensible separate task losses also lacks the required signals. Computing individual input-branch confidences would define a different problem.

### Preserve the retained outputs when changing the task set

A simple conversion adds or removes private heads while leaving the shared feature map untouched. Copy by stable name and require matching input transforms, class order, target units, feature width, output grid and loss conventions for every retained head. A new class order needs an explicit remapping or a fresh head. Keep preprocessing fixed. The following design rejects incompatible copies and restarts optimization. It deliberately holds any inherited normalization statistics fixed.

```text
# Random streams are keyed by layer or task name so task reordering preserves draws.
# spec.trunk_signature includes feature graph, transforms, dimensions, fixed buffers
# and site resolution. head_signature includes output semantics, label order,
# head-specific processing, loss convention and any normal_min threshold.
# A frozen buffer is copied with its value. It has no gradient or running update.
# old is an optional exported prediction model only. The new run has fresh state.
convert(old,spec,seed):
    model = make_model(spec,seed)
    if old == EMPTY: return model
    require old.trunk_signature == spec.trunk_signature
    model.F = copy(old.F)
    for i in spec.tasks:
        if i in old.tasks:
            require old.head_signature[i] == spec.head_signature[i]
            model.A[i],model.b[i] = copy(old.A[i]),copy(old.b[i])
    require correct tensor identities, finite values and matching task count
    return model

# training_order[1..K] lists nonempty batches of row keys from rows.train.
# For the toy call use a vector spec with input_width=250 and T square heads
# of width 100. Each vector key includes the unique site 1.
toy_trial(scale,split_sizes,data_seed,spec,seed,training_order,candidates):
    rows = toy_data(scale,split_sizes,data_seed)
    initial = convert(EMPTY,spec,seed)
    for t in 1..K: plan[t] = [rows.train[training_order[t]]]
    units = losses(initial,[rows.development])
    require all(units>0)
    selected = select_and_predict(initial,candidates,plan,[rows.development],
                                  rows.test.X,units,ones(T),no_bounds)
    if selected == NO_ELIGIBLE_MODEL: return selected
    # Optional evaluation after selection. The predictor never receives labels.
    base = losses(initial,[rows.test])
    require all(base > 0)
    ratios = losses(selected.model,[rows.test]) / base
    return selected,ratios,sum(ratios),100 * mean(ratios)

# General caller for a fresh dense model or a converted model. The task list in
# the new plan, reference policy and validation constants matches the new spec.
transfer_trial(old,spec,seed,candidates,plan,development,inputs,units,priority,upper):
    initial = convert(old,spec,seed)
    if old != EMPTY:
        retained = [i for i in spec.tasks if i in old.tasks]
        if retained nonempty:
            sample = plan[1][1].X
            require predict(initial,sample,retained) == predict(old,sample,retained)
    return select_and_predict(initial,candidates,plan,development,inputs,units,priority,upper)
```

If a two-task model loses task B and gains task C, a request for retained task A alone returns the same predictions on inputs where A was defined. Its affine tensor and every shared operation are unchanged. B is absent from the objective, and C has a new independent matrix. If a new unnormalized regression head were exactly zero, its bias and matrix could learn on the first step with a nonzero residual and nonzero features. Its contribution through $A_C^\top\nabla_{z_C}L_C$ to shared features would vanish. Independent small random entries allow the contribution immediately and break symmetry across outputs. They can still give a weak or noisy probe, especially on sparse labels.

This preservation applies to the retained subset. Suppose the shared feature is zero and the new task needs a unit normal. Even a random matrix produces a zero raw vector with a zero bias. A full request fails the norm check, as does training even on an unlabeled site because normalization precedes masking. A request for the old regression output alone still works. Inspect these failures before training. If zero features are legitimate, a separate trial can initialize the new normal bias to a nonzero unit direction, check every norm again and compare directional bias on held-out data. The code keeps the strict check.

At the first update, all active heads and trainable trunk tensors can change. The old model's prediction equality then ends in general. With all losses and features unchanged, switching from equal weighting to the first dynamic step preserves the ordinary gradient. It also preserves the first model update if model moments, step count, data and learning rates agree. A restart from a trained checkpoint in the example resets both groups, so compare it with a **matched restart**. Recheck each retained task after training and after exporting the chosen model. Do not silently reuse the old reference, accumulated weights or moments across a task change.

### Settings and a discriminating comparison

[Sections 4, 5.1 and 5.4](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf#page=5) provide starting evidence. The scene runs use batch size 24 across four Titan X graphics processors, a network learning rate of $2\times10^{-5}$ and a reported coefficient rate of 0.025. The network rate decays by a factor of 0.2 every 6,000 steps through 20,000 on segmentation or every 25,000 through 80,000 on keypoints. Adam is used. The source leaves the exact coefficient decay, warmup, moment settings and weight decay unclear. The algorithmic exponent is only one of the choices needed to implement this scheme.

For a matching scene setup, use those network milestones, an initially constant coefficient rate and zero warmup as a reconstruction. Use no added weight decay or clipping in either group. Monitor coefficient proposals on the first batches. If a proposal crosses zero or weight oscillations dominate while the model remains stable, repeat with a controller rate five times smaller, then reduce $\alpha$ if the target separation itself is extreme. Compare $0$, $0.5$ and $1.5$ to separate common-scale equalization from strong progress feedback. Under a limited budget start with the task-matched exponent and equal weights. The alternatives and factor of five are trial settings. Near a small coefficient, even a tenth of the original rate may be too large.

On the vector toy task a portable first trial uses 25,000 updates, batch size 100, an Adam peak of $10^{-4}$ in both groups, constant rates and no warmup. The horizon follows Figure 2. The effective batch and rates come from [the independent two-task training loop](https://github.com/brianlan/pytorch-grad-norm/blob/975ee855bde691cd5a102823e2575fcec6469a20/train.py#L21-L44) and [its dataset length](https://github.com/brianlan/pytorch-grad-norm/blob/975ee855bde691cd5a102823e2575fcec6469a20/dataset.py#L33-L34), outside the historical recipe. Choose $\alpha=0.12$ for similar target functions. If one task dominates despite a persistent large signed residual in its norm, check the probe first and then compare a factor of two increase in controller rate while tracking the minimum proposal.

For a new domain, retain a stable equal-weight network schedule, including warmup, duration and rate decay. If none exists, choose one on the development criterion before interpreting controller effects. For a comparable small vector host, a proposed screen brackets $10^{-4}$ by a factor of three each way. If early training is unstable, compare a lower peak and a linear warmup over the first 5% of updates. If validation still improves at the horizon, repeat both methods with twice the steps and proportionally later decay milestones. For a converted checkpoint, include a smaller model peak to protect retained features. A new head that cannot fit on that schedule warrants a separate head-rate trial before attributing failure to weighting. All proposed ranges require data-specific validation.

Evaluate three distinct questions. First compare retained predictions immediately after conversion. Next compare the same model recipe, inputs and update budget under fixed equal, adaptive and fixed average weights. Finally allocate comparable tuning compute to each route, account for all pilots and repeat selected comparisons with matched initializations across independent seeds. Include a per-task uncertainty estimate and any hard requirement. A stronger comparison against uncertainty weighting includes its own learning-rate tuning. To distinguish online feedback from a schedule effect, store the pre-update vectors $w(t)$, then use the vector for each matching step in a new model run with weight learning disabled. This tests a schedule derived elsewhere. Poor results after limited tuning cannot by themselves locate the cause.

## Limits and two changes worth testing

### Stabilize the starting reference

The first batch can be atypically easy. For instance, suppose task 1 has mean loss 0.01 on one label and 1 on nine other labels. A first reference of 0.01 gives ratio 50 at a current loss of 0.5. With the proposed calibration option in `start`, summing both groups before division gives a reference of 0.901 and ratio about 0.555. If task 2 has ratio 1, task 1 moves from above to below the mean. Averaging the two group means would give 0.505 and a different target.

Use calibration when the first references vary materially across admissible training groups. As a small trial, pool four representative fixed groups with nonzero total support per task. Keep parameters, masks, preprocessing and host state fixed. Pass `reference="calibration"` to the same training caller. This adds four group forwards before optimization and one vector of retained references. It can underrepresent rare conditions or change the first target even when initialization is stable. Compare first-batch, theory-based and pooled starts for stability of ratios, failures and held-out outcomes over matched data orders. Prefer the simplest one that meets the decision criteria. [LibMTL](https://github.com/median-research-group/LibMTL/blob/4336804847eaa5e0b924b743d76beec7ac3fdc97/LibMTL/weighting/GradNorm.py#L24-L49) also uses a longer reference period, but its model changes during that epoch.

### Limit how much weight a stalled task can absorb

When a required task plateaus despite a nonzero probe, first check validity masks, label quality and a separate model's performance. Excluding tasks can silently change the required output. The optional `cap` in `normalize` keeps all heads in the objective. If an updated normalized vector $v$ exceeds the maximum $c$ with $1<c<T$, shrink its deviation from all ones by $\rho=(c-1)/(\max_i v_i-1)$. The new sum is $T$ and the largest weight equals $c$ in exact arithmetic. Inactive caps preserve the original coefficients. This proposal still rejects a nonpositive raw update and does not erase Adam history.

For $T=3$ the proposed trial cap of 1.5 changes $(2.4,0.4,0.2)$ into approximately $(1.5,0.786,0.714)$. The current model gradient is unchanged. On the next batch a private derivative of 2 on the first task is weighted to 3 instead of 4.8. The bound costs one reduction and one vector pass per step. It pulls all tasks closer to equality, which may starve a genuinely difficult task of useful emphasis. Compare uncapped weighting, lower $\alpha$ and the cap at matched compute. Reject the cap when it only flattens the traces or hurts a required task. The supplement's suggestion to exclude stalled tasks from the coefficient update during training remains a different, untested intervention.

### When another method addresses the actual constraint

- Opposite gradients $(1,0)$ and $(-1,0)$ have equal norm and can cancel at equal weights. Matching their norms cannot create a common descent direction. If conflict occurs frequently, inspect task dot products and compare [Project Conflicting Gradients, Section 2.3](https://arxiv.org/pdf/2001.06782). It removes a component when a dot product is negative. Even projection can give zero for exact opposites.
- If per-task probe passes dominate cost, [Dynamic Weight Average, Section 4.1.3](https://openaccess.thecvf.com/content_CVPR_2019/papers/Liu_End-To-End_Multi-Task_Learning_With_Attention_CVPR_2019_paper.pdf#page=5) uses successive epoch loss ratios and temperature-scaled softmax weights. It loses the measured norm and changes the time reference. [Section 4.1.4](https://openaccess.thecvf.com/content_CVPR_2019/papers/Liu_End-To-End_Multi-Task_Learning_With_Attention_CVPR_2019_paper.pdf#page=6) explains why the authors omitted GradNorm from their architecture comparison.
- If the concern is deterioration on held-out data, [Gradient-Blending](gradient-blending-2020-multimodal-training.md) measures a different signal through isolated probes. If different modalities share a single classification loss, [On-the-fly Gradient Modulation with Generalization Enhancement](ogm-ge-2022-multimodal-gradient-modulation.md) acts on encoder gradients using branch scores. Both require their own assumptions. A stalled task alone establishes neither.

### Cost and evidence gaps

A complete adaptive step takes one ordinary host forward per logical batch, $T$ derivative queries back to the shared probe, one full weighted backward pass, both optimizer proposals, checks and coefficient normalization. With $P$ model parameters and $p$ probe coordinates, streaming the probe queries adds $O(p+T)$ numeric workspace beyond model, graph and ordinary backward storage. Keeping all vectors would cost $O(Tp)$. Adam keeps two moment arrays per parameter group. Staging a recoverable update adds $O(P+T)$ temporary state. Holding all parts' graphs costs the sum of their activation storage. A distributed design also has to combine up to $Tp$ probe values per update. The current code is single-process. A replay schedule requires $KT$ coefficients if all are saved. Static extraction itself needs only an accumulated vector, plus another full training run if the average is used.

Add immutable inputs or replay seeds, original and selected models, checkpoint writes, development forwards and per-task labels to the budget. Toy target generation stores one shared and $T$ private $100\times250$ matrices. Deployment uses the shared forward and requested heads, with no references, probes, loss weights, auxiliary loss or optimizer. Section 3.1 reports about 5% extra training time for a last-shared-layer probe on NYUv2, and Section 5.1 reports 30 frames per second on one graphics processor for inference. Neither number predicts this reconstruction's cost.

The source code for the original experiments, exact probe tensor identities, toy sampling protocol, precise loss reductions, optimizer conventions, coefficient averaging endpoints, class mappings, geometric decoding and run variation remain only partly resolved. The reference and cap experiments, checkpoint conversion and tuning plans are proposals. Their benefits remain unmeasured.

## Review status

A document review cannot establish training success or a gain on another task.
