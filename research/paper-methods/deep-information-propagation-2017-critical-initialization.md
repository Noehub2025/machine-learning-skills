# Deep Information Propagation — choosing an initialization for a deep, plain network

Samuel S. Schoenholz, Justin Gilmer, Surya Ganguli and Jascha Sohl-Dickstein, International Conference on Learning Representations (ICLR), 2017. The supplied 18-page arXiv v2 is dated April 4, 2017 and bears the conference publication header. [Supplied paper and appendices](https://arxiv.org/pdf/1611.01232v2) · [Conference edition](https://openreview.net/pdf?id=H1W1UN9gg)

## Conclusion and scope

A deep, randomly initialized dense network can keep each input's activation variance stable while losing the differences between inputs. Schoenholz and colleagues estimate **how many layers it takes to lose an initial difference in pairwise correlation**. For wide networks with independent Gaussian weights and tanh activations, this depth scale grows near the boundary between ordered and chaotic signal propagation. Independent dropout masks shorten it even when the expected squared magnitude of a single backward gradient is stable.

Use this calculation to choose candidate initialization variances for a plain feedforward network, then compare finite candidates on the actual task. The study measures random networks at initialization and relates their behavior to finite training runs. Its empirical rule of roughly six correlation depth scales does not establish a universal maximum trainable depth. [Paper, §§2–5](https://arxiv.org/pdf/1611.01232v2)

## Method coverage

| Quantity | Decision it informs |
| --- | --- |
| Per-input variance $q$ | Check whether preactivations shrink, explode or approach a nonzero fixed point. Its relaxation time describes the loss of information about an input's initial magnitude. |
| Cross-input covariance $s$ and correlation $c$ | Measure whether initially different similarities still differ after many layers. A nonzero limiting correlation below one can still erase the **initial** distinction. |
| Correlation multiplier and depth scale $\xi_c$ | In the no-dropout network, classify the fixed point at $c=1$. At the attracting fixed point, estimate how many layers attenuate a small displacement by a factor $e$. |
| Backward variance and covariance | Diagnose attenuation or amplification of gradients and the loss of alignment between two examples under the paper's additional approximation. |
| Finite training curves | Select candidate weight/bias variances, instantiate finite models, and distinguish their ability to fit training data from held-out accuracy. |

## Construction and development

Poole and colleagues derived a Gaussian mean-field description of how one or two inputs propagate through wide, untrained networks, and located the order-to-chaos transition. Schoenholz and colleagues expand the variance and correlation maps around their fixed points, derive depth scales, extend the forward analysis to dropout and relate it to backpropagation and measured trainability. In this literature, “chaotic” means nearby inputs can initially separate under the random layer map. It does not imply that all correlations go to zero. An initialization can preserve the *average* squared gradient while still strongly distorting particular directions. Later work on **dynamical isometry** studies the stronger condition that the input–output Jacobian's singular values concentrate near one. [Poole et al.](https://proceedings.neurips.cc/paper/2016/file/148510031349642de5ca0c544f31b2ef-Paper.pdf) · [Paper, §§2–4](https://arxiv.org/pdf/1611.01232v2) · [Pennington et al.](https://research.google.com/pubs/archive/46341.pdf)

Each dense layer uses a fresh matrix shared by all examples. Independent entries have mean zero and variance $s_w/N_\mathrm{in}$, where $s_w=\sigma_w^2$ and $N_\mathrm{in}$ is the number of incoming features. Each output bias is drawn once with variance $s_b=\sigma_b^2$ and is shared across examples. The mean-field model replaces a pair of preactivations at one output coordinate by a centered jointly Gaussian pair $(u,v)$. The activations can have nonzero mean. The covariance of the next **centered random preactivations** therefore uses the uncentered activation product $\mathbb E[\phi(u)\phi(v)]$. Centering the activations inside this product gives a different model. [Paper, Eqs. 1–5](https://arxiv.org/pdf/1611.01232v2)

## What the diagrams establish

- Figures 1–2 show the phase diagram for tanh and the decay of variance and correlation residuals against depth. The nearly straight lines on semilog axes motivate an exponential approximation **near** an attracting fixed point. In Figure 2, fitted scales come from iterating the Gaussian maps and are compared to the linearized prediction. The variance scale stays finite in the illustrated settings, while the correlation scale peaks sharply.
- Figure 3 uses $\rho$ as the **keep** probability. Its correlation-map curves at 0.95 and 0.9 fall below one at an input correlation of one. Across the displayed sweep down to 0.8, lowering the keep probability rounds the divergence into a finite peak. This comparison uses independent masks across examples.
- Figure 4 plots squared weight-gradient norms by layer on a logarithmic vertical scale for a random 240-layer, width-300 network on handwritten-digit inputs. Small weight variances give small gradients near the input, large variances produce the reverse trend. The fitted and predicted scales separate closest to criticality.
- Figures 5–6 are training-accuracy maps over depth and weight variance. Red denotes higher training accuracy; the dashed curves mark multiples of $\xi_c$. The overlays labeled $6\xi_c$ are sixfold despite a conflicting word in §5. Appendix Figures 7–8 compare 45, 304, 2,048 and 13,780 updates on the handwritten-digit task. The visibly trainable region changes with optimizer and available steps. [Paper, Figures 1–8](https://arxiv.org/pdf/1611.01232v2)

## Evidence and possible causes

The authors swept 10–300 layers and $s_w=1$–4 at $s_b=0.05$ for plain dense networks. They used the MNIST digit and CIFAR-10 object-classification datasets. For stochastic gradient descent (SGD) their grid search selected $10^{-3}$ up to roughly 200 layers and $10^{-4}$ deeper; for RMSProp, an optimizer that tracks squared gradients, they used $10^{-5}$. The search ranged from $10^{-6}$ through $10^{-2}$ in factors of ten. The four panels of Figure 5 respectively show 200 MNIST SGD updates, 2,000 CIFAR-10 SGD updates, 14,000 MNIST SGD updates, and 300 MNIST RMSProp updates. They report runs that fit the training data completely, with test accuracies of 98% on MNIST and 55% on CIFAR-10. These are examples of fitting under the study's conditions, not scores reached by every point in the heatmaps. [Paper, §§4–5](https://arxiv.org/pdf/1611.01232v2)

With keep probabilities 0.99, 0.98 and 0.94, the empirical trainable region had a finite upper envelope, of order 100 layers or less in the illustrated runs. Forward single-input variance rescales as if $s_w$ had increased by $1/\rho$, but independent masks do not similarly multiply the pairwise covariance. This breaks the perfect-correlation fixed point and helps distinguish paired signal loss from stabilization of one gradient magnitude. The experiment changes regularization as well as signal propagation. A later dropout analysis challenges a depth prediction based on $\xi_c$ alone: it reports different boundaries under longer runs and alternative learning rates and obtains different behavior when forward and backward weights are actually shared. Neither study turns a fitted multiplier into an architectural law. Compare actual forward correlations, backward alignment and performance at matched update counts before rejecting a candidate. [Paper, §§3.1 and 5](https://arxiv.org/pdf/1611.01232v2) · [Later dropout study, §§4–5 and Figure 7](https://arxiv.org/pdf/1912.09132)

## Implement the method

### Propagate one pair of inputs

Inputs are nonnegative variances $s_w,s_b$, a keep probability $0<\rho\le1$, a smooth activation $\phi$ (tanh in the main experiments), and normalized standard-normal quadrature nodes $z_i$ and positive weights $p_i$ with $\sum_i p_i=1$. The one-dimensional rule approximates $\mathbb E[f(Z)]$ by $\sum_i p_i f(z_i)$. The independent two-dimensional rule uses products $p_ip_j$. $a,b$ are preactivation variances and $s$ their covariance. Require nonnegative variances and $|s|\le\sqrt{ab}$; allow only roundoff-sized clipping. Each state refers to the joint distribution **before** the next nonlinearity. All callers use one schedule $P[1],\ldots,P[H+1]$ for $H\ge1$ hidden affine maps followed by one finite readout. Each entry is the triple $(s_w,s_b,\rho)$ for the map and its **incoming** mask. Widths are indexed $N_0$ for raw input through $N_{H+1}$ for output. Broadcasting one triple recovers a homogeneous model. Omit input or readout dropout by setting that entry’s keep probability to one. The readout is used in the finite model, while the hidden-moment trace stops at $H$.

~~~
pair_step(a,b,s,sw,sb,rho):
    require a>=0, b>=0 and abs(s)<=sqrt(a*b) up to roundoff
    if a==0 or b==0:                  # zero covariance, one or both coordinates deterministic
        left = sum_i p[i]*phi(sqrt(a)*z[i])^2
        right = sum_i p[i]*phi(sqrt(b)*z[i])^2
        cross = sum_i p[i]*phi(sqrt(a)*z[i])*phi(sqrt(b)*z[i])
        return sw*left/rho+sb, sw*right/rho+sb, sw*cross+sb
    c = clamp(s/sqrt(a*b),-1,1)
    left = 0; right = 0; cross = 0
    for i in nodes:
        u = sqrt(a)*z[i]
        left += p[i]*phi(u)^2
        right += p[i]*phi(sqrt(b)*z[i])^2
        for j in nodes:
            v = sqrt(b)*(c*z[i]+sqrt(max(0,1-c*c))*z[j])
            cross += p[i]*p[j]*phi(u)*phi(v)
    return sw*left/rho+sb, sw*right/rho+sb, sw*cross+sb

first_moments(x,y,entry):
    sw,sb,rho = entry
    d = length(x); require d==length(y) and d>0
    return (sw*dot(x,x)/(rho*d)+sb, sw*dot(y,y)/(rho*d)+sb, sw*dot(x,y)/d+sb)

pair_trace(x,y,P):
    H = length(P)-1; require H>=1
    a,b,s = first_moments(x,y,P[1]); history = []
    for layer=1..H:
        if min(a,b)<=0 or any_nonfinite(a,b,s): return "undefined",history
        history.append((a,b,s,clamp(s/sqrt(a*b),-1,1)))
        if layer<H: a,b,s = pair_step(a,b,s,components_of(P[layer+1]))
    return "valid",history

conditional_trace(x,y,P,draws):
    # Each draw contains two independent Bernoulli(rho) input masks and a probability.
    # Enumerate all outcomes for small d, or use independent draws of equal weight.
    sw,sb,rho = P[1]; H = length(P)-1; require H>=1 and sum(draws.weights)==1 up to roundoff
    totals[1..H] = zero triples
    for mx,my,weight in draws:
        a,b,s = first_moments(x*mx/rho,y*my/rho,(sw,sb,1))
        for layer=1..H:
            totals[layer] += weight*(a,b,s)         # include zero coordinates and zero triples
            if layer<H: a,b,s = pair_step(a,b,s,components_of(P[layer+1]))
    history = []
    for a,b,s in totals:
        if min(a,b)<=0 or any_nonfinite(a,b,s): return "undefined",history
        history.append((a,b,s,clamp(s/sqrt(a*b),-1,1)))
    return "valid",history
~~~

For identical deterministic inputs of unit mean-square size, $s_w=1,s_b=0,\rho=1/2$, the first variances are 2 and the covariance is 1. The first correlation is $1/2$, despite equal inputs. Without dropout it is 1. One mask shared **between** the two evaluations would also yield correlation 1. These first moments are exact over masks and weights. With finite or highly concentrated raw inputs, the same input mask affects all downstream units, so treating the result as a single Gaussian for the next nonlinear map can fail even at infinite hidden width. With one input coordinate, the resulting random variable is zero with probability one half and $2Z$ otherwise, for standard normal $Z$. Its fourth moment is 24, whereas a Gaussian of variance 2 gives 12. Use the Gaussian closure when the squared masked norms and mutual inner product concentrate. Otherwise condition on the sampled first masks, use the masked/scaled inputs in the first affine calculation with keep probability one, use the degenerate branch of `pair_step` whenever a conditional variance is zero, and average the unnormalized moments before forming correlations. In the one-coordinate example the four equally likely first-layer triples are $(0,0,0)$, $(4,0,0)$, $(0,4,0)$ and $(4,4,4)$. Their average gives $(2,2,1)$ and hence correlation $1/2$. At the next layer a dropped coordinate contributes $\phi(0)$, including when both coordinates were dropped. Direct finite-network probes provide a second check. A mask is shared across a layer's output units for a given input feature, as in Eq. 10. Independent masks are attached to different examples, not separately to every connection. [Paper, Eqs. 3–4 and 10–13](https://arxiv.org/pdf/1611.01232v2)

### Estimate fixed points, slopes and depth scales

Inputs use the preceding Gaussian rule and the same layer parameters at every hidden layer. Define $Q(q)=(s_w/\rho)\mathbb E[\phi(\sqrt q Z)^2]+s_b$. At an equal positive variance $q_*$ use $C(c)=[s_w\mathbb E(\phi(u)\phi(v))+s_b]/q_*$, with $u=\sqrt{q_*}Z_1$ and $v=\sqrt{q_*}(cZ_1+\sqrt{1-c^2}Z_2)$. Expectations use the nodes above. Supply a positive convergence tolerance, a finite iteration cap, and a nonidentical seed correlation such as 0.6. A tolerance classifies numerical resolution; it cannot prove an exact divergence. An optional exact certificate specifies whether a slope is one by analytic derivation for these parameters, independently of rounded quadrature. Without that certificate an estimate indistinguishable from one at the declared tolerance is unresolved. The following selection targets the positive fixed variance and attracting nonnegative correlation of the tanh examples with $s_b>0$.

~~~
fixed(map,x,tol,cap):
    for step=1..cap:
        y = map(x)
        if not finite(y): return unresolved
        if abs(y-x)<=tol and abs(map(y)-y)<=tol: return y
        x = y
    return unresolved

scales(sw,sb,rho,tol,cap,exact_critical=false):
    q = fixed(Q,0.8,tol,cap)
    if q is unresolved or q<=0: return unresolved
    chi = sw*E(phi_prime(sqrt(q)*Z)^2)               # c=1 slope for rho=1
    if rho==1 and exact_critical: c = 1
    else if rho==1 and abs(chi-1)<=tol: return unresolved
    else if rho==1 and chi<1: c = 1
    else: c = fixed(C,0.6,tol,cap)
    if c is unresolved or c<0 or c>1: return unresolved
    u = sqrt(q)*Z1
    v = sqrt(q)*(c*Z1+sqrt(1-c*c)*Z2)
    kq = sw/rho * E(phi_prime(u)^2 + phi(u)*phi_second(u))
    kc = sw * E(phi_prime(u)*phi_prime(v))
    for name,k in [("variance",kq),("correlation",kc)]:
        if name=="correlation" and rho==1 and exact_critical: depth[name]=infinity
        else if k==0: depth[name]=0
        else if abs(k)<1-tol: depth[name]=-1/log(abs(k))
        else: return unresolved
    return q,c,chi,depth["variance"],depth["correlation"]
~~~

At $\rho=1$, $\chi_1=s_w\mathbb E[\phi'(\sqrt{q_*}Z)^2]$ is the slope of the correlation map **at one**. For $\chi_1<1$, inputs approach correlation one. For $\chi_1>1$, that point is unstable and a distinct attracting correlation below one sets $\xi_c$. Starting iteration at exactly one would keep it at the wrong root. At $\chi_1=1$ the linearized exponential decay vanishes; higher-order terms still affect finite-depth signals. For tanh, $\phi'=1-\phi^2$ and $\phi''=-2\phi(1-\phi^2)$. Near criticality, refine quadrature and solver tolerances and compare direct finite-depth traces from slightly different input correlations. A small fixed-point residual can conceal substantial error when the slope is close to one. Treat a change in classification or in finite-depth ranking under refinement as unresolved. [Paper, Eqs. 5–9 and Appendix 7.1–7.5](https://arxiv.org/pdf/1611.01232v2)

For a hand check use identity activation, $s_w=1/4,s_b=1/2,\rho=1/2$. Its variance fixed point is one, $C(c)=c/4+1/2$ has fixed point $2/3$, and its slope is $1/4$. A displacement of $0.1$ becomes $0.025$ in one layer. Thus $\xi_c=1/\log4$ while the variance slope $1/2$ gives $\xi_q=1/\log2$. This algebraic check does not give a tanh critical parameter.

### Propagate backward moments and train a finite candidate

Inputs are the forward hidden history $(a_l,b_l,s_l,c_l)$, widths $N_l$, schedule $P$, and terminal **uncentered** second moments $A=\mathbb E[(\delta^a)^2]$, $B=\mathbb E[(\delta^b)^2]$, $D=\mathbb E[\delta^a\delta^b]$ of the loss gradient at the last hidden preactivation. Estimate each by averaging the indicated coordinatewise products across hidden units and independent network draws for the same two examples. Preserve paired coordinates within each draw and the specified mask policy. A deterministic derivative of one gives all three moments equal to one even though its centered variance is zero. For a finite nonexchangeable classification head, backpropagate the actual head and loss to the last hidden layer for each example before measuring these moments. The paper's independence approximation then propagates them through the hidden stack. The matrix carrying layer $l$ into $l+1$ has shape $N_{l+1}\times N_l$. The appendix prints a different width index in the cross-example recurrence; both give one at constant width. The dropout factors below follow from squared versus paired independent masks under the same approximation.

~~~
backward_profile(history,widths,P,A,B,D):
    last = length(history)             # history and profile use layers 1..last
    profile[last] = (A,B,D)
    for l from last-1 down to 1:
        a,b,s,c = history[l]
        u = sqrt(a)*Z1; v = sqrt(b)*(c*Z1+sqrt(max(0,1-c*c))*Z2)
        sw,sb,rho = P[l+1]
        gain = widths[l+1]/widths[l] * sw
        A,B,D = (A*gain/rho*E(phi_prime(u)^2),
                 B*gain/rho*E(phi_prime(v)^2),
                 D*gain*E(phi_prime(u)*phi_prime(v)))
        profile[l] = (A,B,D)
    return profile

network(X,weights,biases,P,training):
    H = X
    number_of_affine_layers = length(weights)
    for l=1..number_of_affine_layers:
        sw,sb,rho = P[l]
        if training and rho<1: H = H * Bernoulli(rho,shape(H))/rho
        Z = H @ transpose(weights[l]) + biases[l]
        H = tanh(Z) if l<number_of_affine_layers else Z
    return H

train_candidate(widths,P,batches,rate,test_rows):
    require length(P)==length(widths)-1
    for l=1..length(P):
        sw,sb,rho = P[l]
        weights[l] = independent Normal(0,std=sqrt(sw/widths[l-1]),shape=(widths[l],widths[l-1]))
        biases[l] = independent Normal(0,std=sqrt(sb),shape=(widths[l],))
    for t,(X,y) in enumerate(batches):
        logits = network(X,weights,biases,P,true)
        g = gradient(mean_cross_entropy(logits,y), (weights,biases))
        candidate = (weights,biases) - rate[t]*g
        if any_nonfinite(logits,g,candidate): stop and retain old parameters
        weights,biases = candidate
    scores = network(test_rows,weights,biases,P,false)
    return weights,biases,row_argmax(scores,ties="lowest class index")
~~~

In the ordered no-dropout regime at constant width, the error variance contracts by $\chi_1$ each layer traversed backward at fixed variance. In the chaotic regime it grows. The paper's **signed** gradient scale is $-1/\log\chi_1$, negative on the growing side. The cross-example multiplier at the attracting forward correlation is instead $s_w\mathbb E[\phi'(u)\phi'(v)]$. For the linear dropout example above and equal widths, terminal moments $(1,1,1)$ become $(1/2,1/2,1/4)$ one layer back. Scaling the covariance by $1/\rho$ would predict a different alignment. Real gradient descent uses the original forward matrices and cached dropout draws in backpropagation. Fresh backward weights are an analytical approximation, not a training instruction. Masks are resampled per training call and disabled at inference. On the first training update every trainable affine weight and bias can receive a gradient. An input masked to zero contributes zero to its outgoing weight gradient for that example. The independent continuous initial draws break hidden-unit symmetry. The affine logit head here is a conventional supervised caller; it is outside the hidden-layer fixed-point analysis. [Paper, Eqs. 14–17 and Appendices 7.6–7.9](https://arxiv.org/pdf/1611.01232v2)

## Use and adapt the method

For a new dense tanh classifier, start from its actual fan-ins, chosen bias variance and planned keep probability. On a grid of weight **variances** compute the preceding maps. Compare $L/\xi_c$, the single-input variance and the predicted backward growth. A correlation displacement of $e^{-6}\approx0.0025$ remains after six local depth scales. Use the threshold to prioritize finite trials, then rank them by the task's validation metric under the same update and tuning budget. A nearby off-critical configuration checks whether a predicted advantage survives finite width, learning rate and the task. If the network fits poorly despite preserved initialization statistics, changing optimization can be more informative than narrowing the variance grid again. For a warmup or different schedule, tune the peak rate and training horizon jointly with initialization; the analytic recurrences contain neither.

The results apply to freshly sampled weights. Reinitializing a pretrained model would discard its learned function. A diagnostic can inspect that model's actual moments without pretending the weights are still Gaussian. Residual connections add cross terms from the skip path; batch normalization couples examples and changes the variance map. Keeping either operation requires deriving the new forward and backward maps or measuring the actual host. Applying the plain-network critical variance to normalized residual blocks has no support from this calculation. [Paper, §6](https://arxiv.org/pdf/1611.01232v2) · [Mean-field theory of batch normalization](https://research.google/pubs/a-mean-field-theory-of-batch-normalization/)

## Specific limits and candidate improvements

Near a weakly attractive fixed point, directly comparing **two finite-depth trajectories** avoids choosing an unreliable infinite depth scale. It also handles a bias or keep probability that changes by layer. For a proposed initialization, prescribe two input pairs with identical diagonal moments but distinguishable correlations, then propagate both through **the same candidate schedule**. The difference at the deployment depth measures retention of that particular distinction. This is a screening statistic, not a task objective.

Inputs are two ordered pairs of raw probe vectors with equal corresponding positive mean-square magnitudes and distinct raw correlations, and an ordered list of full candidate schedules $P$. The two pairs have the same feature dimension. Use common raw probes, hidden depth, quadrature and finite readout across candidates in the ranking below. Choose one trace routine for the comparison. Use `pair_trace` for concentrated input-mask moments. Otherwise use `conditional_trace` with the correct mask law at each candidate’s keep probability. For sampled masks use common underlying uniform draws for both pairs and across candidates, independently for the two examples, and check the winner again with more draws. Finite forward measurements can independently check both rankings. The trace routine returns the status and history used below. It returns the best-ranked eligible schedule to the finite trainer, with stable ties in list order and no selection if quadrature refinement changes the winner.

~~~
rank_candidates(pair1,pair2,candidates,rule,trace):
    corr_raw(x,y) = dot(x,y)/(norm(x)*norm(y))
    ref = abs(corr_raw(pair1.x,pair1.y)-corr_raw(pair2.x,pair2.y)); require ref>0
    records = []
    for P in candidates:
        ok_a,A = trace(pair1.x,pair1.y,P) using rule and its configured mask draws
        ok_b,B = trace(pair2.x,pair2.y,P) using rule and its configured mask draws
        if ok_a=="valid" and ok_b=="valid":
            records.append((P,abs(last(A).c-last(B).c)/ref))
    return sort_by_decreasing_retention(records,stable=true)

coarse = rank_candidates(pair1,pair2,candidates,coarse_rule,trace)
fine = rank_candidates(pair1,pair2,candidates,fine_rule,trace)
if either list empty or first_candidate(coarse)!=first_candidate(fine): return unresolved
P = first_candidate(fine)
return P, train_candidate(widths,P,batches,rate,test_rows)
~~~

For two raw pairs of unit input mean-square magnitude, choose a first hidden affine map $(s_w,s_b,\rho)=(1,0,1)$, so their correlations initially pass through unchanged. Apply one hidden transition with $(1/4,1/2,1/2)$ and identity activation for this analytical check. Two raw correlations differing by $0.4$ then differ by $0.1$ at the second hidden layer, giving retention $1/4$. The finite classifier itself uses tanh. Even a large ratio can reflect amplified noise or a direction unrelated to labels. Reject candidates that fail the actual paired finite-model probes, gradient checks or budgeted validation. The first affine map is part of each candidate. If two candidates differ only in their readout, the hidden criterion ties them and the finite supervised comparison must decide.

With $K$ quadrature nodes, one pair map costs $O(K^2)$ scalar evaluations and can stream through scalar accumulators. Finite probes cost forward passes, and a true gradient profile adds backward passes and saved activations. A dense model with batch size $B$ costs $O(B\sum_l N_lN_{l+1})$ per forward pass, with backpropagation of comparable order. Validation and seed repetitions multiply actual training costs. If examining a learned checkpoint, apply diagnostic inference with the serving mask policy and use separate training-mode draws to estimate dropout statistics. Neither requires converting weights or changing optimizer state.

## Remaining gaps and sources

The authors' paper-specific training code was not identified in the conference or author publication records. An author-overlapping predecessor repository implements the vanilla variance and covariance maps. Its functions accept standard deviations and square them internally, and its derivative helper requires the caller to supply the correct activation derivative. The dropout maps, finite training example and depth selection above are reconstructions, not claimed replicas of an archived training run. Source record
