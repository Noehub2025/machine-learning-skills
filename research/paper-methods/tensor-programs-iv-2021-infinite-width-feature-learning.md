# Tensor Programs IV — when a wide neural network can still learn features

Greg Yang and Edward J. Hu, International Conference on Machine Learning (ICML), 2021. The supplied 11-page PDF matches the published paper byte for byte. The July 2022 arXiv revision is a separate edition. Section and theorem numbers below refer to the conference paper and its separate supplement. [Publication](https://proceedings.mlr.press/v139/yang21c.html) · [Supplement](https://proceedings.mlr.press/v139/yang21c/yang21c-supp.pdf) · [Version history](https://arxiv.org/abs/2011.14522)

## Conclusion and scope

Increasing width can freeze a network's hidden representation even as its predictions change. Which behavior survives depends on how initialization, forward multiplication and the learning rate scale together. The **maximal update parametrization** ($\mu$P) lets every hidden layer make a finite, nonvanishing contribution to feature learning as width grows. For a one-hidden-layer **linear** network, the authors show how to train the limit exactly with finitely many coefficients. Their Omniglot and Word2Vec results demonstrate why this distinction matters when the next task uses the learned representation. They do not measure the cost or accuracy of an exact nonlinear deep limit on these tasks. [Paper, §§3–6](https://proceedings.mlr.press/v139/yang21c/yang21c.pdf)

## Method coverage

| Question | Operation and scope |
| --- | --- |
| Will a width scaling remain stable and learn features? | Classify the exponents for a fixed-depth multilayer perceptron (MLP) trained by stochastic gradient descent (SGD). Check stability and observable output change before classifying the dynamics. |
| How can each layer learn? | Apply a different forward multiplier to input, hidden and output weights. Differentiate with respect to the underlying trainable weights. |
| What computes an infinite-width prediction? | Propagate the joint distribution of a representative coordinate, or its exact finite coefficients when the activation is linear. Tensor Programs account for dependencies when a matrix reappears transposed. |
| How do predictions reach a task metric? | First-order model-agnostic meta-learning (MAML) adapts a temporary model to labeled examples. Continuous bag of words (CBOW) learns word vectors from contexts and evaluates analogies using the input embedding table. Their update and evaluation rules differ. |

## Construction and development

A **feature kernel** measures similarity using the hidden vectors, $K_x(\xi,\zeta)=x(\xi)^\top x(\zeta)/n$ at width $n$. The **neural tangent kernel** (NTK) uses the parameter gradients of the model output. A fixed tangent kernel can change predictions while leaving hidden similarities at initialization. Earlier shallow mean-field models allowed the distribution of neurons to evolve. Yang and Hu recover their shallow scaling, retain discrete optimization steps and extend the analysis to independently initialized Gaussian matrices between wide layers. When such a matrix reappears transposed in backpropagation, treating it as a fresh draw loses a term. A later paper uses $\mu$P to transfer tuned hyperparameters across widths. That application adds a search protocol and evidence beyond the present classification. [Jacot et al.](https://proceedings.neurips.cc/paper/2018/hash/5a4be1fa34e62bb8a6ec6b91d2462f5a-Abstract.html) · [Chizat and Bach](https://proceedings.neurips.cc/paper/2018/file/a1afc58c6ca9540d057299ec3016d726-Paper.pdf) · [Supplement, Appendices A–C and F–G](https://proceedings.mlr.press/v139/yang21c/yang21c-supp.pdf) · [Tensor Programs V study](tensor-programs-v-2021-zero-shot-hyperparameter-transfer.md)

The theory holds the input and output dimensions, depth and number of training steps fixed while width tends to infinity. With a differentiable loss and the activation assumptions of §3 (tanh or the paper's sufficiently close smooth approximation to the rectified linear unit), a stable, nontrivial model either admits order-one changes in last-layer features and their similarities, or follows fixed-kernel gradient descent. “Admits” means that some training sequence, time and input reveal a change. It does not assert that every gradient or every feature moves. Linear activations have exact dynamics of their own. Training only the first factor of a linear two-factor model can change its features while following kernel dynamics, illustrating why the hypotheses matter. [Paper, Theorems 3.2–3.7 and Corollaries 3.8–3.9](https://proceedings.mlr.press/v139/yang21c/yang21c.pdf) · [Supplement, Assumption I.1](https://proceedings.mlr.press/v139/yang21c/yang21c-supp.pdf)

## What the diagrams establish

- Figure 1 projects city and state word vectors onto two principal components. The two colors overlap in the NTK panel. At width 64 and in the feature-learning limit the groups separate more visibly. A projection of selected words does not quantify analogy accuracy.
- Figure 2 places $\mu$P at a vertex and marks a feature-learning boundary. Standard parametrization with a width-independent rate falls outside the stable, nontrivial region. A rate proportional to $1/n$ puts it on the kernel side. The geometry is schematic. Supplement Figure 7 shows the projected boundary, identifies the trivial regions and distinguishes the contributions of the readout update and of changing features at the initial readout.
- Figure 3 places test accuracy against $\log_2$ width for Omniglot. The solid finite-model curve reaches the horizontal linear $\mu$P limit, with small fluctuations at the largest widths. Dashed lines mark fixed-kernel baselines. The shading reports standard deviations. Figure 4 instead plots word analogy accuracy against training **epochs** in separate text8 and fil9 panels. The curves correspond to different widths; the near-zero kernel baseline is omitted.
- Supplement Figure 5 follows shared random matrices into matrix multiplication, coordinatewise operations and a final average. The indicated correction connects a reused matrix to the distribution of its input. Figure 6 compares analytic predictions with simulations at widths 1,024 and 4,096 across 100 initializations. It covers three small networks, quadratic and linear activations, and short trajectories. It does not demonstrate an affordable exact deep solver for long training runs. [Conference Figures 1–4](https://proceedings.mlr.press/v139/yang21c/yang21c.pdf) · [Supplement Figures 5–7](https://proceedings.mlr.press/v139/yang21c/yang21c-supp.pdf)

## Evidence and possible causes

| Setting and metric | Published comparison | Interpretation |
| --- | --- | --- |
| Omniglot, one labeled support image for each of five characters, meta-test accuracy | Linear $\mu$P limit 66.42% ± 0.19, width 2 at 55.34% ± 1.24, width 512 at 66.43% ± 0.23, width 8,192 at 66.41% ± 0.18. Linear Gaussian-process/NTK baseline 41.68% ± 0.09, rectified Gaussian-process baseline 47.60% ± 0.02, rectified NTK 47.82% ± 0.04. | Finite widths approach the limit, without a strict ordering at the top. A linear prediction function can still learn a useful factorization and adaptation rule. The experiment changes training dynamics along with width. |
| Word analogy accuracy after CBOW pretraining | text8, widths 64, 256, 1,024 and the limit scored 33.35%, 41.58%, 42.56%, 43.31%. fil9 scored 44.39%, 54.24%, 55.69%, 56.45%. | The test uses the learned **input** embeddings. For the paper’s Eq. 37 readout with isotropic kernel-limit features in this one-hot setup, a guess among the other vocabulary items has expected accuracy $1/(V-3)$ for four distinct words, printed as 0.0%. This does not describe a classifier that retains its pretrained readout. |

The Omniglot authors selected finite and limit settings on validation accuracy averaged across the last ten of 100 epochs, with three seeds for each sweep. They selected rectified kernels over the best of five epochs, typically the first. Appendix J.2 reports 15-seed test reruns and notes exclusion of outliers at least one standard deviation from the mean for the finite/linear $\mu$P benchmarking passage. The error bars and different training budgets do not establish a small advantage between nearby widths. For Word2Vec the authors used one common learning rate and decay across widths. The code differences below prevent assigning the published scores to every detail of the mathematical recipe. To distinguish feature change from optimization settings, give the frozen and trainable feature paths matched tuning budgets, identical starts and identical test tasks. Measure changes in the feature kernel as well as downstream accuracy. [Paper, Tables 2–3](https://proceedings.mlr.press/v139/yang21c/yang21c.pdf) · [Supplement, Appendix J and Table 4](https://proceedings.mlr.press/v139/yang21c/yang21c-supp.pdf)

## Implement the method

### Classify a parametrization and construct a finite model

Inputs are exact width exponents $a_l,b_l$ for $l=1,\ldots,L+1$ and a rate exponent $c$. Layer $1$ maps fixed dimension $d$ to width $n$, layers $2,\ldots,L$ map $n$ to $n$, and $o=L+1$ maps $n$ to fixed output dimension (scalar in the classification theorem). A trainable matrix $w_l$ has independent, centered Gaussian entries of standard deviation $n^{-b_l}$, and the forward weight is $n^{-a_l}w_l$. Checks below use exact rational comparisons. A scalar differentiable loss and nonempty training batches are supplied. Batch loss means the average over examples. Prediction returns all logits, with no update.

~~~
classify(a, b, c, L):
    o = L + 1
    r = min(b[o], a[o]+c) + a[o]+c + min(2*a[l] - int(l != 1) for l=1..L)
    p = 2*a[o] + c
    q = a[o] + b[o] + r
    if a[1]+b[1] != 0 or any(a[l]+b[l] != 1/2 for l=2..L):
        return "unstable"
    if a[o]+b[o] < 1/2 or r < 0 or p < 1 or q < 1: return "unstable"
    if p > 1 and q > 1: return "trivial output dynamics"
    if r == 0: return "admits feature learning"
    return "fixed-kernel dynamics"

predict(w, a, n, X):
    L = length(a)-1
    H = X                                   # examples are rows
    for l=1..L:
        H = phi(H @ transpose(n^(-a[l]) * w[l]))
    return H @ transpose(n^(-a[L+1]) * w[L+1])

train_mu(n, layer_shapes, batches, X_test, eta):
    L = length(layer_shapes)-1
    a = [-1/2] + [0]*(L-1) + [1/2]
    w = [independent Normal(0, std=1/sqrt(n)) for every entry of every shape]
    for X,Y in batches:
        logits = predict(w,a,n,X)
        g = gradient(mean_example_loss(logits,Y), all w)
        w = [w[l] - eta*g[l] for each l]   # all gradients at the old parameters
    return w, predict(w,a,n,X_test)
~~~

For one hidden layer with $\mu$P, $p=q=1$ and $r=0$. With standard forward weights ($a_1=a_2=0,b_1=0,b_2=1/2$) and $c=0$, the readout condition $p\ge1$ fails. With $c=1$, the same one-hidden-layer model has $p=1,q=2,r=3/2$ and a kernel limit. With an additional hidden-to-hidden matrix the minimum in Definition 3.1 falls by one, giving $p=q=1,r=1/2$, the standard example in Table 1. At initialization the terms of the readout cancel in expectation. After a step the readout and features correlate, so keeping only the initial variance calculation misses the instability. Equivalently, for plain SGD in effective weight coordinates $W_l=n^{-a_l}w_l$, the rate is $\eta n^{-c-2a_l}$ and the initial standard deviation is $n^{-(a_l+b_l)}$. Those two changes must travel together. [Paper, Table 1, Definition 3.1 and Definition 4.1](https://proceedings.mlr.press/v139/yang21c/yang21c.pdf)

### Follow a coordinate through a nonlinear or linear limit

Inputs are a sequence of scalar input/target pairs $(\xi_t,y_t)$, a width-independent rate $\eta$, an activation $\phi$ with pseudo-Lipschitz derivative as in Theorem 5.1, a loss derivative in its prediction argument, and a test input $z$. $U$ and $R$ represent jointly distributed coordinates of the first weight and the rescaled readout. Expectation integrates over the **same** independent standard normal pair $(G,H)$ throughout training. It is a mathematical operation; numerical integration is an approximation unless an exact evaluation is available.

~~~
U(G,H) = G
R(G,H) = H
for xi,y in examples:
    prediction = expectation(R * phi(xi*U))
    e = derivative_wrt_prediction(loss, prediction, y)
    oldU, oldR = U, R
    R = oldR - eta*e*phi(xi*oldU)
    U = oldU - eta*e*xi*oldR*phi_prime(xi*oldU)
return expectation(R * phi(z*U))
~~~

For identity activation, $z=\xi=1$, target 1, half-squared loss and $\eta=1/2$, the prediction goes from zero to one: the updated coordinate pair is $(G+H/2,H+G/2)$, whose product has expectation one. Independently redrawing the two marginals would instead predict zero. In more than one hidden layer, the corresponding Tensor Programs calculation must also track the Gaussian part of each wide matrix product and its dependence on earlier uses of the transpose. [Paper, Eqs. 6–9 and Corollary 5.2](https://proceedings.mlr.press/v139/yang21c/yang21c.pdf)

Inputs are a finite straight-line Tensor Program unrolled through the desired step and readout. It starts with joint Gaussian coordinate variables, deterministic scalar limits, and independent square Gaussian matrices of entry variance $\sigma_W^2/n$. Each matrix orientation has its own Gaussian family. Expectations and partial derivatives below act on the joint symbolic expressions. The smooth, integrable case is shown. Appendix L specifies the Gaussian integration-by-parts extension for nonsmooth or degenerate programs.

~~~
for instruction in dependency order:
    if coordinatewise f(x1,...,xk; scalars):
        Z[out] = f(Z[x1],...,Z[xk]; scalar_limits)
    if average_over_coordinates f(x1,...,xk; scalars):
        limit[out] = expectation(f(Z[x1],...,Z[xk]; scalar_limits))
    if matrix_product out = W @ x:
        create centered Gaussian h[out] in the family for this exact orientation W
        set covariance(h[out], h[W@y]) = variance_scale(W)*expectation(Z[x]*Z[y])
            for all earlier W@y and for this product itself (y=x)
        set its covariance with initial Gaussian variables and other families to zero
        correction = 0
        for each earlier t = transpose(W) @ y:
            correction += variance_scale(W)*Z[y]*expectation(partial(Z[x], h[t]))
        Z[out] = h[out] + correction
return limit[requested_scalar_readout]
~~~

Here “partial” differentiates the fully expanded expression with respect to that named Gaussian argument, holding the other symbolic arguments fixed. For $z=W^\top y$ with $y$ independent of $W$, the next product $Wz$ receives $\sigma_W^2 Z^y$ through the derivative of $Z^z$ with respect to its own Gaussian part. If $y$ is centered with variance one, the average coordinate product of $Wz$ and $y$ tends to $\sigma_W^2$, rather than zero. This correction explains why independently sampling a backward matrix changes a deep feature-learning calculation. [Supplement, Definition G.3, Eq. 33, Theorem G.4 and Appendix L](https://proceedings.mlr.press/v139/yang21c/yang21c-supp.pdf)

### Compute the exact linear limit and adapt it to a new task

Inputs are rows $X\in\mathbb{R}^{B\times d}$ and aligned class indices $y$ in $0,\ldots,k-1$. The hidden dimension $m=d+k$ counts independent initial directions. Store $U\in\mathbb{R}^{m\times d}$, $V\in\mathbb{R}^{k\times m}$ and raw bias $\beta\in\mathbb{R}^m$. The hidden bias multiplier $\alpha$ can be zero. Identity matrices occupy disjoint coordinate blocks. The class order is fixed within each task from support through query. Tasks have nonempty, disjoint support and query sets. Gradient tuples are ordered like the model state and are added or scaled componentwise.

~~~
initialize_linear(d,k,sigma_u,sigma_v):
    U = vertical_stack(sigma_u*identity(d), zeros(k,d))
    V = horizontal_stack(zeros(k,d), sigma_v*identity(k))
    return (U,V,zeros(d+k))

linear(state,X,alpha):
    U,V,beta = state
    H = X @ transpose(U) + alpha*beta       # broadcast across examples
    return H, H @ transpose(V)

grad(state,X,y,alpha):
    U,V,beta = state
    H,F = linear(state,X,alpha)
    D = (row_softmax(F) - one_hot(y,k)) / number_of_rows(X)
    return (transpose(D @ V) @ X, transpose(D) @ H, alpha*row_sum(D @ V))
    # row_sum sums the example axis, retaining a length-m vector

fit_episodes(base, train_batches, test_tasks, epsilon, outer_rate, clip, alpha):
    for batch in train_batches:
        total = zeros_like(base)
        for support,query in batch:
            tmp = base - epsilon*grad(base,support.X,support.y,alpha)
            total += grad(tmp,query.X,query.y,alpha)  # first-order, no inner Hessian
        norm = Euclidean_norm_of_all_entries(total)
        if norm > clip: total = total * (clip/norm)   # clip > 0
        base = base - outer_rate*total
    answers = []
    for support,query in test_tasks:
        tmp = copy(base)
        repeat 20 times: tmp = tmp - epsilon*grad(tmp,support.X,support.y,alpha)
        H,F = linear(tmp,query.X,alpha)
        answers.append(row_argmax(F, ties="lowest class index"))
    return base, answers
~~~

Why $d+k$? At finite width $n$, the columns of the input matrix and rows of the readout initially span at most $d+k$ directions. Linear forward and backward passes keep the parameters and zero-initialized bias in this span. Inner products of the initial normalized random directions converge to the identity. Training coefficients in an orthonormal basis therefore gives the limit trajectory, including changes to both factors. The release constructs this basis directly and can sample a finite comparison by applying one shared Gaussian projection to both sides. [Supplement, Algorithms 2–3](https://proceedings.mlr.press/v139/yang21c/yang21c-supp.pdf) · [MetaInfLin1LP and MetaFinLin1LP](https://github.com/edwardjhu/TP4/blob/b640ba72aee46c641a18ac9b29f09c31ff967597/TP4MAML/meta/maml/model.py)

For $d=1,k=2$, unit initialization scales, $\alpha=0$ and one support example $x=1,y=0$, the two initial logits are zero. The query of the same input after a unit inner step has logits $1$ and $-1$. The support derivative moves both $U$ and $V$, even though their initial product is zero. A new episode starts from the shared base, without the previous support update. The published task uses inner rate 0.4, outer clip 0.5, batches of 32 tasks, zero weight decay and one training adaptation step. For its exact linear model Table 4 chose $\sigma_u=1,\sigma_v=1/32,\alpha=1$ and outer rate 0.1. The public implementation backpropagates each query mean, accumulates the **sum** over tasks, clips once and updates once. It divides the displayed loss by the task count. Replacing that sum with a mean changes the unclipped update and the clipping threshold's effect. The launch script selects a multistep scheduler but supplies no milestones, and the parser defaults to an empty list. [Supplement, Appendix J.2](https://proceedings.mlr.press/v139/yang21c/yang21c-supp.pdf) · [Meta-learner](https://github.com/edwardjhu/TP4/blob/b640ba72aee46c641a18ac9b29f09c31ff967597/TP4MAML/meta/maml/metalearners/maml.py) · [Training script](https://github.com/edwardjhu/TP4/blob/b640ba72aee46c641a18ac9b29f09c31ff967597/TP4MAML/train_all.sh)

### Run the fixed-kernel few-shot comparator

Inputs are a positive-semidefinite scalar prediction kernel $K$, a positive-semidefinite clipping kernel $C$, class count $k$, support step size $\epsilon$, outer rate $\eta$, norm limit $g>0$, and batches of tasks. Every support/query set used to form a gradient contains at least one aligned labeled row, with the same episode-local class map. Test query predictions require only inputs. The ordered list stores every observation with a length-$k$ coefficient, including repeated inputs. The paper sets $C=K$. The release's distinction is given below. The mode selects either the literal per-task outer update in supplement Algorithm 4 or the released batch update.

~~~
scores(Q,x,K,k):
    return sum((K(z,x)*v for z,v in Q), starting_at=zeros(k))

residuals(Q,data,K,k):
    return [(x,(softmax(scores(Q,x,K,k))-one_hot(y,k))/length(data)) for x,y in data]

temporary(Q,support,steps):
    R = copy(Q)
    repeat steps times:
        D = residuals(R,support,K,k)            # one common pre-update list
        R.extend((x,-epsilon*v) for x,v in D)
    return R

commit(Q,D,C,eta,g):
    sq = sum(dot(v,w)*C(x,z) for (x,v) in D for (z,w) in D)
    norm = sqrt(max(0,sq))                      # roundoff at zero
    factor = 1 if norm <= g else g/norm
    Q.extend((x,-eta*factor*v) for x,v in D)
    return Q

Q = []
for batch in training_batches:
    batch_grad = []
    for support,query in batch:
        R = temporary(Q,support,1)
        D = residuals(R,query,K,k)              # differentiate only query scores
        discard R                              # support additions never persist
        if mode == "supplement": Q = commit(Q,D,C,eta,g)
        else: batch_grad.extend(D)
    if mode == "release": Q = commit(Q,batch_grad,C,eta,g)
predictions = []
for support,query_inputs in test_tasks:
    R = temporary(Q,support,20)
    predictions.append([argmax(scores(R,x,K,k), ties="lowest class index") for x in query_inputs])
    discard R
return Q,predictions
~~~

The rectified Gaussian-process kernel averages the product of two rectified joint Gaussian preactivations. To reconstruct the release, let $s_x^2=\sigma_u^2 x^\top x+\sigma_b^2$, and define $s_z$ analogously. For positive scales let $\theta=\arccos((\sigma_u^2 x^\top z+\sigma_b^2)/(s_xs_z))$, clamping its argument to $[-1,1]$ for roundoff. The Gaussian-process kernel is $A=s_xs_z[\sin\theta+(\pi-\theta)\cos\theta]/(2\pi)$. Define $D=(x^\top z)(\pi-\theta)/(2\pi)$. In the released tangent-kernel predictor $K=A+\sigma_v^2D$. Its clipping code computes two norm contributions equivalent in exact arithmetic to $C=A+D$. For the selected tangent-kernel settings $\sigma_v=1$ (Table 4), the two agree. The Gaussian-process path uses $K=C=A$. The linear Gaussian-process and tangent kernels reduce to linear models in the paper's comparison. A zero kernel yields zero scores at every step and predicts the first class by the stated tie rule. With $K=C=1$ on one repeated input, $\epsilon=1$, an empty list and a single support point of class 1 out of two, the added coefficient is $(-1/2,1/2)$. The query of that point predicts class 1, while discarding the temporary list restores a tie. Two identical stored keys contribute twice. Query labels affect the outer update or the measured accuracy, never the test prediction. Storage grows with the number of retained query rows; naive clipping constructs a quadratic-size Gram matrix for the current gradient. [Supplement, Algorithm 4 and J.2.3](https://proceedings.mlr.press/v139/yang21c/yang21c-supp.pdf) · [Kernel prediction and clipping](https://github.com/edwardjhu/TP4/blob/b640ba72aee46c641a18ac9b29f09c31ff967597/TP4MAML/inf/inf1lp.py) · [Batch accumulation and rollback](https://github.com/edwardjhu/TP4/blob/b640ba72aee46c641a18ac9b29f09c31ff967597/TP4MAML/meta/maml/metalearners/infmaml.py)

### Learn word embeddings and answer analogies

Inputs are vocabulary size $V$, center-word ID $i$, ordered multiset $J$ of valid context **occurrences**, scalar rate $\eta$, coefficient $\gamma$ for weight decay, and target/label events. The ordered vocabulary has at least two IDs, integer frequency counts, and reserves ID zero in the release profile. $E,O$ are input and output tables of $V$ rows. A scalar score is their dot product. The paper's two-block limit has width $2V$, $E=[I,0]$, $O=[0,I]$ for the stated unit scales. The released one-hot path instead uses $E=[I,0]$, $O=0$. The release branch below follows its serial update order with an exact sigmoid in place of its bounded lookup. It decays only visited rows. A source profile is chosen once at initialization.

~~~
init_words(V,profile):
    E = horizontal_stack(identity(V),zeros(V,V))
    if profile == "paper": O = horizontal_stack(zeros(V,V),identity(V))
    else if profile == "release": O = zeros(V,2*V)
    else: fail
    return E,O

update_words(E,O,J,events,eta,gamma,profile):
    if length(J) == 0: return E,O
    if profile == "paper":                    # exactly one sampled event
        t,y = only_element(events)
        h = sum(E[j] for j in J)/length(J)
        old = copy(O[t])
        step = eta*(y-sigmoid(dot(old,h)))
        E = (1-eta*gamma)*E; O = (1-eta*gamma)*O
        O[t] += step*h
        for j in J: E[j] += step*old/length(J)
        return E,O
    h = sum(E[j] for j in J) / length(J)
    d = zeros_like(h)
    for target,label in events:               # positive or negative, in supplied order
        old = copy(O[target])
        step = eta*(label - sigmoid(dot(h,old)))
        d += step*old
        O[target] = (1-eta*gamma)*old + step*h
    for j in J: E[j] = (1-eta*gamma)*E[j] + d/length(J)
    return E,O

train_words(V,profile,contexts,questions):
    E,O = init_words(V,profile)
    for (i,J,eta,gamma) in contexts:
        if profile == "paper":                 # one event per draw, Appendix J.3
            with probability 1/21: events = [(i,1)]
            otherwise: events = [(uniform_ID_except(i),0)]
        else:
            events = [(i,1)]
            repeat 25 times:
                t = sample_ID_proportional_to_count_to_power_0_75()
                if t == 0: t = uniform_ID_in_1_through_V_minus_1()
                if t != i: events.append((t,0))
        E,O = update_words(E,O,J,events,eta,gamma,profile)
    A = E if profile == "paper" else row_normalize_to_unit_length(E)
    # Released scorer requires nonzero row norms. The paper uses unnormalized embeddings.
    answers = []
    for a,b,c in questions:                     # IDs for "a is to b as c is to ?"
        if any input ID absent: answers.append("unavailable"); continue
        q = A[b]-A[a]+A[c]
        if no eligible IDs after excluding {a,b,c}: answers.append("no candidate"); continue
        score = negative_infinity if profile == "paper" else 0
        best = "no positive candidate"
        for id in vocabulary_order excluding {a,b,c}:
            if dot(q,A[id]) > score: best=id; score=dot(q,A[id])
        answers.append(best)
    return E,O,answers
~~~

In the release branch event draws use fixed vocabulary counts. A probability table approximates the count-to-the-power-0.75 distribution, then remaps sentinel ID zero and skips collisions with the center. The launch scripts remove infrequent words and sample context radii from one through eight. The paper branch uses the paper's initialization, single-target distribution and the global decay of supplement Algorithm 3. That update multiplies every row by the decay factor once, even for untouched rows. The serial release branch applies decay as rows are visited. These profiles are specified choices, not a claim about which binary produced the table. Equation 39 supplies the positive/negative gradient directions; Eqs. 36 and 38 print their log terms in the opposite label order. The C update uses label minus sigmoid. In the release path, an example with a positive event only, $J=[j,j]$, no decay and initially zero $O$ yields $O_i=\eta E_j/2$ but no update to $E_j$. A later event for the same output row can already feed a nonzero direction back. In the paper profile, the first event also changes $E_j$ by $\eta O_i^{\mathrm{old}}/2$. Repeated occurrences contribute twice and are divided by two. Equation 37 selects the largest raw dot product even if every eligible score is negative. The released evaluator normalizes rows, starts with a zero threshold and returns no match if every eligible score is nonpositive. With the sole eligible raw score $-1$, the paper selects that word. The release returns no positive candidate for a normalized score of $-1$. With no eligible IDs both have no answer. Both implementations above break positive-score ties by vocabulary order, a specified choice where the mathematical argmax permits multiple answers. For an in-vocabulary gold word, a missing positive candidate counts as incorrect; accuracy uses only questions whose three inputs and gold answer are present. Report that coverage separately. [Supplement, Eqs. 35–39](https://proceedings.mlr.press/v139/yang21c/yang21c-supp.pdf) · [Word2Vec updates](https://github.com/edwardjhu/TP4/blob/b640ba72aee46c641a18ac9b29f09c31ff967597/Word2Vec/src/word2vec.c) · [Analogy evaluator](https://github.com/edwardjhu/TP4/blob/b640ba72aee46c641a18ac9b29f09c31ff967597/Word2Vec/src/compute-accuracy.c)

## Use and adapt the method

**A new fixed-dimensional few-shot task.** Flatten each input consistently and map each support class to an episode-local output index. Train across disjoint tasks, keep the same map for queries, and reset the temporary state between tasks. A revised input dimension $d$ or episode class count $k$ changes the basis size. Initialize the new coefficient model from its two diagonal blocks and train it on that task distribution. Copying unrelated old coefficients has no established semantic interpretation. The paper's Omniglot settings give a comparison point only when task count per update, normalization and adaptation duration match. At a different scale, tune the support rate against query performance and then the outer rate with the same clipping rule. Compare against a frozen representation and a tuned finite factorization. [Original MAML](https://proceedings.mlr.press/v70/finn17a.html) · [Supplement, J.2](https://proceedings.mlr.press/v139/yang21c/yang21c-supp.pdf)

**A fixed-width SGD checkpoint using ordinary effective matrices.** To change to explicit $\mu$P coordinates while preserving its logits, set $w_l=n^{a_l}W_l^{\mathrm{old}}$ and keep preprocessing, activation, biases and every other forward operation identical. This is a change of coordinates at the **same width**; the converted weights generally lack the initialization law used by the theorem. With plain SGD and empty optimizer state, the next step already uses effective rate $\eta n^{-2a_l}$ for layer $l$. For instance, a readout gradient of one changes an effective output entry by $-\eta/n$. Previous momentum or adaptive moments need a separate transformation and update proof. Evaluate immediate agreement, then compare unchanged-recipe continuation and equal-budget rate retuning separately. Replacing the checkpoint by fresh diagonal coefficients would discard its function.

Inputs are same-width weights $W$, layer exponents $a$, a differentiable model using only these weight matrices as trainable state, nonempty probe rows $X$, and an SGD batch $(B,Y)$ with schedule value $\eta$. Arithmetic equality below means equality within a declared numerical tolerance in finite precision. The caller keeps the original checkpoint if any candidate value is nonfinite or agreement fails.

~~~
old_logits = predict(W, zeros_like(a), n, X)
w = [n^a[l]*W[l] for each layer l]
if any_nonfinite(w) or not numerically_equal(predict(w,a,n,X),old_logits):
    return W, "conversion failed"
g = gradient(mean_example_loss(predict(w,a,n,B),Y), all w)
candidate = [w[l] - eta*g[l] for each l]
result = predict(candidate,a,n,X)
if any_nonfinite(g,candidate,result): return W, "first update failed"
return candidate, result                        # resume with exponents a
~~~

**A context-independent token dictionary.** The vocabulary indices serve as fixed inputs, the corpus supplies context-target pairs, and analogy inference consumes the input table alone. The authors use vocabulary cutoffs of 5 (text8) and 10 (fil9), giving 71,291 and 142,276 entries. Their scripts use radius up to 8, frequency subsampling at $10^{-4}$, 15 and 5 epochs respectively, and learning rate 0.05 decaying toward a floor at $10^{-4}$ of that rate. They default the decay coefficient to zero; the documented reproduction command explicitly sets 0.001. The supplement specifies 20 negatives on average per positive in its mixture. The scripts request 25 negative draws per center, skip collisions and weight draws by count to the power 0.75. Keep these conventions fixed across comparisons. A task that requires different meanings for the same token in different sentences needs a context-dependent representation. Lookup in this single table cannot supply it. [Word2Vec release](https://github.com/edwardjhu/TP4/tree/b640ba72aee46c641a18ac9b29f09c31ff967597/Word2Vec) · [Mikolov et al. on negative sampling](https://proceedings.neurips.cc/paper_files/paper/2013/file/9aa42b31882ec039965f3c4923ce901b-Paper.pdf)

## Specific limits and candidate improvements

The exact coefficient model stores $O((d+k)^2)$ numbers and takes $O(B(d+k)^2)$ operations per dense forward or backward pass for $B$ rows. A finite width $n$ takes $O(n(d+k))$ parameters. Adaptation makes a temporary copy or equivalent functional state; 20 inner steps cost 20 support forward/backward passes plus the final query forward pass. A dense exact word model uses two $V$ by $2V$ tables, or $4V^2$ scalars, before optimizer, corpus, work buffers and checkpoints. At $V=71{,}291$, those tables alone exceed 81 billion **bytes** in 32-bit floats. Scoring one analogy exhaustively costs $O(V^2)$ arithmetic at width $2V$. Training on a small vocabulary, selecting a finite width, and comparing both wall time and analogy coverage can change which method is usable. A deep nonlinear limit additionally requires expectations that nest across time. For nonlinear polynomial activations the algebra can grow exponentially. [Supplement, Appendices H and J](https://proceedings.mlr.press/v139/yang21c/yang21c-supp.pdf)

**Remove unused coordinates in the released zero-readout case.** The second $V$ coordinates begin at zero in both tables and every update is a sum or scalar multiple of existing rows. They remain zero through decay, repeated events and evaluation. Removing them cuts dense table storage and vector arithmetic in half. This exact change fails with the paper's nonzero second block or any regularizer, noise or optimizer state that can populate it. Compare logits, accepted candidates and ties on the same event stream before comparing runtime. The source's asynchronous threads can change event order; use a shared serial trace for equivalence. No speedup was measured here.

Inputs are a released-model checkpoint $(E,O)$ of shape $(V,2V)$ per table, its vocabulary and event stream. The checkpoint uses the update rules above. All optimizer or other persistent vector state, if present, must also have zero discarded coordinates and preserve that subspace. This proposed conversion applies to the plain updates above, which have no such auxiliary state.

~~~
if any(E[:,V:2*V] != 0) or any(O[:,V:2*V] != 0): reject conversion
P = copy(E[:,0:V]); T = copy(O[:,0:V])       # zero-based, upper endpoints excluded
for J,events,eta,gamma in event_stream:
    P,T = update_words(P,T,J,events,eta,gamma,"release")
return P,T                                     # use the same row-normalized analogy search
~~~

For $V=2$, $J=[0]$ and a positive event on target 1, either width gives the same score zero before the first update. With $\eta=1,\gamma=0$, the new target row is $(1/2,0)$ in retained coordinates, and the input is unchanged. The four-dimensional version appends two zeros to each. A nonzero entry in either discarded block invalidates the conversion before training.

## Remaining gaps and sources

The supplement and public Word2Vec program specify different initial readouts, negative samples and decay behavior. Their historical correspondence to Table 3 is unresolved. The release documents hardware-dependent thread ordering. Its finite word model initializes the input uniformly with variance $1/n$ and the readout at zero. The main analytic classification, coordinate calculations and application-specific limits are documented here. A general symbolic integration engine, an audit of every proof and empirical reproduction are outside this study.
