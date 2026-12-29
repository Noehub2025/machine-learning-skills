# Exploding and vanishing gradients in recurrent networks

## Conclusion and scope

Pascanu, Mikolov and Bengio propose two changes to training a recurrent neural network. **Global norm clipping** limits the step produced by an unusually large minibatch gradient while preserving its direction. A separate **directional penalty** encourages a recurrent transition to transmit the current task-error signal backward without changing its norm. The first intervention cannot restore a signal that vanished before gradients were accumulated. The second can make large gradients more likely, which explains why the authors use them together.

The supplied source is the nine-page International Conference on Machine Learning paper published in 2013. Its Equation 9 uses a ratio of norms, while Equation 10, the supplement and the historical code use a ratio of **squared** norms. The code also averages the penalty over eligible example–time pairs and differentiates it only through the current occurrence of the recurrent matrix. These choices change the update even when the two penalties have the same minimum. [Conference paper, §§3.2–3.3](https://proceedings.mlr.press/v28/pascanu13.pdf) · [Supplement, §2](https://proceedings.mlr.press/v28/pascanu13-supp.pdf) · [Released training code](https://github.com/pascanur/trainingRNNs/blob/3f5df3ffddccc42059cf9599dc75389f116aff85/RNN.py)

## Method coverage

| Operation | What it controls |
| --- | --- |
| Backpropagation through time | Adds the direct error at the current state to the error transported from later states. All time steps share the same parameters. |
| Clip the concatenated parameter gradient | Caps the norm of the vector about to enter plain stochastic gradient descent. The cap applies once across all weights and biases. |
| Penalize one-step change in error norm | Operates on each observed nonzero error direction. The historical approximation changes the recurrent weights directly and leaves input and output weights outside this derivative. |
| Diagnose propagation over a delay | Distinguishes long-range credit loss from a large final gradient dominated by short-range terms. The relevant delay depends on the task and the gradient horizon. |

## Construction and development

Bengio, Simard and Frasconi previously connected reliable state memory to the difficulty of assigning credit by gradient descent over long intervals. Backpropagation through time expands a shared recurrence into successive uses of the same weights. The effect of a loss at time $t$ on the state at $k<t$ includes the product of $t-k$ state Jacobians. A Jacobian here is the derivative of one hidden state with respect to the preceding one. A gradient can be large at the output while its component associated with an early input is already tiny. Conversely, a large contribution may overwhelm the other terms when they are added into one parameter gradient. [Bengio et al., 1994](https://doi.org/10.1109/72.279181) · [Pascanu et al., Eqs. 3–7](https://proceedings.mlr.press/v28/pascanu13.pdf)

If the nonlinearity has derivative bounded in magnitude by $\gamma$, the induced Euclidean norm of a one-step Jacobian is at most $\gamma\lVert W\rVert_2$. When that bound is $q<1$, transport over $d$ steps has norm at most $q^d$. Here $\lVert W\rVert_2$ is the largest **singular value**. Exceeding the bound does not imply explosion on any particular trajectory. Saturation, direction and successive matrices matter. For a constant linear recurrence, spectral radius below one guarantees eventual decay of matrix powers. Spectral radius above one permits exponential growth in an excited, observed direction. A nondiagonalizable matrix at radius one can exhibit polynomial growth; a nonnormal matrix may amplify some directions transiently even below radius one. These distinctions matter when choosing a diagnostic. The single largest eigenvalue of the learned recurrent matrix cannot replace measured transport along the actual states and task errors. [Conference §§2.1–2.2](https://proceedings.mlr.press/v28/pascanu13.pdf) · [Supplement, §1](https://proceedings.mlr.press/v28/pascanu13-supp.pdf)

Mikolov's earlier language-model approach clipped individual temporal components element by element. The 2013 update instead scales the complete gradient by one nonnegative coefficient. This makes the gradient parallel to its original value before a plain gradient-descent update. The proposed directional penalty addresses the opposite failure by sampling the directions supplied by the loss. Long short-term memory changes the architecture by adding a gated path for state and error. Those gates can selectively retain or forget information. The 2013 penalty instead changes the learning rule for an existing recurrent map. [Conference §3](https://proceedings.mlr.press/v28/pascanu13.pdf) · [Hochreiter and Schmidhuber, 1997](https://www.bioinf.jku.at/publications/older/2604.pdf)

## What the diagrams establish

Figures 1–2 follow one shared transition through time. Horizontal backward arrows carry error from later states, while vertical arrows add the local loss. Figures 3–5 illustrate a second interpretation with a one-unit system. Changing a bias can create or remove an attractor, but a particular initial state can also cross the boundary between two existing basins. Two almost equal initial states may then end far apart. The input-driven diagrams split each update into a recurrent map and an input displacement. This illustrates a source of large sensitivity over a finite trajectory. It does not imply that every training spike identifies a bifurcation.

Figure 6 shows an error surface for one sigmoid unit after 50 steps. A gradient step near the steep wall can cross the valley, while a shortened step follows the dashed trajectory. Clipping changes distance, without estimating curvature. Figure 7 shows success fractions across five seeds against sequence length for three different initializations. With the sparse tanh initialization, clipping alone succeeds over longer delays than plain training, and the added penalty extends the range again. The supplement plots raw gradient norm over update index, including a zoom that shows how an extreme spike can hide ordinary variation. [Conference Figures 1–7](https://proceedings.mlr.press/v28/pascanu13.pdf) · [Supplement, Figure 1](https://proceedings.mlr.press/v28/pascanu13-supp.pdf)

## Evidence and possible causes

In the temporal-order task, two symbols embedded among distractors determine one of four end-of-sequence labels. The Figure 7 runs used 50 hidden units, batches of 20, learning rate 0.01 without momentum, threshold 1, penalty coefficient 4, and at most five million updates. Success meant fewer than 1% errors on 10,000 fresh sequences. A separate model trained on varying lengths around 50–200 with coefficient 2 made no errors on 10,000 examples at each of ten tested lengths from 50 to 5,000. This shows generalization in that generator. It does not establish reliable recall of arbitrary symbols in natural sequences. The random-permutation experiment was harder, with two successes in five runs. [Conference §4.1](https://proceedings.mlr.press/v28/pascanu13.pdf) · [Supplement, §3.1](https://proceedings.mlr.press/v28/pascanu13-supp.pdf)

On Nottingham polyphonic music, test negative log likelihood per time step fell from 3.80 with plain minibatch descent to 3.48 with clipping and 3.36 with both interventions. On character-level Penn Treebank the corresponding next-character scores were 1.50, 1.42 and 1.41 bits per character. For prediction five characters ahead, clipping alone scored 3.89 and the combination 3.74; the table gives no plain-training baseline. Rates were tuned separately, including 0.001, 0.01 and 0.05 respectively for the three next-character conditions. On that task the best reported penalty coefficient was **constant** at 0.01. For the five-character task it started at 0.05 and decayed with update index $n$ as $0.05/(1+n/2800)$. The general statement about decreasing the penalty thus has a documented exception. Nottingham and MuseData also used some leaky hidden units. The comparisons establish performance of selected recipes, with limited evidence for isolating a causal role of preserving a particular delay. [Conference Table 1](https://proceedings.mlr.press/v28/pascanu13.pdf) · [Supplement, §§3.2.1–3.2.2](https://proceedings.mlr.press/v28/pascanu13-supp.pdf)

## Implement the method

### Compute the state gradients before applying either intervention

Inputs use row vectors for features and gradients. There are $B>0$ independent sequences of the same length $T\ge1$, $D$ input coordinates, $H$ hidden units and $C$ classes. $U$ has shape $D\times H$, $W$ is $H\times H$, and $V$ is $H\times C$. The biases $b$ and $c$ are vectors of sizes $H$ and $C$. All five parameters are shared across time. The worked caller uses the released **postactivation** state $h_t=\phi(z_t)$ and a fixed zero initial state. For tanh, $\phi'(z)=1-h^2$; for sigmoid, $\phi'(z)=h(1-h)$. The main paper instead writes a preactivation state $x_t$ with a transition that acts on $\phi(x_{t-1})$. Under matching initialization and readout the two can describe the same forward model, but their state coordinates and the norms of state errors differ. The release uses the former coordinates. $Y$ is one class per sequence for the terminal classifier; below, `one_hot` uses the model's class order and softmax acts within each row.

~~~
forward(P,input,h0):
    U,W,V,b,c = P
    h[0]=h0
    for t=1..T:
        z[t]=h[t-1] @ W + input[t] @ U + b
        h[t]=phi(z[t])
        logits[t]=h[t] @ V + c
    return h,logits

bptt(P,input,h,logits,weighted_labels):
    # Each entry (t,i,label,weight) is one supervised output. Weights encode the loss reduction.
    U,W,V,b,c=P; G=zeros_like(P); local[1..T]=zero matrices of shape [B,H]; loss=0
    for (t,i,label,weight) in weighted_labels:
        logp=log_softmax(logits[t][i]); p=exp(logp)
        loss -= weight*logp[label]
        e = weight*(p-one_hot(label,C))
        G.V += outer(h[t][i],e); G.c += e
        local[t][i] += e @ transpose(V)
    carry=zeros([B,H])
    for t=T down to 1:
        a[t]=local[t]+carry                 # total task derivative with respect to h[t]
        d=a[t]*phi_prime_from_output(h[t])
        G.W += transpose(h[t-1]) @ d
        G.U += transpose(input[t]) @ d
        G.b += sum(d,axis=batch)
        carry=d @ transpose(W)
    return loss,G,a                          # h0 is fixed, so carry is not a trainable gradient
~~~

A terminal classifier has only $B$ supervised outputs, each at $t=T$ with weight $1/B$. Middle states still receive nonzero total task derivatives through `carry`. A loss at an intermediate state contributes both to its own readout gradient and to earlier states' derivatives. Substituting only the gradient of each local readout into the penalty would leave most terminal-classification transitions unmeasured. [Released RNN.py, forward scan and gradients](https://github.com/pascanur/trainingRNNs/blob/3f5df3ffddccc42059cf9599dc75389f116aff85/RNN.py#L155)

### Differentiate the one-step penalty locally

Inputs are the cached postactivation states $h_t$, their total row gradients $a_t=\partial E/\partial h_t$, and the shared raw recurrent matrix $W$. Freeze $a_t$ and $h_t$ while constructing the penalty derivative. For the released state convention, $u=a_t\odot\phi'(z_t)$ and the error transported across the transition is $v=uW^\mathsf{T}$. The code penalizes $(\lVert v\rVert^2/\lVert a_t\rVert^2-1)^2$. The supervised loss still receives ordinary full backpropagation through time. The temporal sum in Equation 9 uses $(\lVert v\rVert/\lVert a_t\rVert-1)^2$ instead. In the paper's preactivation row convention with $x_t=\phi(x_{t-1})W+u_tU+b$, its corresponding transported vector is $(a_t W^\mathsf{T})\odot\phi'(x_{t-1})$. Moving the elementwise multiplication across $W^\mathsf{T}$ changes the map.

~~~
released_penalty(W,h,a):
    S=0; R=zeros_like(W); n=0
    for t=1..T, i=0..B-1:
        d=stop_gradient(a[t][i])
        q=dot(d,d)
        if q<1e-20: continue                 # compare squared norm, include equality
        u=d*stop_gradient(phi_prime_from_output(h[t][i]))
        v=u @ transpose(W)
        r=dot(v,v)/q
        S += (r-1)^2
        R += (4*(r-1)/q)*outer(v,u)          # derivative with u and d fixed
        n+=1
    if n==0: return 0,zeros_like(W),0         # portable empty-set choice
    return S/n,R/n,n
~~~

For $W=2$, $a=1$ and activation slope 1, the norm ratio is 2. Equation 9 gives penalty 1 and immediate derivative 2. The released squared ratio is 4, giving penalty 9 and derivative 24. If a second time/example pair has zero incoming gradient it is excluded from numerator **and** denominator. A second eligible pair instead changes the average. The historical code computes its derivative with symbolic placeholders and substitutes the cached values afterward. It divides the sum of mean penalties over batch rows by the sum of eligible fractions, equivalent to the average above when at least one pair qualifies. It does not protect the empty denominator; this caller returns zero extra gradient and records the count. For an exactly zero transported error with nonzero incoming direction the squared-ratio penalty is one, yet its direct derivative is zero there. The soft constraint cannot always revive a dead path. [Conference Eqs. 9–10](https://proceedings.mlr.press/v28/pascanu13.pdf) · [Supplement Eq. 5](https://proceedings.mlr.press/v28/pascanu13-supp.pdf) · [Released penalty and gradient](https://github.com/pascanur/trainingRNNs/blob/3f5df3ffddccc42059cf9599dc75389f116aff85/RNN.py#L187)

### Combine gradients, then clip them once

Inputs are the task gradient tree $G$, immediate penalty gradient $R$ for $W$, a nonnegative coefficient $\alpha$, positive finite threshold $\tau$, learning rate $\eta>0$, and a Boolean selecting clipping. All norms are Euclidean over every coordinate of all five tensors, counting the time-shared recurrent matrix only once. The historical `rescale` branch uses a special replacement when its preclip norm is NaN, infinite, negative or above $10^{10}$. The example's historical fallback requires finite current parameters and $0<0.02\eta<1$ to contract the recurrent matrix. The additional candidate-state finite check is a portable safeguard. `abort` returns the original parameters and signals the caller to stop.

~~~
update(P,G,R,alpha,eta,tau,clipping):
    require all_finite(P) and finite(eta,alpha,tau) and eta>0 and alpha>=0 and tau>0
    if alpha>0: G.W += alpha*R
    n=sqrt(sum(dot(flatten(g),flatten(g)) for g in G))
    if clipping and (not finite(n) or n<0 or n>1e10):
        require 0<0.02*eta<1
        direction=zeros_like(P); direction.W=0.02*P.W; flag="recurrent shrink"
    else:
        if not finite(n): return "abort",P,n
        scale = tau/n if clipping and n>tau else 1
        direction=scale*G; flag="ordinary step"
    candidate=P-eta*direction
    if any_nonfinite(candidate): return "abort",P,n
    return flag,candidate,n
~~~

With a two-coordinate total gradient $(3,4)$, threshold 2 gives $(1.2,1.6)$. Elementwise clipping would give $(2,2)$, changing direction. If a second tensor contributes gradient 12, the **global** norm becomes 13 and all three entries receive multiplier $2/13$. In plain descent a finite normal clipped step has length at most $\eta\tau$. The exceptional replacement is independent of $\tau$ and leaves every parameter except $W$ untouched. At $W=2$ and $\eta=0.01$ it gives $1.9996$. No gradient bound on the total optimizer displacement follows if momentum, a separate decay term, or an adaptive preconditioner is added later. [Conference Algorithm 1](https://proceedings.mlr.press/v28/pascanu13.pdf) · [Historical large-norm fallback](https://github.com/pascanur/trainingRNNs/blob/3f5df3ffddccc42059cf9599dc75389f116aff85/RNN.py#L218)

### Train and evaluate the temporal-order task

Inputs are a declared initializer, random seed, integer length bounds $10\le L_{\min}\le L_{\max}$, update budget and independent training and evaluation random streams. The released varying-length sampler includes the lower endpoint and excludes the upper one; fixed length uses that exact value. For the reported basic tanh initialization, draw independent $U,W,V$ entries with Gaussian standard deviation 0.1 and start $b,c$ at zero. The sigmoid comparison uses standard deviation 0.01. The smart tanh option samples from standard deviation 0.01, retains 15 entries per **stored row** of the row-vector recurrent matrix and rescales its spectral radius to 0.95. The paper calls these incoming connections; the source row convention corresponds to a source unit's outgoing connections. This is an initialization mask, not a training constraint. Use $D=6,H=50,C=4$ and reset hidden state to zero for each newly generated sequence. Pseudocode below uses terminal cross-entropy and the historical penalty/stabilization policy. The generator selects either the literal release or the written supplement; for the latter, use zero-based integer positions inside its inclusive real intervals (an explicit rounding convention). Supply a positive monitoring interval. The released default is every 20 updates. The exact check cadence for every published run is unverified. The monitor and generalization test use fresh independent draws.

~~~
order_batch(T,B,rng,generator):
    m=floor(T/10); require m>=1
    draw distractor IDs uniformly from {2,3,4,5} into symbols[T,B]
    for i=0..B-1:
        if generator=="release":
            k0=m+integer_uniform(0,m-1); k1=floor(T/2)+integer_uniform(0,m-1)
        else:                               # written supplement, inclusive integer draws
            k0=integer_uniform(ceil(0.1*T),floor(0.2*T))
            k1=integer_uniform(ceil(0.4*T),floor(0.5*T))
        v0,v1=two independent uniform bits
        symbols[k0,i]=v0; symbols[k1,i]=v1       # zero-based positions here
        label[i]=v0+2*v1
    return one_hot(symbols,6),label

evaluate_order(P,L,B,rng,generator):
    X,y=order_batch(L,B,rng,generator)
    _,z=forward(P,X,zeros([B,H]))
    pred=argmax_by_row(z[L],smallest_index_on_tie=true)
    return pred,sum(pred!=y)

fit_order(P,train_rng,eval_rng,Lmin,Lmax,steps,alpha,clipping,generator,monitor,interval):
    for step=1..steps:
        if Lmin==Lmax: L=Lmin
        else: L=integer_uniform(Lmin,Lmax-(1 if generator=="release" else 0),train_rng)
        X,y=order_batch(L,20,train_rng,generator)
        h,z=forward(P,X,zeros([20,H]))
        labels=[(L,i,y[i],1/20) for i=0..19]
        loss,G,a=bptt(P,X,h,z,labels)
        R=zeros_like(P.W)
        if alpha>0: omega,R,count=released_penalty(P.W,h,a)
        flag,P,rawnorm=update(P,G,R,alpha,0.01,1,clipping)
        if flag=="abort": return flag,P
        if step%interval==0 and monitor!="terminal only":
            if monitor=="Figure 7":
                require Lmin==Lmax
                _,errors=evaluate_order(P,Lmin,10000,eval_rng,generator)
                if errors<100: return "first hit",P
            else if monitor=="varying length":
                errors=0
                for batch=1..500:
                    length=integer_uniform(50,100,eval_rng)
                    _,miss=evaluate_order(P,length,20,eval_rng,generator)
                    errors+=miss
                if errors==0: return "first hit",P
    return ("finished" if monitor=="terminal only" else "no hit"),P

# Published varying-length criterion with the supplement's generator and interval convention.
status,P=fit_order(Pbasic_tanh,train_rng,eval_rng,50,200,5000000,2,true,
                   "supplement","varying length",interval)
if status=="first hit":
    for L in [50,100,150,200,250,500,1000,2000,3000,5000]:
        _,miss=evaluate_order(P,L,10000,independent_test_rng,"supplement")
        report L,miss/10000
~~~

For first marker B (bit 1) and second marker A (bit 0), the target index is 1. Reversing them yields index 2. When passing the zero-indexed symbol array to the recurrence, its first row is recurrent time 1. At $T=100$, the released generator places the first marker at 10–19 and the second at 50–59. Its file header places the first earlier. The supplement gives intervals $[0.1T,0.2T]$ and $[0.4T,0.5T]$, moving the second marker earlier than in the code. Use the same generator across training and evaluation and identify it when comparing results. For Figure 7, compare plain descent, clipping alone and the combined rule ($\alpha=4$), and count a seed at its **first** check below 100 errors in 10,000. A run with 80 errors at an intermediate check and 130 at budget expiry succeeds by that rule. With five runs, reported success fractions move in increments of 0.2. The separate varying-length experiment stops at zero errors on fresh mixed-length batches before the fixed-length test. A terminal-only score at a common budget answers a different comparison question. The released monitoring script uses its configured training length bounds for fresh evaluation draws and checks that the **percentage** error is below 0.0001 with finite evaluation cost, equivalent to zero errors for its default 10,000 examples. [Task generator](https://github.com/pascanur/trainingRNNs/blob/3f5df3ffddccc42059cf9599dc75389f116aff85/tempOrder.py) · [Supplement, temporal-order experiment](https://proceedings.mlr.press/v28/pascanu13-supp.pdf)

## Use and adapt the method

**Existing recurrent checkpoint.** Neither intervention needs a new layer or a change of inference weights. Copy the existing parameters and optimizer state if continuing an existing run. Switching on clipping or the directional term preserves the checkpoint's immediate predictions when the state initialization and evaluation inputs match. On the first training update the task gradient still reaches all trainable parameters. Only $W$ receives the additional immediate derivative, but adding it before global clipping can change the multiplier applied to every parameter. With momentum, existing velocity can move a parameter even when its data gradient is zero. Compare the baseline, clipping alone and the combined rule first under identical rate schedules, then with equal tuning budgets. If trainability improves but long-delay accuracy does not, inspect target alignment and actual memory demands before increasing the penalty.

**Character prediction with a finite training window.** A target five steps ahead belongs to the **same stream**. Preserve one hidden state per stream across chunks and detach it at the update boundary to implement truncated backpropagation through time. Carrying state lets earlier inputs influence later predictions, but the gradient cannot directly traverse a detached boundary. A padding mask alone would not turn the unrolled dense recurrence above into a correct variable-length batch if invalid states were updated. One portable implementation groups same-length unpadded chunks and discards incomplete windows. Use offsets and masks appropriate to the intended horizon.

Inputs are $B$ independent token streams cut from one training split, a horizon $d\ge1$, a fixed window $T$ and known vocabulary size $C$. Each input token is represented by a length-$C$ one-hot vector. Use only windows with all $T+d$ required tokens available in every stream. The generator advances each stream by $T$ after a complete window, so the extra target lookahead does not advance the carried state. Reset state when a new stream begins. The following portable caller uses $\sum_t\mathrm{mean}_{i\in B}$ of the cross-entropies, matching a time-summed loss. Report bits per predicted character on a separate stream with the same offset. Use an ordinary postactivation cell with 500 sigmoid units for the reported character experiment and set both bias tensors to zero and freeze them. In the no-bias caller omit those entries from the optimizer norm and update. The recurrent fallback remains available.

~~~
train_streams(P,streams,T,d,eta,alpha_schedule,threshold):
    Hcarry=zeros([B,H]); step=0
    for offset in 0,T,2*T,... while every stream has tokens through offset+T-1+d:
        X=one_hot(streams[:,offset:offset+T],C) permuted to [time,batch,C]
        labels=[(t,i,streams[i,offset+t-1+d],1/B) for t=1..T, i=0..B-1]
        h,z=forward(P,X,stop_gradient(Hcarry))
        if any_nonfinite(h[T]): return "stop",P
        loss,G,a=bptt(P,X,h,z,labels)
        G.b=0; G.c=0                       # both are frozen at zero
        alpha=alpha_schedule(step); R=zeros_like(P.W)
        if alpha>0: _,R,_=released_penalty(P.W,h,a)
        flag,P,_=update(P,G,R,alpha,eta,threshold,true)
        if flag=="abort": return "stop",P
        Hcarry=stop_gradient(h[T]); step+=1
    return "finished",P

heldout_bits(P,stream,d):
    require length(stream)>d
    inputs=one_hot(stream[0:length(stream)-d],C) with a singleton batch axis
    _,z=forward(P,inputs,zeros([1,H]))
    n=length(stream)-d
    return -sum(log_softmax(z[t][0])[stream[t-1+d]] for t=1..n)/(n*log(2))
~~~

The historical character experiment used a 200-step window and clipping threshold 45 on a time-summed cost. The music experiment used a **time mean** and threshold 8. Rescaling a loss changes the task gradient and the frequency of clipping. It can even change which examples pass the penalty's squared-error cutoff. Re-estimate the raw gradient distribution when changing units or denominators. The paper suggests inspecting typical preclip norms (roughly half to ten times their average worked in its trials). Record the median, tail and fraction clipped, then choose the threshold and peak rate against a validation metric under equal budgets. A lower $\eta$ with rare clipping and a higher $\eta$ with frequent clipping can lead to different models. Use the host's warmup, decay and duration as controlled choices when porting. [Supplement, §§2.1 and 3.2](https://proceedings.mlr.press/v28/pascanu13-supp.pdf)

## Specific limits and candidate improvements

A one-step norm near one does not establish that the task retained identifiable information from the first symbol. New local losses enter the gradient at every time step, and the direction of a propagated vector can rotate. To test whether the selected delay survives, inject **only one final error direction** and transport it backward over the desired lag without adding intermediate readout errors. Compare models on identical held-out sequences, with matched output tasks and evaluation mode. This is a diagnostic proposal and does not change the optimizer.

Inputs are a trained postactivation model, one labeled held-out sequence of length $T$ and a lag $0\le d\le T$. Let $g_T$ be the derivative of the terminal cross-entropy with respect to the final stored hidden state. Normalize the direction after each transport and add log magnitudes to avoid a long product underflowing. A vanishing terminal direction provides no probe. A later zero means complete loss along this direction. Use a numerically stable Euclidean norm.

~~~
log_transport(P,X,label,d):
    h,z=forward(P,X,zeros([1,H]))
    e=softmax(z[T][0])-one_hot(label,C)
    v=e @ transpose(P.V); m=norm(v)
    if not finite(m) or m==0: return "no terminal direction",empty
    v/=m; total=0
    for t=T down to T-d+1:
        v=(v*phi_prime_from_output(h[t][0])) @ transpose(P.W)
        m=norm(v)
        if not finite(m): return "invalid",empty
        if m==0: return "zero",-infinity
        total+=log(m); v/=m
    return "valid",total
~~~

For a scalar slope of $1/2$ at every step, a lag of three yields $3\log(1/2)$, even if intermediate readouts produce large local errors. Report the distribution of log gains by lag, the count of undefined probes and held-out task accuracy. A gain near zero on the log scale means roughly preserved magnitude in the selected direction. It says nothing about other state directions or whether the output is correct. A method that improves the diagnostic but loses on the actual long-delay task has failed the task comparison.

Dense recurrence costs about $O(TBH^2)$ multiply-adds for state transitions and the same order for reverse transport, plus input and readout projections. The historical local penalty adds batched matrix products and cached states and state gradients of order $TBH$, while global clipping scans $O(|P|)$ entries once. On multiple devices aggregate gradients with their correct loss weights before computing the global norm. With sharded parameters, sum squared norms across disjoint shards exactly once. Serving requires one causal recurrent pass, no penalty, gradient or clip. Truncation can save training memory but cannot recover credit to an event beyond its detached window. If the task requires selective long-term storage, compare a gated recurrence at matched compute and task performance.

## Remaining gaps and sources

The authors' Theano repository supplies synthetic task generators and a training script for a subset of their experiments. Its default selects the memorization task with coefficient 2 rather than the Figure 7 temporal-order setting. A separate executable replay of the natural-task runs was not identified in that repository. The supplied paper and supplement describe their settings. The masked-pair handling, stream example and lag diagnostic state their portable choices. No training or task reproduction was performed for this study. Source record
