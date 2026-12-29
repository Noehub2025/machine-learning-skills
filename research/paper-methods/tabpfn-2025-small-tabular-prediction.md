# TabPFN for prediction on small tables

## What the Nature model learns

A factory has 900 labelled parts and wants failure probabilities for 40 more. The Tabular Prior-data Fitted Network (TabPFN) can take those labelled rows and the 40 feature rows as one input. The classifier reads a probability vector from the target position of each new row. Its weights already encode a way of learning from examples. A separate regression checkpoint uses the same idea to predict a distribution over a numerical target. Each task still needs a known target, a consistent feature schema and representative labelled examples. The network does not need the synthetic training generator to make these predictions. [Hollmann et al., Nature 637, 319–326, Figs. 1–2 and Methods](https://doi.org/10.1038/s41586-024-08328-6)

The strongest practical evidence is for repeated supervised learning on small tables. Across 29 classification and 28 regression datasets, the default v2 models performed well against tuned tree models at low **per-dataset** fit-plus-predict cost. A comparison on a new problem should budget separately for acquiring or training the checkpoint, preparing a new context and serving subsequent queries. Exact reproduction of the original pretraining distribution remains open. The authors withheld its generator. [Main paper, Fig. 4, Methods and Code availability](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/)

The general prior-data fitted network (PFN) already learned predictions by hiding labels on simulated tasks. The first tabular PFN combined a neural-network prior and a structural causal model prior and encoded a row into a transformer token. Its primary benchmark admitted at most 1,000 training examples, 100 numerical features, ten classes and no missing values. Nature v2 learns over feature groups *within* each row and over labelled reference rows *within* each group. It broadens the task generator and supports distributional regression. Half-normal tails and optimizing held-out predictive log likelihood were already available in the PFN framework. Synthetic causal graphs provide realistic dependencies for prediction. They do not identify causes in the real table. [Earlier PFN study](pfn-2022-prior-data-fitted-networks.md) · [First TabPFN, §§3–5 and Appendix E](https://arxiv.org/html/2207.01848v6) · [Nature, Methods](https://doi.org/10.1038/s41586-024-08328-6)

## Generate a learning problem, then withhold its answers

A structural causal model draws a directed acyclic graph, a function at each connection and a source of noise. One draw defines a *table*. Reuse the graph parameters for its rows. If every row used unrelated functions, the labelled context would convey little about a new row. The paper samples graph size and redirection probability, can combine disconnected components, and reads selected intermediate nodes as observed features and a target. Edges include neural functions, prototype-based categorization with independently drawn embeddings for onward propagation, tree rules and noise. Optional post-processing warps or bins predictors and masks cells independently. Some root inputs mix prototypes shared across rows. The report below gives an executable-in-principle **subprior** with narrower choices to make the sampling order explicit. Its probabilities and graph aggregation are illustrative. The unreleased mixtures, rejection rules and exact random streams cannot be inferred from the figures. [Fig. 2 and Methods, “Details on the causal generative process”](https://doi.org/10.1038/s41586-024-08328-6)

**Definitions for the episode.** Rows and classes use zero-based indices. Inputs are task type, context count $C\ge 2$, query count $Q\ge 1$, feature count $F\ge 1$, graph size $V\ge F+2$, and a source of independent random draws. The graph below is a single tree. Each predictor is read from a node distinct from the target node. Uniform draws from finite sets and all tie rules are explicit. The caller chooses these positive sizes within its memory budget.

```text
episode(kind,C,Q,F,V,rng):
    repeat at most 100 times:                                  # illustrative rejection limit
        parent[0] = none
        for v = 1..V-1:
            u = uniform_integer(0,v-1)
            parent[v] = parent[u] if u>0 and Bernoulli(0.5) else u
            op[v] = uniform_choice([smooth, split, category])
            a[v], b[v], threshold[v], low[v], high[v] = independent standard normals
            if op[v] == category:
                proto[v,0:2], embed[v,0:2] = two independent pairs of standard normals
        type[0]=continuous
        type[v>0]=categorical if op[v]==category else continuous
        eligible = nodes of type categorical for classification, continuous for regression
        if eligible is empty: continue
        t = uniform_choice(eligible)
        cols = sample F distinct nodes from all nodes except t, in sampled order
        for r = 0..C+Q-1:
            latent[0]=normal(0,1); observed[0]=latent[0]
            for v = 1..V-1:
                x = latent[parent[v]] + normal(0,0.1)          # new noise for each row and edge
                if op[v]==smooth: latent[v]=tanh(a[v]*x+b[v]); observed[v]=latent[v]
                if op[v]==split: latent[v]=low[v] if x<=threshold[v] else high[v]; observed[v]=latent[v]
                if op[v]==category:
                    j = first argmin over k in [0,1] of abs(x-proto[v,k])
                    observed[v]=j; latent[v]=embed[v,j]
            X[r,:]=observed[cols]; y[r]=observed[t]
            for j=0..F-1: if Bernoulli(0.05): X[r,j]=missing
        order = random_permutation(C+Q)                         # same row map for X and y
        I=order[:C]; J=order[C:]
        if kind==classification and set(y[I])!={0,1}: continue
        if kind==regression and population_std(y[I])==0: continue
        return X[I], y[I], X[J], y[J], J, type[cols]
    signal no admissible episode; do not commit a partial optimizer step
```

For example, if node 2 encodes category 1 as latent value $-3$, a child of node 2 receives $-3$ plus noise. A feature read at node 2 is still 1. Returning its embedding as a category or including target node 2 in the predictors changes the task. With row order $(2,0,3,1)$ and $C=2$, rows $(2,0)$ supply context. The loss compares predictions for rows $(3,1)$ against their withheld targets in the same order.

## Represent context and query rows

For one ensemble member, choose all transformations using the context. Keep the fitted mappings, the member's feature order and any random feature-position vectors fixed across query batches. The original library can append quantile-transformed columns and singular value decomposition components, shuffle category codes or use a power transform. Its classification default mixes a quantile/expanded view and an identity view. Its regression default also includes a power/one-hot view. Missing categories and unseen categories have different meanings. The archive's outer ordinal encoder uses $-1$ for unknown categories and carries missing values separately. The following identity-feature member uses the paper's grouping and linear encoders, with finite-value guards and simple statistics specified so that another implementer can reproduce the example. Checkpoint use must select and load its own encoder steps, scales, padding, weights and preprocessing configuration. [Nature, Methods, “Inference details”](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/) · [Archived v2.0.0 source, preprocessing.py, model/loading.py and model/encoders.py](https://zenodo.org/records/13981285)

**Definitions for preparation.** The context and query feature matrices have shapes $C\times F$ and $Q\times F$. The context supplies $C$ observed targets. Each query has a unique caller-supplied identifier (its position suffices). The schema records whether each column is numerical or categorical. The member's permutation $\pi(k)$ sends original class index $k$ to a model class. Its feature permutation reorders columns identically for every row. Group width $g$ and hidden width $d$ come from the chosen architecture. The tutorial marks a missing value with $-2$ and a present value with zero. It uses the context mean as the query target substitute. A target transform $h$ is fitted only on the standardized context and must be strictly increasing with a valid inverse on the model borders. Examples below use $h(z)=z$ and $h(z)=z/2$.

```text
prepare(Xc,yc,Xq,query_ids,schema,kind,pi,perm,g,h,weights,position_draws):
    require C>0, valid schema, aligned row IDs and at least one feature; require finite numeric yc for regression or observed class labels for classification
    X = concatenate_rows(Xc,Xq)
    for j in schema:
        if categorical(j):
            codes = sorted distinct nonmissing Xc[:,j] mapped to 0,1,...
            use codes on all rows; preserve missing; map an unseen nonmissing category to -1
        valid = finite encoded values in context column j
        mu = mean(valid) if any else 0
        sd = population_std(valid) if nonempty and nonconstant else 1
        for row r:
            v = encoded X[r,j]
            value[r,j] = (v-mu)/sd if finite else 0
            flag[r,j] = 0 if finite else -2
    reorder both arrays by perm; pad both on right with zeros to a multiple of g
    G = padded_feature_count/g
    require position_draws has G fixed vectors of length d/4 for this member
    for j in 0..G-1: pos[j] = W_pos * position_draws[j] + b_pos    # inside the gradient graph
    for j in 0..G-1, each row r:
        ix = j*g : (j+1)*g
        H[r,j] = W_x * concatenate(value[r,ix],flag[r,ix]) + b_x + pos[j]
    if kind==classification:
        labels = sorted_unique(yc); K=len(labels); require 2<=K<=10 and pi permutes [0,K)
        zc = [pi[index(labels,y)] for y in yc]
    else:
        mu_y=mean(yc); sd_y=population_std(yc); require sd_y>0
        zc = h.fit_on_context_and_apply((yc-mu_y)/sd_y)         # identity is already fitted
    for r in all rows:
        v = zc[r] if r<C else mean(zc)
        if kind==classification: v = count(unique(zc) < v)     # archive rank encoder
        H[r,G] = W_y * [v, (0 if r<C else -2)] + b_y
    return H, C, query_ids, state{labels,pi} or state{mu_y,sd_y,h=fitted h}, as appropriate
```

The same input projection applies to all feature groups. The target has a separate projection and position. For the paper's subspace position scheme, sample one standard normal vector of dimension $d/4$ per group and apply a shared learned linear map into $d$ dimensions. Reuse that result for every row. The default checkpoint groups two predictors. A nondefault model may group one. Grouping couples the two features before attention. Arbitrary feature permutations can change their partners, so ensembling over permutations can help even though the attention operation itself treats positions symmetrically. The paper describes a random row ID to distinguish duplicate samples. The archived wrapper instead hashes each transformed row with a salt and resolves collisions for context rows. The identity variant above does not append a row ID. The archive also includes optional outlier handling, clipping, unused-feature scaling and different variance conventions. [Fig. 1b and Methods](https://doi.org/10.1038/s41586-024-08328-6) · [Archived code, AddFingerprintFeaturesStep, normalize_data and get_encoder](https://zenodo.org/records/13981285)

For context values $(2,4)$ and two query rows (a missing value followed by 6), the encoded values are $(-1,1,0,3)$ and the corresponding flags are $(0,0,-2,0)$. Including 6 in the normalizing statistics changes even the representation of the labelled rows. Query targets are never given to the encoder. In particular a true query class of zero cannot be represented as an observed class-zero input.

## Alternate attention axes and read a query target

**Definitions for the forward pass.** The state $H$ has shape $(C+Q)\times S\times d$. There are $S=G+1$ slots, where $G$ is the feature-group count. The last slot, $S-1$, holds the target. The $L$ blocks use separate learned projections and feed-forward weights. The archived loader turns off learned affine parameters in layer normalization. The two block maps have widths $d\to4d\to d$ and the standard decoder uses $d\to4d\to O$ for $O$ class or bar outputs. The hidden-coordinate normalization subtracts the mean and divides by the square root of population variance plus the configured numerical epsilon. Standard multi-head attention projects to head-specific queries, keys and values, applies softmax over source indices only, then concatenates head outputs and applies an output projection. Normalization is over hidden coordinates at each cell. The following gives the documented three-sublayer post-normalization block; the archive also permits checkpoint-configured variants. We use evaluation mode for prediction. GELU denotes the Gaussian error linear unit and ReLU the rectified linear unit. The archive builds a two-linear-layer feed-forward network and a separate two-linear-layer GELU decoder. All block and decoder parameters belong to the checkpoint.

```text
attend(qrow, sources, params, query_mode):
    for head a:
        khead = 0 if query_mode=="test_shared_kv" else a
        q = Wq[params,query_mode,a] * qrow               # use trained query set if distinct
        for j in sources:
            k[j] = Wk[params,khead]*sources[j]; v[j] = Wv[params,khead]*sources[j]
        w = softmax([dot(q,k[j])/sqrt(head_width) for j in sources], axis=j)
        head_out[a]=sum_j w[j]*v[j]
    return Wo[params]*concatenate(head_out)

forward(H,C,weights):
    for layer l = 0..L-1:
        for r,s in all rows and slots:                  # each stage reads one immutable input
            A[r,s] = norm_l1(H[r,s]+attend(H[r,s], H[r,all_slots], l.feature,"ordinary"))
        for s,r in all slots and rows:
            mode = "test_shared_kv" if r>=C and checkpoint shares test keys else "ordinary"
            B[r,s] = norm_l2(A[r,s]+attend(A[r,s], A[0:C,s], l.sample,mode))
        for r,s:
            Hnext[r,s] = finish_l(B[r,s])
        H = Hnext
    U=H[C:,S-1,:]                                       # [Q,d]
    return (U=U, logits=decode(U))

finish_l(z):
    v = W2_l * activate_l(W1_l*z)                        # bias-free GELU or ReLU per checkpoint
    return norm_l3(z+v)

decode(U):
    for query row i:
        logits[i] = D2 * GELU(D1*U[i]+d1) + d2          # class / bar decoder weights and biases
    return logits
```

Fig. 1b illustrates 12 repeats. A test row can combine its own features, including its unknown-target token, in the first stage. Its target token can then read the context target tokens in the second stage. Adding another query with an extreme feature never adds a source key in that second stage. On a single head with equal scores and context values $(2,8)$, the result before residual is 5, even if another query's value would be 100. Using 100 as a key/value or masking the whole target column changes the result. Context rows see **all context rows**, including themselves. This is a context/query split, not a causal mask based on row order. [Nature, Fig. 1 and Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/) · [Archived PerFeatureEncoderLayer.forward and PerFeatureTransformer._forward](https://zenodo.org/records/13981285)

For repeated inference, run only the context through the blocks once. At each layer save the sample-attention key and value projections of the first $C$ rows of $A$ for each slot, before its row-attention update. Keep only head zero per cell for test attention when the checkpoint shares test K,V. On a later query, compute its within-row A, project the query, softmax over the saved C context keys and aggregate the matching saved values, then finish the block normally. Replay this at every layer and read the final target slot. Bind these caches to the exact context, labels, transforms, feature positions, checkpoint and ensemble member. New context labels or adapted weights invalidate affected entries. A separate query path with the same weights, fitted encoders and randomness gives the same mathematical result as the combined pass, up to numerical precision. Fitting feature transforms on the query batch breaks this equivalence. [Nature, “Details on the neural architecture”](https://doi.org/10.1038/s41586-024-08328-6) · [Archived layer.py and inference.py](https://zenodo.org/records/13981285)

**Definitions for the cache.** The fitted member fixes its preprocessing, parameters, feature-position draws and label vocabulary. For cache construction, use only context rows of the prepared state. For a later query, reuse fitted maps and the context-derived missing-label substitute to produce its input slots. Equivalently, the portable `prepare` can be run with the same context and the new query and only the query rows retained. Cache arrays are immutable after publication. Here `finish_l`, `attend` and `decode` are the functions in the preceding block.

```text
build_cache(H_context,member):
    H=H_context; staged={}
    for l in layers:
        for r,s: A[r,s]=norm_l1(H[r,s]+attend(H[r,s],H[r,:],l.feature,"ordinary"))
        heads_to_store=[0] if member.shares_test_kv else all_heads
        for each (s,a,j) in slots × heads_to_store × context_rows:
            staged[l,s,a,j]=(Wk[l.sample,a]*A[j,s], Wv[l.sample,a]*A[j,s])
        for r,s:
            B[r,s]=norm_l2(A[r,s]+attend(A[r,s],A[:,s],l.sample,"ordinary"))
            nextH[r,s]=finish_l(B[r,s])
        H=nextH
    require all stored pairs and fitted numeric state valid and finite
    return immutable(staged, member.version)             # previous valid cache survives failure

cached_predict(H_query,member,cache):
    require cache.version == member.version for context, maps, position draws and weights
    H=H_query
    for l in layers:
        for i,s: A[i,s]=norm_l1(H[i,s]+attend(H[i,s],H[i,:],l.feature,"ordinary"))
        for i,s:
            for a in all_heads:
                khead=0 if member.shares_test_kv else a
                K,V=cache[l,s,khead,all_context_rows]    # one vector pair per context row
                q=Wq[l.sample,member.test_query_mode,a]*A[i,s]
                headout[a]=sum_rows(softmax_rows(K*q/sqrt(head_width)) * V)
            z=norm_l2(A[i,s]+Wo[l.sample]*concatenate(headout))
            nextH[i,s]=finish_l(z)
        H=nextH
    return H[:,last_slot],decode(H[:,last_slot])         # classify/regress consume identical logits
```

For two equal attention scores and distinct head-specific context values $(2,4)$ and $(8,12)$, ordinary context attention produces head outputs $(3,10)$. A test query configured to share the first head's keys and values gets $(3,3)$ in both the combined and cached path. Changing the second first-head context value from 4 to 8 changes the equal-weight output from 3 to 5. A cache made before that change must be discarded.

## What the two training heads optimize

**Definitions for learning.** Train one checkpoint for one task type. For regression let $b_0<\cdots<b_M$ be fixed borders shared by all episodes, with $M\ge2$. The paper placed borders at cumulative probability increments of $1/5000$ using standardized synthetic targets. Interior bar $j$ has a constant density. The two outer bars attach half-normal tails at $b_1$ and $b_{M-1}$. For edge-bar width $w$, set $s=w/\Phi^{-1}(0.75)$, where $\Phi^{-1}(0.75)\approx0.67448975$ is the unit half-normal median. For outward distance $a\ge0$, the half-normal log density is $\log f(a;s)=\tfrac12\log(2/\pi)-\log s-a^2/(2s^2)$. In the algorithm, evaluate it directly in log space. Use a stable log-softmax. An observation on an interior border belongs to the lower bar, as in the archived training criterion.

```text
log_density(z, logits, b):
    j=clamp(lower_bound(b,z)-1,0,M-1); logp=log_softmax(logits)[j]
    if j==0: return logp+log_halfnormal(max(0,b[1]-z),(b[1]-b[0])/0.67448975)
    if j==M-1: return logp+log_halfnormal(max(0,z-b[M-1]),(b[M]-b[M-1])/0.67448975)
    return logp-log(b[j+1]-b[j])

one_update(theta,adam_state,kind):
    losses=[]
    for each of B independent episode draws using supplied C,Q,F,V and group width g:
        Xc,yc,Xq,yq,J,schema = episode(kind,C,Q,F,V,rng)
        feature_order=random_permutation(F); positions=normal_array(ceil(F/g),d/4)
        H,C,J,state = prepare(Xc,yc,Xq,J,schema,kind,identity,feature_order,g,identity,theta,positions)
        _,logits = forward(H,C,theta)
        for i, orig_id in enumerate(J):
            if classification:
                loss[i] = -log_softmax(logits[i,:len(state.labels)])[index(state.labels,yq[i])]
            else:
                z=(yq[i]-state.mu_y)/state.sd_y
                loss[i] = -log_density(z,logits[i],b)
        losses.append(mean(loss over query i))
    grad = backward(mean(losses), theta)                 # includes W_pos,b_pos; excludes random draws
    propose parameters and moments with Adam(grad, theta, adam_state, scheduled_rate)
    if loss, grad, proposed parameters or moments nonfinite: discard proposal and signal failure
    commit theta and adam_state together; advance successful-update count
```

For borders $(0,1,3,4)$, $z=2$ belongs to the middle bar. A mass of $0.6$ gives density $0.6/2=0.3$ and loss $-\log(0.3)$. Treating 0.6 as a density changes the reported likelihood. The fixed width term does not change the logit gradient for that observation. In a batch of equal 128-query episodes, the mean of episode means equals the mean over all queries. With unequal counts, the latter gives longer episodes more influence. Splitting one table into several contexts changes what each prediction can condition on. The archive exposes the criterion and neural modules, not a script that regenerates the paper's training runs. For a new training design, initialize trainable layers using its chosen initialization or resume its exact weights, optimizer moments, scheduler position and random state. Do not carry a context cache through gradient updates. [Nature, “Training details” and “Regression details”](https://doi.org/10.1038/s41586-024-08328-6) · [Archived FullSupportBarDistribution.forward](https://zenodo.org/records/13981285)

Published final runs used about two million updates of 64 datasets each, roughly 130 million synthetic datasets per model, and approximately two weeks on eight RTX 2080 Ti graphics processors per run. Context length was sampled up to 2,048, with 128 held-out rows. Feature counts came from a scaled beta law on 1–160; reducing row counts kept tables below 75,000 cells. The authors used Adam, linear warmup, cosine annealing and a learning-rate search over 0.0001–0.0005. The paper does not establish an exact seed, selected rate or warmup duration for every checkpoint. These are development costs and settings, distinct from a few seconds of downstream inference. [Nature Methods, “Training details”](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/)

## Return predictions in the caller's units

**Definitions for classification.** A member bundles frozen weights, its fitted feature and label maps, temperature $T>0$, the prepared state $H$, the context size $C$ and the local query IDs. Each member covers the same original class set and query IDs exactly once. Labels are ordered by the context class encoder. Sum buffers are zero-initialized and indexed by original query ID. The code uses the released default of averaging probabilities, four members and $T=0.9$. For an explicitly ordered vocabulary, return probabilities labelled by their class names. One member is a valid simpler configuration. At exact prediction ties the first class in the recorded order wins.

```text
classify(members,requested_ids):
    require at least one member; if no queries return empty rows
    original_labels=members[0].original_labels; K=len(original_labels); verify all vocabularies match
    for m in members:
        _,logits = forward(m.H,m.C,m.weights)
        for row,id in enumerate(m.query_ids):
            p = softmax(logits[row,0:K]/m.T)
            for k in 0..K-1: acc[id,k] += p[m.pi[k]] / len(members)
    for id in requested_ids:
        p=acc[id]/sum(acc[id])
        emit id, pairs(zip(original_labels,p)), original_labels[first_argmax(p)]
```

For original classes $(A,B,C)$, a permutation $(2,0,1)$ sends A to model class 2. A model prediction $(0.7,0.2,0.1)$ therefore means $(0.1,0.7,0.2)$ in original order. With an identity member giving $(0.2,0.6,0.2)$, the ensemble gives $(0.15,0.65,0.20)$ and returns B for that query ID. Using the inverse permutation as a gather index would give a different class. Guarding the slice to $K$ classes independently of temperature handles a native head wider than the context class set. The archived wrapper puts its explicit slice inside the $T\ne1$ branch and can also select columns with a permutation. [Archived ClassifierEnsembleConfig, TabPFNClassifier.predict_proba and predict](https://zenodo.org/records/13981285)

**Definitions for regression.** Every member uses the same original labelled rows and the same outer target mean $\mu$ and population standard deviation $\sigma>0$. Each member may fit a different increasing $h$ on the standardized context. The $M+1$ model borders form the reference output grid in standardized coordinates. For each member, compute $f_j=h^{-1}(b_j)$ and require finite, strictly increasing borders. A failed transform stops this request before emitting a partial mixture; retry with a valid fitted transform and its newly prepared member. CDF means cumulative distribution function. The interpolation below redistributes mass linearly between *finite grid marks*, and puts all residual mass inside the two outside **bins**. The reported full-support distribution subsequently gives those bins half-normal tails. This approximates nonlinear changes of variable. Its outer densities depend on the half-normal convention, and the archived v2.0.0 implementation differs as described below. The default is an arithmetic mean of eight probability vectors.

```text
regrid(p,f,b):
    A[0]=0; A[M]=1
    for j=1..M-1:
        x=b[j]
        if x<=f[0]: A[j]=0
        else if x>=f[M]: A[j]=1
        else:
            k=clamp(lower_bound(f,x)-1,0,M-1)
            A[j]=sum(p[:k])+p[k]*(x-f[k])/(f[k+1]-f[k])
    return [A[j+1]-A[j] for j=0..M-1]

regress(members,requested_ids,predict_logits=(m -> forward(m.H,m.C,m.weights).logits)):
    require at least one member; if no queries return empty rows
    mu,sigma,b=members[0].mu,members[0].sigma,members[0].b; require all members share these
    M=len(b)-1
    for m in members:
        logits=predict_logits(m)
        f=m.fitted_h.inverse(b)
        verify finiteness and increasing order before regridding
        for row,id in enumerate(m.query_ids):
            mass=softmax(logits[row]/m.T)
            acc[id]+=regrid(mass,f,b)/len(members)
    u=mu+sigma*b                                       # original target units
    for id in requested_ids:
        p=acc[id]; require finite, nonnegative up to roundoff, and sum close to 1
        p=max(p,0)/sum(max(p,0))
        a=(u[1]-u[0])/0.67448975; c=(u[M]-u[M-1])/0.67448975
        centers=(u[0:M]+u[1:M+1])/2
        centers[0]=u[1]-a*sqrt(2/pi); centers[M-1]=u[M-1]+c*sqrt(2/pi)
        emit id, (p,u,half_normal_tails), dot(p,centers)
```

For $b=(0,1,2)$ suppose two members each predict bin masses $(0.6,0.4)$. Under the identity transform the masses stay the same. Under $h(z)=z/2$, the inverse borders $(0,2,4)$ put only $0.3$ to the left of the shared interior mark 1. Averaging on the shared grid gives $(0.45,0.55)$. With $\mu=10$ and $\sigma=2$, the borders in original units are $(10,12,14)$. The two tail means are about $9.634$ and $14.366$, giving an ensemble mean of about $12.237$. Applying an inverse nonlinear transform to a mean generally fails to recover the mean in original units. To sample, draw a bin using its mass and then a uniform interior value or a half-normal distance outward from its inner border. Exact tail quantiles require the inverse distribution function of that tail. The archive's mean has this tail correction. Its inherited quantile routine uses finite-bin interpolation, and its `sample` method calls that routine. The outward half-normal sampler above gives the modeled full-support law. [Nature, “Regression details”](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/) · [Archived regressor.py, utils.py and model/bar_distribution.py](https://zenodo.org/records/13981285)

**A consequential release difference.** Let $l$ denote the left border and $w$ the interval width. In v2.0.0, `utils._cdf` evaluates $x-l/w$ before clamping. For $x=2$ in $[1,3]$, this gives 1 after clipping. The v2.1.3 expression $(x-l)/w$ gives $0.5$. This report uses the mathematical interpolation. Rerunning a newer package or implementing that correction cannot settle which scores in the publication would change. The exact evaluation path matters. [Publication archive, utils._cdf](https://zenodo.org/records/13981285) · [v2.1.3, commit 95c50a0, utils._cdf](https://github.com/PriorLabs/TabPFN/blob/95c50a0ed7ad627c229d7c4b27323f07ac8fc13c/src/tabpfn/utils.py)

## What the results and figures support

- **Comparison population.** The primary classification test included 29 AutoML Benchmark datasets with up to 10,000 rows, 500 features and ten classes. The 28 regression datasets came from that benchmark and OpenML-CTR23. Each dataset contributed ten aligned 90/10 splits. The authors averaged scores over those splits and rescaled each dataset from worst to best in the compared set before averaging across datasets. Error intervals are 95%. Tuning used five-fold validation with receiver operating characteristic area under the curve (ROC AUC) or root mean squared error (RMSE). Accuracy and the coefficient of determination $R^2$ were secondary. Development datasets were selected separately and used for prior and wrapper choices. [Nature, Fig. 4 and Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/) · [Supplementary Tables 5–6](https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41586-024-08328-6/MediaObjects/41586_2024_8328_MOESM2_ESM.pdf)
- **Default and tuned results.** Fig. 4 gives default normalized ROC AUC of 0.939 for TabPFN versus 0.752 for CatBoost and normalized higher-is-better regression scores of 0.923 versus 0.872. Its scatter plots contain datasets on both sides of the equality line. In Supplementary Table 2, for example, the four-hour-comparison columns on kin8nm give negative RMSE $-0.0626$ for AutoGluon and $-0.0660$ for TabPFN with post hoc ensembling. Those raw units depend on the dataset. [Nature, Fig. 4a–b](https://doi.org/10.1038/s41586-024-08328-6) · [Supplementary Tables 1–4](https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41586-024-08328-6/MediaObjects/41586_2024_8328_MOESM1_ESM.pdf)
- **Time and tuning.** Fig. 4c plots normalized score against mean per-table fit-plus-predict seconds, on a nonlinear time axis. Fig. 5c–d separately compares ensemble methods. The default classification pipeline averaged 2.8 seconds and exceeded the four-hour AutoGluon classifier on the aggregate. For regression the paper reports that its *tuned ensemble* needed 300 seconds to exceed four-hour AutoGluon. The 4.8-second default regression result compares against individual baselines in Fig. 4. All used eight CPU cores, and TabPFN also used an RTX 2080 Ti. Extended Data Fig. 2 checks GPU baselines. Methods describes four classification and eight regression predictions; Extended Data Table 5 lists eight for both. The archived public defaults are four and eight. “One pass” describes one member. [Figs. 4–5 and Extended Data Figs. 1–2, Table 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/) · [Archived constructors](https://zenodo.org/records/13981285)
- **Distributional behavior and transfer.** Fig. 3 plots several toy functions and a multimodal diffraction distribution as slit width or separation changes. A histogram head can represent two modes even when its mean falls between them. Fig. 6 shows density and generated rows on German Credit, a two-dimensional projection of digit embeddings, and a sine-task fine-tuning example. Extended Data Fig. 4 varies task offset across 50 runs. None of these panels measures privacy, causal discovery or calibration on unseen populations. In an independent simulation study, 95% intervals on extrapolated quadratic data covered only $0.4287$ and $0.6817$ at $n=11$ and $n=31$. [Nature, Figs. 3, 6 and Extended Data Fig. 4](https://doi.org/10.1038/s41586-024-08328-6) · [Zhang et al., Appendix, Tables 9–10](https://arxiv.org/html/2505.20003v2)

The authors' explanation is that training across diverse tasks teaches a predictor how to use small labelled contexts. The likelihood objective supports that interpretation under the generator's distribution. The benchmark compares entire systems: task prior, number of updates, architecture, hardware, preprocessing and ensembling all differ. Its robustness panels perturb input attributes or split datasets into groups; they do not isolate the benefit of feature-axis attention or a particular prior component. For that question, compare two architectures trained on identical sampled tables and budgets, with matched capacity and the same wrapper. Then hold architecture fixed and vary one generator component. Track per-table performance, likelihood, calibration, elapsed time and uncertainty across seeds. The result of these comparisons is unknown. [Nature, Figs. 4–5 and Extended Data Fig. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/)

## When to reuse, adapt or replace the model

**A larger context.** Write $C$ and $Q$ for the context and query row counts, $S$ for the number of feature groups plus the target and $d$ for the hidden width. Ignoring projections, an uncached layer computes roughly $(C+Q)S^2d$ within-row attention work and $S(C+Q)Cd$ across rows. Projection and feed-forward work also scales with the number of tokens and layer width. Separate fits multiply along the ensemble axis. Storing all attention scores has quadratic terms. Streaming attention, chunking and checkpointing can reduce peak memory. The context cache stores about $2LCSd_h$ numbers per member for the sample-attention keys and values of one shared test head of width $d_h$ across $L$ layers. A query still scans its context and pays for feature interaction. Backpropagation needs activations or recomputation, gradient and optimizer storage, and validation runs. The paper's headline axis scaling suppresses these factors. Its 50-million-cell single-H100 capacity demonstration does not extend the accuracy benchmark to tables that size. For 10,000 context rows and ten features, Methods reports 0.2 s for a single downstream prediction on GPU versus 0.0002 s for default CatBoost. Model choice changes when the same table serves many single requests. [Nature, architecture and computational requirements](https://doi.org/10.1038/s41586-024-08328-6)

**Published additional uses.** A supervised embedding is the returned representation $U$ for the requested row. Comparing embeddings requires consistent context, checkpoint and preprocessing. For joint density or generation, predict each column conditional on preceding columns in a chosen order, treating the current column as the target. Use classifier mass or regression density in the column's original units. The first column needs an independent dummy feature. The paper used 24 permutations for density. The following procedure covers complete reference data with numerical targets or categorical targets within the supported class count. For a numerical conditional use the returned grid and masses: an interior bar has density $p_j/(u_{j+1}-u_j)$, and tail density is mass times the half-normal density given above in original units. For categorical sampling use its probability vector. Numerical sampling uses the conditional-bin sampler described above. Empty, constant or unsupported columns need an explicit special case.

**Definitions for joint use.** $D$ is a complete reference table. One fixed permutation defines one product of conditionals. A trailing supervised target, if present, always follows the predictor permutation. For each fitted order, draw one dummy reference column and one dummy query scalar independently from a standard normal distribution. Freeze both across candidate values, scoring rows and generations for that order. This portable choice defines one reproducible first-column law. Each conditional calls prepare, forward and classify/regress for its target. Reference columns with one distinct value are deterministic point masses under this demonstration. The helper below constructs and samples the actual conditional law. The scoring table must have finite numeric values and compatible column types. An unknown categorical value has zero mass. The list of orders must be nonempty, and each order must permute the same columns. Within an order and conditional, fit or initialize each member once and reuse its maps, permutations, position draws and parameters for all candidate query values. For a categorical conditional, index the returned probability pairs by original class name.

```text
conditional_law(Xc,yc,Xq,kind):
    if all yc equal: return point_mass(yc[0])
    prepared=[]; kind=classification if kind is categorical else regression
    for m in configured frozen members for kind:
        H,C,ids,state=prepare(Xc,yc,Xq,[0],schema_of_predictors,kind,m.pi,m.perm,
                              m.g,m.h,m.weights,m.fixed_position_draws)
        record={H:H, C:C, query_ids:ids, weights:m.weights, T:m.T}
        if kind==classification: add {original_labels:state.labels, pi:state.pi} to record
        else: add {mu:state.mu_y, sigma:state.sd_y, fitted_h:state.h, b:m.checkpoint_borders} to record
        append record to prepared
    if kind==classification: return classify(prepared,[0])[0].class_probabilities
    else: return regress(prepared,[0])[0].original_unit_distribution

use_law(law,mode,v):
    if law is point_mass(k):
        return k if mode==generate else (0 if v==k else -infinity)
    if law is categorical:
        return draw_from_categorical(law) if mode==generate else log(law.get(v,0))
    p,u=law.masses,law.original_borders
    left=(u[1]-u[0])/0.67448975; right=(u[M]-u[M-1])/0.67448975
    if mode==generate:
        j=draw_from_categorical(p)
        if j==0: return u[1]-abs(normal(0,left))
        if j==M-1: return u[M-1]+abs(normal(0,right))
        return uniform(u[j],u[j+1])
    j=clamp(lower_bound(u,v)-1,0,M-1)
    if j==0: return log(p[0])+log_halfnormal(u[1]-v,left)
    if j==M-1: return log(p[M-1])+log_halfnormal(v-u[M-1],right)
    return log(p[j])-log(u[j+1]-u[j])

one_order(D,order,mode,x,dummy_reference,dummy_query):
    log_joint=0; prefix=[]; draw={}                      # x is a complete scoring row, or empty
    for j in order:
        Xc=D[:,prefix] if prefix else dummy_reference[order]
        Xq=[values of draw on prefix] if prefix else [dummy_query[order]]
        law=conditional_law(Xc,D[:,j],Xq,type[j])
        v=x[j] if mode==score else use_law(law,generate,empty)
        draw[j]=v
        if mode==score: log_joint+=use_law(law,score,v)         # score mode returns log units; log(0)=-infinity
        append j to prefix
    return log_joint if mode==score else draw in original column order

joint(D,orders,mode,x,dummy_reference,dummy_query):
    if mode==generate: return one_order(D,uniform_choice(orders),generate,empty,dummy_reference,dummy_query)
    return logsumexp([one_order(D,o,score,x,dummy_reference,dummy_query) for o in orders])-log(len(orders))
```

For two binary columns, one order assigning mass 0.25 to A and 0.8 to observed B given A assigns joint mass 0.20. A reverse order giving joint mass 0.30 contributes to a two-order mixture of 0.25. Averaging the two log scores gives the geometric mean instead. At a distance of 50 half-normal scales the log density includes $-50^2/2=-1250$. Returning log density directly keeps this finite and avoids exponentiating a value that can round to zero. An order with $q$ nonconstant columns requires $q$ conditional fits, so density evaluation is much costlier than predicting one target. Sampling similar rows does not establish a privacy guarantee. [Nature, Methods, Eqs. 4–5](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/)

**Tuning an ensemble on validation data.** The published post hoc ensemble evaluates configurations sequentially on an initial holdout until time runs out. If the first sweep is complete and budget remains, it repeats the portfolio with fresh splits. Only configurations with actual validation predictions can enter selection. Its greedy selector starts with zero votes, repeatedly adds the candidate whose predictions would give the best validation score when averaged with those already selected, and allows repeated selections (25 rounds). Normalize counts, discard zero-weight candidates and refit selected configurations on the entire labelled context. At deployment combine their aligned class probabilities or numerical point predictions in original units with the vote weights. Reuse identical holdout rows for candidates being compared, keep test labels unavailable until final evaluation and record the splitting rule. This costs additional fits and can overfit noisy holdouts. The optional supervised tree grouping routes a query to its training leaf before local prediction; the paper considers minimum leaf sizes of 500–2,000 for this tuned path. [Nature, Methods, “Data grouping based on random forest” and “TabPFN (PHE)”](https://doi.org/10.1038/s41586-024-08328-6)

**Proposed structural change for recurring related regression tasks.** If labelled tasks from the intended population are available and the original bar distributions systematically miss shape or calibration, a small residual head can adapt output logits while retaining the pretrained table representation. Compare with a fitted scalar temperature first: it changes sharpness with one parameter but cannot correct the ranking of two bin scores. Prefer frozen prediction or validation-only calibration when related supervision is too sparse to validate an adaptation. Temporal/grouped tables require context and validation splits that match prediction-time availability. Future labels and related records across splits can invalidate the comparison. A target class missing from the context vocabulary has no native probability column: a class description or a separate trained open-set design would be extra information. [Nature, Fig. 6d and Extended Data Fig. 4 for the authors' separate full fine-tuning demonstration](https://doi.org/10.1038/s41586-024-08328-6)

**Definitions for the proposed residual.** The frozen host returns hidden target representation $U\in\mathbb R^{Q\times d}$ and logits in $\mathbb R^{Q\times M}$ before temperature or regridding. Give the adapter matrices $A\in\mathbb R^{d\times r}$ and $B\in\mathbb R^{r\times M}$. Initialize $A$ with independent Xavier draws and $B$ with zeros. Use GELU, no dropout, and no weight decay. Freeze the base. The same adapter is shared by the regression members of one checkpoint. For each training episode, draw one member uniformly from the intended ensemble. Use its feature order, fitted target transform, class-independent positions and bins for both the base and the adapter. Validate on separate tasks. Initialize both Adam moments to zero.

```text
adapted_logits(H,C,theta,A,B):
    U, base=forward(H,C,frozen theta)
    V=GELU(stop_gradient(U)*A)
    return stop_gradient(base)+V*B                     # ordinary matrix products

adapt_step(Xc,yc,Xq,ids,targets_by_id,m,A,B,moments):
    require unique ids of length len(Xq), all present in targets_by_id
    H,C,ids,state=prepare(Xc,yc,Xq,ids,m.schema,regression,none,m.perm,m.g,m.h,
                          m.weights,m.fixed_position_draws)
    z=[state.h((targets_by_id[id]-state.mu_y)/state.sd_y) for id in ids]
    pred=adapted_logits(H,C,m.weights,A,B)
    loss=mean_i -log_density(z[i],pred[i],b)
    dA,dB=backward(loss,[A,B])
    propose Adam update on A,B and moments; commit together only if all are finite
    return updated A,B,moments

adapted_predict(prepared_members,requested_ids,A,B):
    return regress(prepared_members,requested_ids,
                   predict_logits=(m -> adapted_logits(m.H,m.C,m.weights,A,B)))
```

For query IDs $(7,4)$ and a keyed target table $y_4=8$, $y_7=12$, the input order gives targets $(12,8)$. With $\mu=10$, $\sigma=2$, and $h(z)=z/2$, the loss reads $(0.5,-0.5)$ in that order. At conversion, $VB=0$ for all inputs, so probabilities, means and cached context states are preserved with identical settings. Let $E$ denote the gradient of the loss with respect to output logits. On the first successful update $B$ can change because $\nabla_B\mathcal L=V^\top E$. The gradient into $A$ is zero because it passes through $B=0$. Random, distinct columns of $A$ break symmetry for $B$. Initializing both matrices to zero would stall learning. Use the adaptation on members that share the same frozen checkpoint and output-bin definitions. The shared trunk and original head remain frozen. Removing the adapter restores the original predictor. The adapter adds $r(d+M)$ trainable parameters and order $Qr(d+M)$ multiply-add work per member. Reuse frozen representations only for identical episodes. A changed context or preprocessing requires recomputation.

Keep the first comparison at the same episode construction, holdout budget, member count and stopping rule. Calibrate the peak adapter learning rate by a short development sweep around the scale where the residual begins to move log likelihood without overwhelming the base logits. Use identical trial counts for temperature and residual alternatives, reserve entire tasks or future periods for selection and report final results on untouched tasks. Shorten the schedule if held-out log likelihood peaks early. When the first updates are unstable, reduce the peak or warm up until moment estimates settle; decay after validation gains level off and restore the selected saved state. Compare immediate equality, performance under the matched recipe, and separately budget-matched tuning. Reject the extra head if held-out density or subgroup coverage deteriorates, if a scalar temperature gives comparable gains, or if serving cost outweighs verified gains. This is a testable proposal. The paper did not run it.

**Alternatives under different costs.** Scaling context by subsampling can lose rare examples. Density or calibration tests should include rare classes and shifted values. TabICL instead builds distribution-aware column embeddings, compresses each row and applies dataset-wise attention to row representations; adopting that route changes the information path and requires its own trained weights. The later TabPFN-2.5 paper reports a separately developed generation with larger target tables (up to 50,000 rows and 2,000 features). Those results apply to its checkpoints, training and wrapper. A current package's default is insufficient to identify v2. [TabICL, §§3–5 and Appendix A](https://arxiv.org/html/2502.05564v2) · [TabPFN-2.5, §§3–4](https://arxiv.org/html/2511.08667v1)

## Evidence and review record

The author checked the supplied article, both publisher supplements, the authors' frozen Zenodo source and selected later primary sources. Reusable decisions include whether a held-out query can influence another, how a class or target leaves member-specific coordinates, and when a changed output head can reuse the checkpoint. The exact original generator, checkpoint training trajectory and deployment calibration remain unresolved. The numerical traces are analytical. No model was executed or fitted, and no comparison established a benefit from this authoring procedure. Source inspection and limits
