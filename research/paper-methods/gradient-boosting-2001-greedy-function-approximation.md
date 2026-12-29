# Gradient boosting from a loss function to a fitted tree

**Choose the quantity to predict before fitting the next tree.** A squared-error model estimates a conditional mean. Absolute error targets a median. A Huber loss limits how much a large error can pull the fit, which can also suppress a rare response that matters. For classification, fit scores, convert them to probabilities and make the decision with the costs of mistakes. Then select the number of rounds against the intended use. On the same binary problem in Table 1, the best deviance at full steps came at round 20 and the best error rate at round 436.

Jerome H. Friedman's [2001 article](https://doi.org/10.1214/aos/1013203451) makes this choice practical by separating two questions. Where should the next correction differ across observations? How large should each correction be under the actual loss? A least-squares tree can answer the first even when squared error would be a poor way to answer the second. This study reconstructs Algorithms 1–6 and the interpretation tools in §8.

## How the search changes

Suppose $F(x)$ is the current score. Equations 1–8 treat its value at each input as a quantity that can change. Where differentiation and expectation commute, the downhill direction at $x$ is the conditional mean of the negative loss derivative given $x$. On a finite training table we observe only one such value per row, the **pseudo-residual** $z_i=-\partial L(y_i,F_i)/\partial F_i$. The learner must turn these numbers into a function that applies to a new input. Repeated inputs can have different labels and derivatives. They still receive the same correction from that function.

The direct greedy search in Equation 9 jointly chooses a shape $h$ and coefficient under the original loss. Equations 11–12 instead fit $\beta h$ to $z$ by least squares, keep the shape, then search for $\rho$ minimizing $\sum_i L(y_i,F_i+\rho h(x_i))$. For a fixed nonzero vector $h$, $\beta=(z^\top h)/(h^\top h)$. This selects alignment up to sign in the uncentered sample geometry. The fit does not generally solve Equation 9. Only for the squared loss here does fitting the residual already give the desired line coefficient in general.

This is forward stagewise fitting. Earlier functions stay fixed. Squared-error residual fitting and additive expansions precede this paper. So do weighted classification and the best-first tree search. [Friedman, Hastie and Tibshirani](https://www.cise.ufl.edu/~arunava/Teaching/cap6617sp21/Readings/euclid.aos.1016218223.pdf), Algorithms 1 and 6 and §8, describe increasing the relative weight of errors in discrete adaptive boosting, fitting curvature-weighted working responses in LogitBoost, and splitting the most promising leaf first. Friedman's construction extends the choice of direction to losses without a classification margin. It combines this with per-leaf fitting, robust updates, incremental shrinkage and diagnostics for the fitted sum. It does not require differentiating a split threshold.

## Reconstruct a scalar step

Let $r_i=y_i-F_i$ for regression. The half-squared loss gives $z_i=r_i$. Absolute error gives $\operatorname{sign}(r_i)$ away from zero. I take zero at a tie, a valid subgradient choice. The prose on p. 1196 mentions only two signs, so an implementation choosing an endpoint at zero can split differently. The Huber loss uses $r_i^2/2$ up to $|r_i|=\delta$ and $\delta(|r_i|-\delta/2)$ beyond that point. Its negative derivative is the clipped residual. The cutoff is fixed **within** a round. Updating it between rounds changes the objective being approximated.

The first implementation illustrates Algorithm 1 with a finite dictionary, for example fixed indicator functions, and an exact least-squares search over the offered shapes. It uses Equation 14 for absolute loss and a one-dimensional solve for Huber and logistic loss. Smooth custom losses require a derivative and a compatible scalar optimizer. The article's generic minimization has no universal numerical solver. I show a bounded option so a perfectly separating direction cannot send a logistic coefficient to infinity. A bound that binds changes the result and must be reported. The tree implementation below uses different, local updates.

```text
# Common inputs: nonempty D and V contain disjoint training and selection rows.
# Within a table, i is a unique ordered key. Row i is (X[i,1..d], y[i]).
# A new table U needs only keys and the same ordered features. Preserve keys.
# Regressions have finite real labels. Binary uses (-1,+1) in that order.
# Multi uses an ordered list of K >= 2 distinct labels and one-hot Y[i,k].
# Require every class at scratch initialization. All tables share label semantics.
# model = (task, schema, class order if any, constant vector b, ordered stages).
# Width q=K for multi and 1 otherwise. A stage contains q terms, one per slot.
# For D, let n=size(D), X=D.X, y=D.y, and Y its indicator matrix for multi.
# Configuration c selects dictionary for square, absolute, huber, binary, custom,
# or trees for square, absolute, huber, binary, multi. Every route has an integer
# cap M>=0, 0<nu<=1 and 0<a<=1 (a used only for Huber). The task and class
# order are shared by all data and helpers in a single fit.
# Numeric arrays and fitted values must be finite. Apply checked arithmetic
# throughout. Invalid input, a failed requirement or nonfinite arithmetic raises
# Failure(reason,checkpoint). Checkpoint is empty until the first complete
# validation of a new candidate. In advance it is the most recent atomically saved
# state. Failed serving or export returns no partial predictions or conversion.
# Softmax subtracts the row maximum before exponentiating and normalizing.
# Every saved state is immutable, including history, feature and label maps,
# configuration, dictionary, permutation provider, objective and costs.
# A new scratch attempt resets the checkpoint. A later call can reuse
# any completed state without changing its model or history.
# Checkpoints belong to one fit attempt. A failed resume keeps its incoming
# state if it fails before the first new checkpoint, as does a failed block.
# median averages the two middle values for even n.
# nearestrank(a,A) = sorted(A)[ceil(a*size(A))], one-based, 0<a<=1.
# clip(t,c) = min(c,max(-c,t)). All reductions named mean use equal row weights.

sigmoid(t):                           # elementwise, evaluate only the chosen branch
    if t >= 0: return 1/(1+exp(-t))
    u = exp(t)
    return u/(1+u)

start(task,D):
    if task == square: b = [mean(D.y)]
    if task in {absolute,huber}: b = [median(D.y)]
    if task == binary:
        npos = count(D.y==+1)
        nneg = count(D.y==-1)
        b = [0.5*(log(npos)-log(nneg))]
    if task == multi: b = zeros(K)
    if task == custom: b = [global_minimizer_c(sum_i L(y[i],c))]
    return model(task,D.schema,D.class_order,b,[])

scalar(task,D,f,a):
    # f[i] is the scalar raw training score at the start of this round.
    delta = none
    if task in {square,absolute,huber}: r = D.y - f
    if task == square: z = r
    if task == absolute: z = sign(r)                 # sign(0)=0
    if task == huber:
        delta = nearestrank(a,abs(r))
        require delta > 0 or all r == 0
        z = clip(r,delta)
    if task == binary: z = 2*D.y*sigmoid(-2*D.y*f)   # elementwise
    if task == custom: z[i] = -dL_dscore(y[i],f[i]) for every i
    return z,delta

# c is a fixed configuration. For the dictionary route it specifies task,
# an ordered nonempty set H of fixed finite scalar functions, rate 0<nu<=1,
# Huber quantile 0<a<=1, finite bound B>0 and positive bisection count R.
# All counts are integers. M, extra and steps may be zero but never negative.
# For Huber and binary lines require B*2^(-R)<=tol for a declared absolute
# coefficient tolerance tol>0. Store the bound status on the basis term.
# Its one-based position in B.stages supplies the stage number after commit.
# Custom L, dL_dscore and global scalar minimization are supplied primitives
# with attained finite minima, choosing least absolute minimizer then smaller.
dictionary_stage(c,D,f):
    z,delta = scalar(c.task,D,f,c.a)
    boundary = none
    best = sum_i z[i]^2
    h = none
    for g in c.H:
        t[i] = g(X[i]) for every training key i
        if dot(t,t)==0: continue
        beta = dot(z,t)/dot(t,t)
        error = sum_i (z[i]-beta*t[i])^2
        if error < best: best,h,u,slope = error,g,copy(t),beta
    if h == none: return stop
    if c.task == square: rho = slope
    if c.task == absolute:
        pairs = sorted(((y[i]-f[i])/u[i],abs(u[i])) for i with u[i]!=0)
        rho = first ratio whose cumulative weight >= sum_of_weights(pairs)/2
    if c.task in {huber,binary}:
        # Negative derivative along the line is nonincreasing.
        S(t) = sum_i u[i]*clip(y[i]-f[i]-t*u[i],delta) if huber
        # Binary S only: guard underflow in a term with nonzero direction.
        if c.task == binary:
            S(t):
                terms = []
                for i with u[i]!=0:
                    p = sigmoid(-2*y[i]*(f[i]+t*u[i]))
                    require p>0 and abs(2*u[i]*y[i]*p)>0
                    append 2*u[i]*y[i]*p to terms
                return sum(terms)
        l,r = -c.B,c.B
        if S(l)<=0: rho,boundary = l,lower
        else if S(r)>=0: rho,boundary = r,upper
        else:
            repeat c.R times:
                t = (l+r)/2
                if S(t)==0:
                    l,r=t,t
                    break
                if S(t)>0: l=t
                else: r=t
            rho=(l+r)/2
    if c.task == custom:
        rho = global_minimizer_t(sum_i L(y[i],f[i]+t*u[i]))
    if rho==0: return stop
    return [basis(h,c.nu*rho,boundary)]      # one slot, coefficient already shrunk
```

For labels $(-1,0,5)$ and the only offered direction $(0,1,2)$, absolute loss starts at zero. The projection coefficient is $2/5$. The ratios are $0$ and $5/2$ with weights 1 and 2. The first row contributes a constant to the line loss. A full step gives predictions $(0,2.5,5)$, not a second multiplication by $2/5$. For squared loss the same labels start at $4/3$ and the line coefficient is $6/5$. The third prediction is $4/3+12/5$.

For Huber with $a=2/3$, the median start gives $\delta=1$. Along this direction $S(2)=1$ and $S(2.5)=-1$. The root is $2.25$, so the third score tends to $4.5$ when the bracket contains that root and the search is sufficiently precise. In exact arithmetic the midpoint is within $B/2^R$ of a bracketed root after $R$ halvings. Choose the tolerance so that multiplying it by the largest absolute direction value still gives an acceptable score error. Recheck the line loss against the zero step when rounding or a coarse solve matters. A separating logistic line with $y=u=(-1,1)$ and zero start has positive $S$ everywhere finite. The bracket returns its upper endpoint in exact arithmetic. Read `bound_hits(B)` on the chosen prefix for reported warnings, or on the saved full model to include later validated stages. A discarded stage leaves no bound record. Restoring an earlier checkpoint restores its records. The binary line search rejects a term rounded to zero by underflow. Reduce the bracket to a useful score range or use higher precision and report whether the bound binds.

## Grow a partition and replace the leaf means

For a tree, a single line search would multiply each leaf's mean pseudo-residual by the same number. Equations 15–18 allow different coefficients. Once the tree has partitioned the rows, each row belongs to exactly one leaf of that tree. Minimizing the scalar loss over all leaf values therefore reduces to one problem per leaf. A new tree only needs to preserve the partition and the resulting values for prediction. Keep the original split gains and row counts as well if interpretation matters.

At a split, let $n_L,n_R$ count the retained rows and $\bar z_L,\bar z_R$ be their means. Subtracting the two child sums of squared deviations from the parent's gives Equation 35 with unit weights,

$$
D(L,R)=\frac{n_L n_R}{n_L+n_R}(\bar z_L-\bar z_R)^2 .
$$

Use this total decrease to compare leaves of different sizes. Do not divide each leaf's gain by its own count. A leaf with 100 rows split evenly and a mean gap of 1 saves 25 units. A two-row leaf with gap 4 saves 8. Local average gains would reverse their order.

The following portable rules fill gaps in the article. A fitted threshold is the greatest value on its left. For small categorical domains this search tries all nonredundant bipartitions. Missing entries follow a stored direction. These choices provide a complete path for mixed data without claiming to recover the survey implementation. A training sample with missing values in a column can also split on missingness alone. Hold feature types, units and the valid category codes fixed for prediction.

```text
# All tree inputs have d>=1 columns. Each entry is either missing, a finite
# numeric value, or a declared category in the column's fixed order.
# Treat codes outside the declared domain as missing. Tests for a present
# category unseen at this node use set membership (outside the set goes right).
# For category subsets, W follows declared order restricted to levels observed
# at this node. Its level at one-based index r occupies bit of value 2^(r-1).
# J>=1 is a leaf budget. m>=1 is the minimum number of retained rows per child.
# A node stores its count and creation number. Internal nodes also store a test,
# a gain and two children. A leaf's step is filled after structure selection.

left(test,x):
    j = test.column
    if x[j] is missing: return test.missing_left
    if test.kind == present: return true
    if test.kind == numeric: return x[j] <= test.cut
    return x[j] in test.subset

best_split(A,X,z,m):
    win = none
    gain = 0
    for j in 1..d:
        W = ordered distinct nonmissing entries X[A,j]
        if W empty: continue
        if numeric column j:
            tests = [numeric(j,v) for v in W except the largest, ascending]
        else:
            tests = [category(j,S) for proper subsets S of W containing
                     its first level, in increasing bit-mask order]
        miss = any X[A,j] missing
        if miss: append present(j) to tests
        for rule in tests:
            directions = [false,true] if miss and rule.kind!=present else [false]
            for rule.missing_left in directions:
                L = keys i in A where left(rule,X[i])
                R = A minus L
                if min(size(L),size(R)) < m: continue
                g = size(L)*size(R)/size(A)*(mean(z[L])-mean(z[R]))^2
                if g>gain: gain,win = g,copy(rule)
    return gain,win

grow(A,X,z,c):
    require A nonempty
    T = tree with root leaf 1 containing keys A
    cache[root] = best_split(A,X,z,c.m)
    while number of leaves < c.J:
        v = leaf of highest cached gain, earliest creation on ties
        gain,test = cache[v]
        if test == none: break
        L = keys i in v where left(test,X[i])
        R = remaining keys in v
        store test,gain at v, remove its cache entry and release its key list
        create children from L then R with successive creation numbers
        for child w just created: cache[w] = best_split(w.keys,X,z,c.m)
    return T

locate(T,x):
    v = T.root
    while v is internal: v = v.left if left(v.test,x) else v.right
    return v
```

For inputs $(1,1,2,3)$ and responses $(0,0,2,2)$, the cut after the two ones gains 4. The cut after 2 gains $4/3$. Splitting identical ones by row position would make prediction impossible. An unseen value 1.2 goes right here. Midpoint interpolation would send it left. Strictly increasing transformations preserve these ordered partitions in exact arithmetic. General claims of invariance in §10 need care with ties, order reversal, thresholds for unseen values and finite precision. With a strict positive-gain rule, balanced exclusive-or data have no first split even when the leaf budget could express the answer. This is a limitation of greedy search.

## Compute each leaf's correction

The three regression paths share the same structure search. Under squared error the new value is the mean residual. Under absolute error it is the median residual even though the split criterion used signs. Algorithm 4 for Huber takes one step from the **leaf** residual median, adding the mean of the deviations from that median clipped at the **round** cutoff. With leaf residuals $(0,1,10)$ and global cutoff 2, these three corrections are $11/3$, $1$ and $1+(-1+0+2)/3=4/3$. Huber's exact local root is $1.5$. Reusing the mean of the pseudo-residuals would give only $1$. A zero Huber quantile with nonzero errors makes the loss flat. The reconstruction stops with a diagnostic in that case. Revising the quantile requires a new fit.

### Two score conventions

In Algorithm 5, $y_i$ is signed and $F$ is half the log odds. Let $p_i=\sigma(2F_i)$, where $\sigma$ is the logistic sigmoid. For $\log(1+\exp(-2y_i F_i))$, the negative gradient is $z_i=2(\mathbf1[y_i=1]-p_i)$ and curvature is $w_i=4p_i(1-p_i)=|z_i|(2-|z_i|)$. A Newton step minimizes the loss's local quadratic, giving $\sum z_i/\sum w_i$ over the leaf. This is a ratio of sums. On a pure leaf, the exact logistic optimum can be infinite even when this first step is finite.

Algorithm 6 uses $K$ scores and normalizes their exponentials across classes. For a one-hot row $Y_i$, the negative gradient in class $k$ is $Y_{ik}-p_{ik}$. The curvature matrix is $\operatorname{diag}(p_i)-p_ip_i^\top$. A row can belong to leaves of several different class trees. The joint optimum therefore does not separate. Equation 32 keeps diagonal terms $p_{ik}(1-p_{ik})$ and scales each ratio by $(K-1)/K$. Retain the factor to reproduce the specified step. With fixed $K$ it can be absorbed into the rate for an otherwise identical unguarded update. The diagonal alone does not force it. Algorithm 6 can leave a common offset across scores. Subtract the row mean to obtain Equation 29's centered representation for display. Softmax ignores that offset.

The equivalence claimed on p. 1202 needs **matching initial probabilities**. For two classes at the same probability, the positive-class residual of Algorithm 6 is half the signed gradient value of Algorithm 5, and its curvature is one quarter. After the factor $1/2$, the positive correction equals the scalar correction, with the opposite correction for the negative class. With identical partitions, matching ties, zero damping, no trimming or active numerical guards, and the same rate, the score difference remains twice the scalar score. For three positive labels and one negative, Algorithm 5 starts at $p_+=0.75$, while Algorithm 6 starts at $0.5$. Even after one full root-only round, the former stays at $0.75$ and the latter gives $\sigma(1)$. Damping also changes the comparison. At a balanced start a single positive row in a leaf gives an unshrunk correction of 1 on either path. Adding 1 to both denominators gives $1/2$ on the scalar path and $1/5$ on the positive-class path. To preserve equivalence, use four times the class-specific damping in the scalar denominator.

### Where LogitBoost differs

Equation 35 and the discussion on pp. 1202–1203 need a distinction. Write $z=Y_k-p_k$, $w=p_k(1-p_k)$ and $s=(K-1)/K$. The unit-weight split response has child mean $\sum z/n$. The weighted mean of Equation 33's response $s z/w$ is $s\sum z/\sum w$. These generally differ despite the text below Equation 35. It is the **final leaf correction** for a fixed partition that agrees before any cross-class centering or stabilization. In the earlier [LogitBoost Algorithm 6](https://www.cise.ufl.edu/~arunava/Teaching/cap6617sp21/Readings/euclid.aos.1016218223.pdf), the scale is applied after fitting, along with subtraction of the across-class mean. That centering preserves probabilities.

For three ordered rows with $Y_k=(1,1,0)$ and $p_k=(0.01,0.20,0.60)$, the unit-weight gains are about $0.53$ and $1.49$ for cuts after rows one and two. The unbounded weighted calculation using $z/w$ gives about $96$ and $17$ respectively. Multiplying both gains by $s^2$ leaves the weighted ranking intact. A fixed-partition comparison cannot reveal this reversal. Tiny per-row curvatures make the unbounded weighted response dangerous. TreeBoost divides only after aggregation, though an entire leaf can still have tiny curvature. [XGBoost, §2](https://arxiv.org/pdf/1603.02754v3) instead uses aggregate curvature in both the split score and the penalized update.

### Which rows participate

Section 4.5.1 orders rows by influence and drops a low **mass** of them for this round. The exponential alternative downweights confidently correct binary examples. Curvature becomes small for confidently wrong examples too. In multiclass fitting the retained set may differ by class. Neither weight multiplies the retained rows' squared split error. With weights $(1,2,2,15)$ and target fraction $0.2$, the cumulative sum first reaches 4 at the second 2, so the strict rule drops only the 1. Ties stay together. This resolves Equation 27 when the equality has no exact solution.

The code uses all rows by default. The optional random subset follows the separate [stochastic TreeBoost construction](https://www.ressources-actuarielles.net/EXT/ISFA/1226.nsf/0/3b062988faa5aeb0c12584bf004d9b76/%24FILE/friedman_1999.pdf), Algorithm 2, for squared regression. It provides a control when the goal is faster fitting. A final option tests damping of unstable classification leaves. These are separate switches. No author result here measures the damped variant.

```text
# Tree configuration c also specifies the following controls.
# rows=all, exp_trim (binary), curvature_trim (binary or multi), or sample
# (square only). Trimming mass 0<t<1. For sample choose 1<=bsize<=size(D)
# and a seed. c includes a versioned uniform permutation primitive mapping
# (ordered keys,seed,block key,round) to a reproducible order. Use that exact
# provider on resume, or replay recorded permutations with those same keys.
# lambda>=0 is optional damping in SUM curvature units (zero reproduces paper).
# eps>=0 is an absolute threshold in those units. Use zero for exact arithmetic.
# Every nonpositive or nonfinite required denominator aborts before division.

candidate_rows(c,D,f,w,block,round):
    I = D.keys
    if c.rows == all: return I
    if c.rows == sample:
        return first c.bsize keys in c.permutation(I,c.seed,block,round)
    if c.rows == exp_trim:
        a = -2*D.y*f
        v = exp(a-max(a))                         # common scale cancels
    else: v = w
    require all v>=0 and sum(v)>0
    B = sort(I by v increasing, then key)
    l = first prefix length with sum(v[B[1..l]]) >= c.t*sum(v)
    return all i in I with v[i]>=v[B[l]]

tree_stage(c,D,F,block,round):
    # F is a frozen n by q raw score table keyed by training row and slot.
    if c.task == multi:
        P = row_softmax(F)
        Z = Y-P
        W = P*(1-P)                               # elementwise
        scale = (K-1)/K
    else:
        f = F[:,1]
        Z[:,1],delta = scalar(c.task,D,f,c.a)
        if c.task == binary:
            W[:,1] = 4*sigmoid(2*f)*sigmoid(-2*f)
            scale = 1
        else:
            W[:,1] = ones(n)
            r = D.y-f
    stage = []
    for k in 1..q:
        A = candidate_rows(c,D,F[:,k],W[:,k],block,round)
        T = grow(A,D.X,Z[:,k],c)
        for each leaf v in T:
            I = v.keys
            if c.task == square: g = mean(r[I])
            if c.task == absolute: g = median(r[I])
            if c.task == huber:
                h = median(r[I])
                g = h+mean(clip(r[I]-h,delta))
            if c.task in {binary,multi}:
                den = sum(W[I,k])+c.lambda
                require den > c.eps
                g = scale*sum(Z[I,k])/den
            v.step = c.nu*g
            release v.keys
        append T to stage
    return stage                                  # commit all slots together
```

For three equally likely classes and a leaf with a single class-one row, $z_1=2/3$ and $w_1=2/9$. The update before shrinkage is 2. If the other class trees also isolate that row, both give $-1$. At rate $0.1$ the score vector becomes $(0.2,-0.1,-0.1)$, so $p_1=e^{0.3}/(e^{0.3}+2)$. Updating probabilities inside the class loop would change the other two trees. A zero or tiny denominator warrants checking the affected rows and score scale before using a correction. A small positive denominator can still produce a harmful finite step.

## Fit, select and predict

The learning rate $\nu$ belongs inside the round (Equation 36). Suppose a stump can fit $(-2,2)$ exactly from a zero mean. At $\nu=1/2$, two rounds give $(-1,1)$ then $(-1.5,1.5)$. A full step reaches $(-2,2)$ and the next correction is zero. Shrinking that finished fit halfway toward zero as in Equation 38 gives $(-1,1)$. It cannot undo the change to the next gradient.

Here is a controller for either route. Use a predeclared metric on a separate selection table and preserve a final untouched sample for assessing the choice. Return the best prefix as well as a continuation state. The latter can be larger. Each newly fitted term already includes its learning rate. There is no momentum, learning-rate warmup or joint refit of earlier trees.

```text
# Scalar names inside formulas refer to the current table's row i.
# C[action label,true label] is finite and nonnegative with zero diagonal.
# label_at(j) and index_of(y) are inverse maps using the stored class order.
# Scores in multi and probability vectors use slots 1..K (K=2 for binary
# probabilities). A binary model stores one score. Regression ignores C.
# Use unit off-diagonals for ordinary error. Enumerate actions in class order.
# Validation metric is fixed across configurations: regression absolute or square,
# classification log loss, error, or realized cost. Custom here predicts a real
# scalar and must be comparable under the selected regression metric.
# For compactness scores are vectors even for one slot.

increment(stage,x):
    for k in 1..length(stage):
        t = stage[k]
        if t is basis: u[k] = t.coefficient*t.h(x)
        else: u[k] = locate(t,x).step
    return u

raw(B,x):
    f = copy(B.b)
    for stage in B.stages in order: f = f+increment(stage,x)
    return f

decode(task,f,C):
    if task not in {binary,multi}: return (value=f[1])
    L = [-f[1],f[1]] if binary else f
    p = softmax(L)
    cost[j] = sum_k C[label_at(j),label_at(k)]*p[k] for j in 1..length(p)
    j = first minimizing slot
    return (probabilities=p indexed by class, action=label_at(j))

predict(B,U,C):
    return {i:decode(B.task,raw(B,U.X[i]),C) for i in U.keys}

risk(task,G,V,C,metric):
    for i in V.keys:
        f = G[i,:]
        y = V.y[i]
        out = decode(task,f,C)
        if metric == absolute: loss[i] = abs(y-out.value)
        if metric == square: loss[i] = (y-out.value)^2
        if metric == log:
            L = [-f[1],f[1]] if binary else f
            s = L-max(L)
            loss[i] = log(sum_k exp(s[k]))-s[index_of(y)]
        if metric == error: loss[i] = indicator(out.action != y)
        if metric == cost: loss[i] = C[out.action,y]
    return mean(loss)

advance(B,c,D,V,C,metric,block,steps,history):
    # B is an immutable prefix, with matching schema and score coordinates.
    # history stores (length,risk) for this selection run, initially empty.
    F[i,:] = raw(B,D.X[i]) for i in D.keys
    G[i,:] = raw(B,V.X[i]) for i in V.keys
    if history empty:
        history = [(length(B.stages),risk(B.task,G,V,C,metric))]
    state = (B,history,c,block,D.identity,V.identity,C,metric)
    save state as checkpoint
    repeat steps times:
        r = length(B.stages)+1
        if c.route == dictionary: stage = dictionary_stage(c,D,F[:,1])
        else: stage = tree_stage(c,D,F,block,r)
        if stage == stop: break
        H[i,:] = F[i,:]+increment(stage,D.X[i]) for every training key i
        Q[i,:] = G[i,:]+increment(stage,V.X[i]) for every selection key i
        e = risk(B.task,Q,V,C,metric)
        require all new parameters, counts, gains, H,Q and e are valid
        atomically:
            B,F,G = B.with_appended(stage),H,Q
            history = history followed by (r,e)        # new immutable sequence
            state = (B,history,c,block,D.identity,V.identity,C,metric)
            save state as checkpoint
    rbest,ebest = first history pair minimizing risk
    best = B.with_first(rbest)                      # keeps intercept and schema
    return best,ebest,state

bound_hits(B):
    return [(r,term.boundary) for r in 1..length(B.stages)
            for term in B.stages[r] if term is basis and term.boundary!=none]

select(configs,D,V,C,metric,U):
    # Nonempty ordered candidates, same prediction problem. M is each cap.
    results,failures = [],[]
    for c in configs:
        checkpoint = empty
        try:
            B = start(c.task,D)
            best,e,state = advance(B,c,D,V,C,metric,1,c.M,[])
            append (e,best,state) to results
        on Failure(reason,checkpoint):
            append (c,reason,checkpoint) to failures  # diagnostic only
    if results empty: return none,no_predictions,[],failures,[]
    e,B,state = first entry minimizing e
    return B,predict(B,U,C),results,failures,bound_hits(B)

resume(state,D,V,extra,U):
    checkpoint = state                              # propagate failure to caller
    unpack state as B,history,c,block,idD,idV,C,metric
    require D.identity==idD and V.identity==idV    # includes values, order and keys
    win,e,next = advance(B,c,D,V,C,metric,block,extra,history)
    return win,predict(win,U,C),next,bound_hits(win)

extend(B,c,ordered_blocks,V,C,metric,U):
    # Transfer within one tree task, or recycle blocks. Same units, schema,
    # class order, raw score convention and task. Each block is (key,D,steps).
    # Supply distinct block keys across the run, including calls that revisit
    # a table. Reserve 1 for select. Caller retains these keys and the schedule.
    # Validation rows are disjoint from all past and current fitting blocks.
    for block,D,steps in ordered_blocks:
        checkpoint = incoming B                     # propagate failure to caller
        B,e,state = advance(B,c,D,V,C,metric,block,steps,[])
    return B,predict(B,U,C)
```

For a balanced binary fit, a pure positive leaf with two rows has gradient sum 2 and curvature sum 2 at zero. A half step gives $F=0.5$, so $p_+=\sigma(1)\approx0.731$. With false-positive cost 4 and false-negative cost 1, predicting positive costs about 1.076 in expectation. The negative action costs about 0.731 and wins. Equal costs choose positive. A tie goes to negative. For plain misclassification selection use unit off-diagonals if the action should maximize probability.

Suppose a held-out row has target 1.2 and the model's successive predictions are 0, 1 and 1.5. Absolute validation losses are 1.2, 0.2 and 0.3. Prediction uses the first tree. Resumption with unchanged data and rate starts at the second tree and retains the earlier minimum. In contrast, a new block can start from the selected first tree. If its responses are all 2 on that branch, a squared-error root correction at rate $1/2$ takes 1 to 1.5. On the same selection row the new stage is discarded. This is one way to implement the continuation in §10 while allowing zero extra stages. Repeated selection on one table can overfit it. Evaluate the retained sequence separately.

Compute log loss in shifted coordinates throughout. With two equal logits of $10^{16}$, adding $\log 2$ to the maximum and then subtracting that maximum can return zero in double precision. Subtracting the maximum first returns $\log 2$.

Commit a complete round or none. In particular, a class-two failure must not leave a class-one tree in the model. Discard all proposed stages and scratch scores from that failed round. A failed candidate's checkpoint is for diagnosis only in this comparison. If all candidates fail, return the failures and no winner. With a failed extension or resumption, propagate the failure with its checkpoint. Older snapshots remain usable even if a later resume succeeded.

Reload the last recorded prefix, recompute scores and check them before resuming. Keep the permutation rule and block identity for sampled runs. A changed rate, loss, data transform or class definition breaks exact continuation. Restart to compare fixed recipes. For a compatible new block, the old score function is preserved until the first new correction. Its trees remain frozen, no new normalization state appears, and only the new leaf values and splits can change. Fitting on successive blocks is order-dependent and need not match a combined refit.

## Interpret the fitted sum

### Which inputs changed the splits?

The derivative measure in Equation 43 is unsuitable for piecewise constants. Equations 44–49 instead credit the splitting variable with the decrease in squared pseudo-residual error, measured before replacing the leaf predictions. This is distinct from deleting rows by influence. Average gains over **all** rounds for one score and take the square root. Average these roots across classes before scaling the leading feature to 100.

```text
# B is a tree-only model with q score slots. Zero stages or no gains return zeros.
importance(B):
    A = zeros(d,q)
    for stage in B.stages:
        for k in 1..q:
            for v in internal nodes of stage[k]:
                A[v.test.column,k] += v.gain
    I = sqrt(A/max(1,length(B.stages)))
    overall[j] = mean_k I[j,k] for each feature j
    relative = 100*overall/max(overall) if max(overall)>0 else zeros(d)
    return I,overall,relative
```

For one slot with two rounds giving gains 8 on feature one and 2 on feature two respectively, the roots are 2 and 1, giving $(100,50)$. Average those roots with another slot's $(0,1)$ and both features reach 100. A duplicate feature can get zero if its twin always wins ties. Trimming and sample size can change the scale of gains. The scores describe the fitted searches and need not rank causal effects or even the cost of removing a feature. Table 2's exact rankings in ten linear simulations with equal input variances give limited reassurance. With common variance $c$, Equation 43 gives $|a_j|\sqrt c$ for a linear slope $a_j$. The common factor drops out of the relative ranking.

### What does the model predict as an input changes?

Equations 50–53 fix a grid value $u$ for coordinates $S$ and average fitted responses over background rows $i$ with their joint complement $x_{i,-S}$ intact. Equation 56 instead uses the distribution of the complement **conditional on** $S=u$. These answer different questions. An input absent from every split can still be associated with the output in that conditional view. A marginal plot can also pair features never observed together. Select the scale first. Averaging class probabilities requires transforming each row before averaging.

```text
# A is a nonempty background table of features, grid contains complete assignments
# to S. replace(x,S,u) copies x and writes just S. Mean of vectors is componentwise.
# "score" displays centered multiclass scores, half log odds for binary,
# and the unmodified fitted scalar for regression. "prob" requires a classifier.
display(task,f,scale):
    if scale == prob: return softmax([-f[1],f[1]] if binary else f)
    if task == multi: return f-mean(f)
    return f

direct(B,A,S,grid,scale):
    for u in grid:
        for i in A.keys:
            x = replace(A.X[i],S,u)
            slice[i,u] = display(B.task,raw(B,x),scale)
        curve[u] = mean_i slice[i,u]
    return curve,slice

visit(v,S,u):
    if v is a leaf: return v.step
    if v.test.column in S:
        child = v.left if left(v.test,u) else v.right
        return visit(child,S,u)
    return sum(w.count/v.count*visit(w,S,u) for w in [v.left,v.right])

traverse(B,S,grid):
    # Tree only. Uses local fitted counts. Returns score scale only.
    for u in grid:
        f = copy(B.b)
        for stage in B.stages:
            for k in 1..q: f[k] += visit(stage[k].root,S,u)
        approx[u] = display(B.task,f,score)
    return approx

explain(B,A,S,grid,k):
    # Tree-only model. k indexes a displayed score. Use the Moore-Penrose
    # pseudoinverse, Pearson correlation and a column of ones. Keep an empty
    # feature group as one empty assignment. Evaluate both at observed assignments
    # for the optional additivity diagnostic, keeping duplicate row frequencies.
    per_slot,overall,relative = importance(B)
    U = grid union distinct A.X[:,S] assignments
    D,lines = direct(B,A,S,U,score)
    R = traverse(B,S,U)
    Q = columns outside S
    E,_ = direct(B,A,Q,distinct A.X[:,Q] assignments,score)
    for i in A.keys:
        a[i] = D[A.X[i,S]][k]
        b[i] = E[A.X[i,Q]][k]
        yhat[i] = display(B.task,raw(B,A.X[i]),score)[k]
    correlations = []
    for Z in [[ones,a,b],[ones,a*b]]:             # columns, product rowwise
        fit = Z @ pseudoinverse(Z) @ yhat
        append correlation(yhat,fit) if neither is constant else undefined to correlations
    centered[u] = D[u][k]-mean(a) for u in grid
    return per_slot,overall,relative,D,centered,lines,R,correlations
```

A root test on the plotted variable sends four rows to one branch. Inside that branch a background variable takes a high value for three of four rows. Its high leaf contributes 4 and its low leaf 0. Across all eight training rows the high value occurs four times. Fixing the plotted value to enter this branch gives $3$ by local traversal and $2$ by direct averaging. With intercept 1 and a second tree contributing 2 everywhere, these become 6 and 5. When the local branch fractions equal the fractions among background rows surviving just the earlier complement tests, the two methods agree on the raw sum. With all four rows in this branch split evenly instead, both give 5 if the overall fraction remains half.

The text on p. 1221 says to average tree results. For stored additive increments, summing them and including the constant preserves the scale of Equation 53. Dividing by the tree count would change that scale. Even perfect score agreement does not commute with a nonlinear link. Binary half scores 0 and 1 average to 0.5. The mean of the probabilities is about 0.690, while transforming the mean gives about 0.731. Also, a larger centered class score need not increase its probability if a competing score rises more.

Use the returned slices to examine what the mean conceals. If $F(x)=x_1x_2$ and the background has equally many $x_2=1$ and $-1$, the mean is zero even though every slice varies. The product diagnostic can be undefined too. Large sample correlations only describe reconstruction on those rows. For unsupported combinations, inspect joint frequencies and suppress or flag implausible comparisons. [Apley and Zhu](https://arxiv.org/pdf/1612.08468v2), pp. 2–3, offer a different target based on accumulating local differences. A marginal profile alone does not identify the effect of an intervention.

## What the experiments change

**Choose the stopping metric first.** Figure 1 uses 11-leaf trees on one generated ten-variable target, 5,000 fitting rows and 10,000 independent rows for the curves. Regression adds normal noise at a two-to-one signal ratio measured by absolute deviations. Classification thresholds the noiseless target at its median. Table 1 gives squared-loss fitting a relative absolute approximation error of 0.48 at 15 full steps and 0.32 at 146 steps of 0.125. The latter error also occurs at 326 steps of 0.06. Some deviance minima hit the 1,000-round boundary. The error curve is flat late in training. Changing the magnitude of a margin changes log loss even if its sign holds. This explains why selecting a hard label and selecting a probability can favor different prefixes. The figure does not isolate a general cause of shrinkage's benefit.

**Compare losses under the tails that matter.** Sections 6.1–6.2 use 100 targets built from 20 smooth, randomly oriented terms on subsets of ten standard normal coordinates. The generator favors low-order interactions. There are 5,000 fitting rows, 2,500 for choosing the prefix and 5,000 fresh noise-free rows for Equation 37. It divides mean absolute discrepancy from the true function by that of its constant median. Figure 2 compares 11-leaf trees at rate 0.1 with Huber quantile 0.9. Under normal noise squared loss wins 73 targets. Under slash noise Huber wins 68 and absolute loss 32. The mean excess over the best on each target for Huber was 0.9% and 1.0% respectively. These are relative differences, not percentage points of error. The lower right panel uses a log scale.

There is a replication problem with Equation 41. Under independent standard normal $U$ and uniform $V$ on $(0,1)$, $E|U/V|=E|U|\int_0^1 dv/v=\infty$. No positive population scale gives the stated finite mean absolute slash error. A finite sample calibration or truncation would need to be declared. Also the random subset size in §6.1 can exceed ten and Equation 40 uses the matrix directly in a quadratic form despite calling it a covariance. These gaps limit reproduction of the simulations. They do not affect the training formulas. Figure 3 compares with multivariate adaptive regression splines selected on the same held-out set. The distributions of absolute errors have similar centers, but the splines fare worse by root mean squared error. Their basis, fitting and selection all differ. The contrast cannot identify continuity alone as the cause.

**Match shrinkage before crediting the split rule.** The five-class study uses target quintiles, 11 leaves and the same row counts for training, selection and evaluation. In Figure 4 the mean relative excess error of TreeBoost over each trial's winner is 0.6%, against 3.5% for LogitBoost and 15% for the adaptive boosting comparator. Figure 5 adds 0.1 shrinkage to both competitors. In the same order the excesses become 2.3%, 0.5% and 3.9%. The reference minimum changes too. The text names AdaBoost.MH while the Figure 5 caption names Real AdaBoost. Treat the third comparison as unresolved at the variant level. Section 6.4 reports a further TreeBoost run at 0.05 matching LogitBoost. Stabilization of working responses, shrinkage and iteration budgets can all matter. To test the mechanism, first hold the initial scores, cuts, rows, leaf updates and rates fixed and change only split scoring. Inspect the first different split. Then compare separately tuned paths with equal search time and an untouched evaluation sample.

**Set capacity by the type of interaction.** A path in a $J$-leaf binary tree tests at most $J-1$ distinct inputs. Each leaf indicator is a product of those tests. Their sum, even across trees, has interaction order at most $\min(J-1,d)$ on the raw scale. A nonlinear probability transform need not preserve that bound. Figure 6 reports mean excess errors of 23.2%, 16.4%, 2.4%, 2.2% and 3.7% for 2, 3, 6, 11 and 21 leaves in squared regression. Stumps still win eight targets. Larger trees can also spend more cuts on one feature. A gain from six leaves alone cannot prove an interaction. Compare against a longer stump sequence at a similar total number of splits. Figures 7–9 show stepped single-variable profiles and pair surfaces for one target, with no test of recovering its complete structure.

**Read the real-data tables as selection evidence.** Section 9 uses two thirds for fitting and the rest to choose rounds at rate 0.1. Equation 58 scores observed labels relative to a constant median, unlike Equation 37. One cannot generally subtract the same absolute noise term to recover error on the latent function. For symmetric noise taking values $-1$ and 1, prediction offsets 0 and 1 both have mean absolute observed error 1 but different latent errors.

- For 13,317 garnets, the target is titanium dioxide concentration. Table 3 gives Huber 0.57 with two leaves and 0.43 with six. The six-leaf squared fit gives 0.48. Figures 10–11 motivate inspecting gallium and zirconium jointly. Their fitted response changes more sharply when the other concentration is high.
- For 9,409 questionnaires, Tables 4–5 use 13 inputs to predict coded income. Squared-loss error moves from 0.60 with two leaves to 0.59 with six. Figures 12–13 show centered main effects from the stump fit, including a peak at age code 5. They describe this model on these observations. A held-out third used to choose model size cannot also provide a clean final estimate of the selected procedure.

## What a software substitution changes

Friedman's [13 May 2002 tutorial](https://jerryfriedman.su.domains/r-mart/tutorial/tutorial.pdf) documents multiple additive regression trees (MART) in R. Sections 2–5 describe a missing-value flag, an internal one-fifth holdout, 200 default iterations, continuation through `moremart` and class probabilities in the order returned by `classlabels`. Saving matters because the next run can replace the working model. This documents interface behavior. The source of the executable behind the 2001 experiments remains unverified.

In [scikit-learn 1.7.2](https://github.com/scikit-learn/scikit-learn/blob/25dee604bae18205b01548348388baf7a1cdfe0e/sklearn/ensemble/_gb.py), the classic gradient boosting constructors default to 100 stages, depth 3, no leaf-count cap, rate 0.1 and full rows. A depth cap cannot stand in for a chosen leaf count. The following differences matter even at equal rates.

- `_init_state` uses prior class probabilities by default, unlike Algorithm 6's zeros. `_fit_stage` computes the negative gradients before the class loop. `_update_terminal_regions` uses **full** binary log odds for the default log loss. To carry a half-log-odds model to a scorer expecting a full logit, double its intercept and every stored contribution with routing fixed. Then $\sigma(2F)$ is preserved. For example $F=0.5$ maps to logit 1. Doubling the learning rate alone misses the intercept and changes later updates. The library keeps the multiclass scale factor and uses a small-denominator rule on an average in `_safe_divide`.
- The default Huber initializer in `_init_state` predicts the training median. The [Huber leaf fit](https://github.com/scikit-learn/scikit-learn/blob/25dee604bae18205b01548348388baf7a1cdfe0e/sklearn/_loss/loss.py#L697-L713) uses the leaf residual median plus a clipped average in `_update_terminal_regions`. Handling of weights and quantile ties can differ. `feature_importances_` normalizes impurity contributions to sum to one when their total is positive. It omits the paper's square-root and maximum scaling. An ensemble of root-only trees returns zeros. A tree with splits can still have zero total decrease. For balanced exclusive-or responses and a depth-one limit, both possible splits give equal child means. The library can accept a zero-gain split. The [ensemble normalization](https://github.com/scikit-learn/scikit-learn/blob/25dee604bae18205b01548348388baf7a1cdfe0e/sklearn/ensemble/_gb.py#L1024-L1041) then divides by zero if all trees have zero gain and at least one split occurred. The reconstruction returns zeros in that case.
- `_compute_partial_dependence_recursion` sums tree contributions and multiplies by the learning rate, leaving out the initializer. Compare the same centered score or restore a constant intercept. For a varying initializer, evaluate the full model directly. The [guide](https://scikit-learn.org/1.7/modules/partial_dependence.html) also explains why recursion can disagree with row averaging.

This conversion concerns score semantics alone. Store it separately for a full-logit consumer. Keep the original model for resumption and interpretation.

```text
export_binary_scores(B,U,C):
    require B.task == binary
    b = 2*B.b[1]
    terms = deep copy of the first slot of each stage, in order
    for t in terms:
        if t is basis: t.coefficient *= 2
        else:
            for leaf v of t: v.step *= 2
    for i in U.keys:
        score = b
        for t in terms: score += increment([t],U.X[i])[1]
        p[i] = {-1:sigmoid(-score), +1:sigmoid(score)}  # keyed by label
        action[i] = +1 if C[-1,+1]*p[i,+1] > C[+1,-1]*p[i,-1] else -1
    return (b,terms,B.schema,B.class_order),p,action
```

## Priorities for a first fit or a repair

1. For a table with occasional recording errors and absolute-error evaluation, compare a median fit and Huber's mixed treatment. Include squared loss if the mean matters. Use the published $a=0.9$ as a trial, inspect which observations get clipped and compare lower quantiles only if extreme responses are unreliable. If legitimate high responses are systematically missed, raise the quantile or favor a mean model under the actual cost. Predeclare data splits that respect repeated entities and time. A target-derived input missing at prediction invalidates all these fits. Frozen trees cannot recover a missing measurement by changing the loss.
2. For a modest table with plausible interactions, try the paper's 0.1 rate with six leaves and a two-leaf comparison. Inspect the first 100 rounds as a pilot following §10, then extend toward 500 if the selected metric is still improving and latency allows. Treat these as starting budgets. If it bottoms out early, try 0.05 with a longer cap. If computation is capped while the curve still improves, compare a faster rate from scratch. Try 11 leaves only with evidence of missed joint effects or unresolved local structure. Increase minimum child support if rare leaves drive unstable steps. Inspect validation error in the affected subgroup before accepting the change.
3. For unstable classification, first check score conventions, counts and the summed curvatures in failing leaves. Compare larger minimum leaves with the optional damping in `tree_stage`. A trial value of $\lambda$ equal to a small positive leaf curvature of concern halves that leaf's unguarded step. For two balanced-start positive rows with denominator 2, setting $\lambda=2$ changes the correction from 1 to $1/2$. Initialization and the first partition stay fixed. Subsequent gradients may change immediately. The scale depends on retained row count and score units. This borrows the idea of penalized leaf fitting from [XGBoost](xgboost-2016-scalable-tree-boosting.md) while retaining first-order splits. Reject it if the matched-rate comparison and equal-budget retuning show no useful stability or risk improvement, especially on rare classes. Neither comparison alone establishes a universal cause.
4. For expensive classification fits compare no trimming with the low end of §4.5.1's 0.05–0.2 mass range. Inspect wrongly confident examples before dropping low-curvature rows. For squared-error computation, compare the supplied sampling switch with a full-data run at the same leaf budget and with matched wall time. Track variance across seeds. In either case all rows receive each update. Trimming by current loss geometry and sampling uniformly answer different questions. Keep the full-data path if validation or rare-group error deteriorates beyond the task tolerance.

### Account for the full cost

Let $n$ be the training count, $v$ the validation count, $d$ the feature count, $q$ the number of score slots and $h$ the largest tree depth. At a numeric node with $b$ rows the literal rule-by-rule scan costs up to $O(db^2)$ after ordering. At a categorical node with $l$ levels it tests $2^{l-1}-1$ subsets before missing directions. Reserve this for low cardinality. For numeric speed, sort row keys per feature once, keep each child's subsequences, and move whole equal-value groups between running counts and sums. This yields the same gain in exact arithmetic. With cached best splits and a priority queue, balanced numeric searches then cost about $O(q(nd(h+1)+J\log J))$ per round after $O(dn\log n)$ sorting. Filtering ordered lists still reads rows. Unbalanced depth can reach $J-1$. Sorting for medians, quantiles or trimming adds up to $O(qn\log n)$. Updating both tables takes $O(q(n+v)(h+1))$ plus the decision cost, up to $O(vK^2)$ with dense costs. Retaining all scores requires $O(q(n+v))$ numbers in addition to inputs, row indices and $O(MqJ)$ model nodes. Immutable prefixes can share trees.

For a dictionary of $P$ constant-cost shapes, the projection costs $O(nP)$ per round. Absolute line search adds sorting, bounded searches add $O(nR)$ and custom minimization depends on the supplied solver. Serving a tree model costs $O(Mq(h+1))$ per row before decoding. Direct curves multiply raw scoring work by grid size and background size. Evaluating both diagnostics at every observed assignment can require quadratically many predictions in the background size. Sample background rows and compare curve stability if this dominates. Recursive curves visit at most $O(MqJ)$ nodes per grid point with stored counts. Section 10's historical 20 seconds for 500 six-leaf Huber rounds on garnets is one hardware observation. Neither near-logarithmic growth in $J$ nor the earlier trimming speedup cited on p. 1200 is guaranteed by the literal search here.

## Review and remaining limits

The evidence covers document reconstruction and hand calculations. The historical build, exact simulation generator, handling of missing entries in the original studies and isolated effects of the proposed controls remain unresolved. No model was trained or benchmarked for this study.
