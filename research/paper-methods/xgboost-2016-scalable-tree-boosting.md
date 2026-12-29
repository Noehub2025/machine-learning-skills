# XGBoost for scalable tree boosting

## Which decision matters first?

**Check what an absent feature means before choosing a split algorithm.** A tree can learn which branch an unknown value should take. If an input converter has already dropped observed zeros, the tree cannot distinguish those zeros from unknowns. Once the representation is sound, compare exact splits on a manageable sample with cheaper searches on the same rows. If a coarse grid loses useful splits deep in a tree, test more cuts or regenerate them within each node. If data movement dominates, measure the cost of sorting, reading and merging before changing the objective.

Tianqi Chen and Carlos Guestrin presented [*XGBoost: A Scalable Tree Boosting System*](https://www.kdd.org/kdd2016/subtopic/view/xgboost-a-scalable-tree-boosting-system) in 2016. I use the [supplied June 10 revision](https://arxiv.org/pdf/1603.02754v3), including Appendix A. The reconstruction below implements scalar regression and binary classification in pseudocode. The paper's ranking and click experiments provide evidence about the system. They do not specify enough to reconstruct a unique ranking objective or production feature pipeline.

## What changed and what stayed the same

- **Learning.** [Friedman's gradient boosting](https://www.cse.iitb.ac.in/~soumen/readings/papers/Friedman1999GreedyFuncApprox.pdf) fits a learner to the negative loss gradient, then chooses its contribution. A tree can choose a separate step per terminal region. Equations 29–32 in that manuscript explain how curvature-weighted fitting can change the partition even when terminal updates agree for a fixed partition. XGBoost credits earlier second-order boosting in §2. It uses two derivative sums to score a candidate partition and to fit its leaves under the same penalty. Shrinkage and sampling columns are inherited controls.
- **Search.** [Tyree et al.](https://www.cs.cornell.edu/~kilian/papers/fr819-tyreeA.pdf) (§4) already split rows among workers, summarized responses and counts near feature centers, merged nearby bins and returned a layer of splits. Here workers can instead merge bounds on weighted ranks, agree on cut values, then sum the actual derivatives in those common intervals. One part proposes where to look. The other evaluates what would happen there. The sparse search includes missing rows in each node total while visiting only observed values in a column.
- **Execution.** Sorted columns keep pointers back to the observations. The same layout supports simultaneous searches at several nodes, gathering derivatives ahead of use and reading compressed blocks from several disks. The paper combines these ideas with exact and approximate searches. Its broad priority claims and competition counts do not isolate their individual contributions.

## Derive the leaf and the decision to split

A tree maps one row $x_i$ to a leaf $q(x_i)$ with a real score $w_{q(x_i)}$. Figure 1 adds scores from different trees. For one person $2+0.9=2.9$. A binary model applies its probability transformation **after** summing. Let $F_i$ be the raw score, also called the margin, before this round. Include any fixed initial score in $F_i$. With $T$ leaves in the new tree, Equations 1–4 add a penalty $\gamma T+\frac{\lambda}{2}\sum_j w_j^2$ to the sum of losses. The constant cost of earlier trees drops out. Take derivatives of each weighted loss with respect to $F_i$. The first derivative $g_i$ measures slope and the second $h_i$ measures curvature. Freeze both while growing this tree.

For a node containing rows $I$, let $G=\sum_{i\in I}g_i$ and $H=\sum_{i\in I}h_i$. The local quadratic for one leaf is $Gw+\frac12(H+\lambda)w^2+\gamma$. Setting its derivative to zero gives

$$
w^*=-\frac{G}{H+\lambda},\qquad
S(I)=\frac{G^2}{H+\lambda},\qquad
\Delta=\frac{S(L)+S(R)-S(I)}{2}-\gamma .
$$

The minimized contribution is $\gamma-S(I)/2$. Figure 2 puts rows 2, 3 and 5 in the same leaf and adds their statistics before squaring. The score drawn there drops the half while retaining the penalty. Use Equations 5–7 for comparable units. Algorithms 1 and 3 maximize the difference of the three $S$ terms. That ranks splits at a fixed node but needs a threshold of $2\gamma$ to implement a strict positive $\Delta$. A new tree's root cost is constant **given** the decision to add a tree. The controller below chooses how many trees to keep by validation. It does not compare a root-only tree with no tree using $\Delta$.

Two sign and scale checks matter.

1. For $h_i>0$, $g_i f+\frac12h_i f^2=\frac12h_i(f+g_i/h_i)^2-g_i^2/(2h_i)$. The working target is $-g_i/h_i$. Section 3.3 prints the opposite sign. A positive label at a binary margin of zero gives $g=-0.5$ and $h=0.25$ with unit weight. An unpenalized one-row step raises the margin by 2, consistent with Equation 5 and the [historical implementation](https://github.com/dmlc/xgboost/blob/9ef86072f45660f8d10c0b8cf349bbfbb69c4bdf/src/tree/param.h#L142-L153). Work with sums to avoid dividing by tiny individual curvatures.
2. Multiplying observation weights by $c>0$ multiplies both derivative sums by $c$. To keep the same leaf values and decisions, also scale $\lambda$, $\gamma$ and a minimum child curvature by $c$. Then $S$ and $\Delta$ scale by $c$. In the delayed policy the raw improvement also scales by $c$, so scale its growth tolerance $\delta$ and pruning threshold $\tau$ by $c$ as well. For example a raw gain of 1 falls below a threshold of 1.5. Doubling only the gain would keep this split when both children are leaves, while doubling both preserves the pruning decision. Weighted rank fractions do not change. This is an exact-arithmetic claim for the same rows, cuts, gain rule and derivative floor applied before weighting.

For distributed training, add each worker's derivative sums exactly once. The scaling check alone cannot detect an error here. Suppose one worker holds a row with $(g,h)=(3,1)$, and another holds two rows each with $(0,1)$. With $\lambda=0$ the pooled leaf is $-3/3=-1$. Averaging the two workers' per-row means equally gives $-1.5$ because it gives the single row as much influence as the two together. Doubling every observation weight leaves each answer unchanged. Only the pooled result fits the intended sum of losses.

## Implementation contract

The procedures form one portable reconstruction. They use the paper's right-closed intervals, an explicit tie rule and positive net gain before splitting. A separate switch shows the earlier code's pruning order and score units. The implementation notes below distinguish both from a library replay. Standard primitives include sorting, lossless compression, bounded queues, stable sigmoid and softplus, seeded sampling, exact ordered set operations and sums. All model-specific procedures are expanded.

```text
# Inputs to fit: train D and validation V are disjoint nonempty row tables.
# Each has unique ordered row keys i, feature slots 0..m-1 (m>0), finite labels y,
# and positive finite weights a (default 1). Binary labels are 0 or 1.
# The immutable schema fixes order, units, numerical encoding and missing marker.
# Normalize that marker to ABSENT. Reject duplicate coordinates, incompatible
# schemas and nonfinite observed values. Numeric zero remains stored.
# Row records are replayable. Index arrays by original key, even after sorting.
# Shared within fit: immutable options, schema, prepared store and training D.
# In pair, a[i], y[i] are D.a[i], D.y[i]. All local containers start empty.
# sigmoid(F) = 1/(1+exp(-F)), softplus(F) = log(1+exp(F)). Use stable forms.
# depth cap d>=0 counts edges. K>=1 bounds new rounds. eta in (0,1].
# lambda, gamma, minimum child H mu >= 0. Column and row fractions in (0,1].
# method is exact, global, local, static or refine. b>=1 is an integer grid budget.
# branch policy is paper or delayed, with a separate delayed threshold tau>=0
# and positive growth tolerance delta. eta, tau and delta are fixed within a run.
# Count, gradient sum and curvature sum form an additive triple (n,G,H).
# Addition and subtraction are componentwise. Empty sums are zero.
# Lists use zero-based indices and half-open slices. Ranges labeled "through"
# include both endpoints. Maps have independent values per key.
# All arithmetic requires finite results. Stop on overflow, invalid statistics,
# bad input, a failed read or a failed collective. Do not publish partial state.
# A gain comparison uses exact real arithmetic here. Use fixed reduction order
# and adequate precision in a port. Recompute ambiguous complements from rows.

pair(i,F,task):
    if task == square: return (1, a[i]*(F-y[i]), a[i])
    p = sigmoid(F)
    return (1, a[i]*(p-y[i]), a[i]*max(p*(1-p), 1e-16))

risk(V,F,task):
    for i in V:
        if task == square: loss[i] = (F[i]-V.y[i])^2 / 2
        else: loss[i] = softplus((1-2*V.y[i])*F[i])
    return sum(V.a[i]*loss[i] for i in V) / sum(V.a[i] for i in V)
```

In `pair` the label and weight belong to the training table. In `risk` the label and weight belong to validation. The training loss is a **sum**. Validation uses the weighted mean so the reported scale is interpretable. The binary curvature floor comes from [the 2016 objectives](https://github.com/dmlc/xgboost/blob/9ef86072f45660f8d10c0b8cf349bbfbb69c4bdf/src/objective/regression_obj.cc#L31-L44). It changes the quadratic at saturation. The unfloored binary loss is still evaluated. No running feature normalization, backpropagation through split decisions or momentum state is involved.

## Build and query a weighted summary

A sketch is a short list that estimates how much observation weight lies below a given feature value. For the paper's approximate search the weight is $h_i$ on each **observed, participating** row. Equation 8 divides the strict lower rank by total observed weight $W$. Appendix A works in units of weight. A stored value $x$ has three numbers $l,u,w$ such that

$$
l(x)\le\sum_{v_i<x}h_i,\qquad
u(x)\ge\sum_{v_i\le x}h_i,\qquad
w(x)\le\sum_{v_i=x}h_i.
$$

The first two bound strict and inclusive ranks respectively. The last lower-bounds mass exactly at $x$. Group duplicates before sampling. At both endpoints all three numbers are exact. For consecutive $x<y$, $l(x)+w(x)\le l(y)$ and $u(x)\le u(y)-w(y)$. Between two retained values the unknown mass fits in the gap between those inner bounds.

```text
# Q is a sorted map: distinct value -> (l,u,w). W(Q) = last.u, or 0 if empty.
# Keys and map entries in order correspond one-to-one. Lookup of a retained
# key returns its original triple. Every input to exactSummary is sorted.
exactSummary(pairs):
    Q = empty sorted map
    t = 0
    for each distinct value x in order:
        mass = sum(weight for all pairs at x)
        require mass > 0
        Q[x] = (t, t+mass, mass)
        t = t+mass
    return Q

at(Q,x):
    if Q empty or x < first key: return (0,0,0)
    if x > last key: return (W(Q),W(Q),0)
    if x in Q: return Q[x]
    p,r = immediately preceding and following entries in Q
    return (p.l+p.w, r.u-r.w, 0)

merge(A,B):
    Q = empty sorted map
    for x in sorted union of keys(A) and keys(B):
        Q[x] = at(A,x) + at(B,x)
    return Q

query(Q,t):
    require Q nonempty and 0 <= t <= W(Q)
    x = ordered keys of Q
    M[j] = (Q[x[j]].l + Q[x[j]].u)/2 for every index j
    if t < M[0]: return x[0]
    if t >= last(M): return last(x)
    j = largest index with M[j] <= t
    p,r = Q[x[j]], Q[x[j+1]]
    if 2*t < p.l+p.w + r.u-r.w: return x[j]
    return x[j+1]

prune(Q,b):
    if size(Q) <= b+1: return Q
    kept = sorted unique {query(Q, j*W(Q)/b) for j=0 through b}
    return original entries of Q restricted to kept

combineBlocks(orderedSummaries,b):
    A = orderedSummaries    # already pruned once per block, including empties
    while length(A)>1:
        T = empty list
        for consecutive pairs (U,V) in A:
            append prune(merge(U,V),b) to T
        if length(A) odd: append last(A) to T
        A = T
    return A[0]                                      # at least one input block
```

**What the guarantee covers.** In exact arithmetic an $\epsilon$ summary has $u-l-w\le\epsilon W$ at every stored key and $u(y)-w(y)-l(x)-w(x)\le\epsilon W$ across every adjacent gap (Equations 18 and 21–23). Check the difference using $l(x)$, despite the repeated upper rank under Lemma A.2. Addition at the union of keys also adds the extended bounds between keys. Hence the merged uncertainty is at most $\epsilon_A W_A+\epsilon_B W_B$, bounded by the larger relative error times combined weight. Merge the **multisets** even if two workers report identical values.

Algorithm 4 returns a key $x$ with $u(x)-w(x)-\epsilon W/2\le t\le l(x)+w(x)+\epsilon W/2$. For example, choosing the upper neighbor $y$ means $2t$ is at least $l(x)+w(x)+u(y)-w(y)$, which is at least $2(u(y)-w(y))-\epsilon W$. Page 13 prints a plus in that last term inside parentheses. The other bound uses the midpoint test and the stored-key inequality. Combining the two bounds across neighboring grid targets gives gap error at most $(\epsilon+1/b)W$. Removing repeated answers preserves this argument at the last occurrence of one answer and the first of the next. With $P$ blocks the routine has at most $1+\lceil\log_2 P\rceil$ pruning stages on a path. For a desired relative bound $e>0$ a conservative choice is $b=\lceil(1+\lceil\log_2 P\rceil)/e\rceil$. A copied small summary incurs no extra error. This assumes positive mass at each participating key. Exclude zero-weight rows from fitting, while still scoring them when needed. Reject an empty fit. The code returns no cuts on a completely unobserved feature.

That bound controls uncertainty in rank. It cannot guarantee predictive accuracy or even Equation 9's literal strict spacing for ties. With mass 9 at zero and 1 at one, strict normalized ranks jump by 0.9 between the required endpoints even with an exact summary. The jump is **known**. The uncertainty is zero.

**Trace through a merge.** Use one block with values $1,2,3,4$ and unit masses. With $b=2$ the grid asks for ranks 0, 2 and 4. At rank 2 the last test is equality, so retain 3 with $(2,3,1)$ along with 1 and 4. At 2 the reduced summary gives $(1,2,0)$. Merge a second block containing only value 2 with mass 2. Its key now has $(1,4,2)$ and total mass is 6. At target 3 the bracket is 2 and 3, and $6<1+2+5-1=7$. The final keys are 1, 2 and 4. The histogram must revisit the rows. For example the bin ending at 2 contains actual weight 3, even though the retained lower bound on that atom is only 2.

## Keep rows aligned while sorting and streaming

Figure 6 sorts by one feature at a time. A sorted position is **never** a training row number. Precompute this layout once. Keep a row-oriented copy, possibly on disk, for routing and scoring. The following collector handles all active nodes together. An exact search uses one in-memory block. Approximate searches can distribute consecutive blocks among workers. The logical block order and reduction tree stay fixed.

```text
# B>=1 is a row cap, J>=1 the number of disk shards, C>=1 the gather length.
# Disks use lossless column compression and unsigned 16-bit local offsets.
# In-memory blocks keep native offsets. D has a fixed ordinal-to-key vector ids.
# A store holds the manifest, ids and in-memory blocks or their disk locations.
prepare(D,method,disk,B,J):
    ids = training keys in row order
    if method == exact:
        require not disk
        B = length(ids)
    if disk: require B <= 65536
    for block ordinal r from 0 in consecutive chunks of B rows:
        base = r*B
        L = empty list per feature
        for row offset j in this chunk:
            for each stored coordinate (f,x) of D[ids[base+j]]:
                append (x,j) to L[f]
        sort each L[f] by (value,offset)
        if disk:
            write (r,base,row count,compressed columns L) to shard r mod J
        else: store (r,base,row count,L) in memory
    verify all row ranges and locations, seal manifest
    return store

blocks(store):
    if in memory: yield each block in order and return
    on each shard start one producer from its beginning:
        for each assigned block in order:
            read, check integrity, decompress and enqueue into bounded local queue
    for each expected block r in manifest order:
        block = dequeue from queue r mod J, propagating producer errors
        check ordinal, base, count, sortedness and all offsets against manifest
        yield block
        release block after use
    join all producers and check completion
    # On failure cancel producers and unblock all queues before propagating error.

# pos maps each active training key to its current node. Other keys are absent.
# Z[i] is a (1,g,h) triple. Fset is the common selected set of features.
# Each yielded event belongs to the current block and to exactly one feature.
gather(block,f,pos,Z):
    for chunk in consecutive groups of at most C entries of block.L[f]:
        buf = empty list
        for (x,j) in chunk:
            i = store.ids[block.base+j]
            if i in pos: append (pos[i],x,Z[i]) to buf
        for entry in buf in order: yield entry

propose(pos,Z,Fset,b):
    for block in blocks(store):
        in parallel for f in Fset:
            A = empty list per active node
            for (u,x,z) in gather(block,f,pos,Z):
                append (x,z.H) to A[u]
            for each active node u:
                append prune(exactSummary(A[u]),b) to summaries[u,f] in block order
    for each active (u,f):
        Q = combineBlocks(summaries[u,f],b)
        cuts[u,f] = ordered keys of Q
    return cuts
```

In `propose` all per-call lists start empty. A worker can prune each local summary immediately and stream pairs up the reduction tree, holding one unfinished left subtree per height. At end, join pending subtrees from smallest height upward, always placing the older subtree on the left. This gives the displayed pairing even with an odd last block. In distributed use, partition rows once, combine summaries in that order and broadcast the common arrays. Workers without a value contribute an empty summary. Do not sum histograms across workers until their intervals agree.

For example, with two-row blocks and two disks, block 2 lives on disk 0. Its local offset 1 addresses the sixth key. Sorting its observed zero to the front still gathers that key's gradient and node. Reopening the store starts again at block 0. A stale queue or an offset cast above 65,535 could send another row's loss to the split. Figure 8 explains the two loops in `gather`. The first issues indirect reads before the second consumes them. The 2016 [column reader](https://github.com/dmlc/xgboost/blob/9ef86072f45660f8d10c0b8cf349bbfbb69c4bdf/src/data/sparse_page_dmatrix.cc#L21-L85) rotates through prefetched pages. Its optional [compression plugin](https://github.com/dmlc/xgboost/blob/9ef86072f45660f8d10c0b8cf349bbfbb69c4bdf/plugin/lz4/sparse_page_lz4_format.cc#L222-L256) bounds-checks index differences and compresses index and value arrays separately. The paper leaves the actual benchmark codec unspecified.

## Search exact values or common intervals

With sorted distinct cuts $s_0,\ldots,s_{k-1}$ the first interval ends at $s_0$ and has no lower limit. Later intervals are $(s_{j-1},s_j]$. The last key covers all participants. A global proposal is made once at the root of **each tree**. A local proposal repeats on the rows in each active node. Static cuts below are a separate comparison fixed before the first round. At every depth recompute the actual statistics using the current membership.

```text
# cuts=ALL means exact search. Otherwise cuts[u,f] is a sorted vector.
# Hists are ordered maps from a cut to (count,G,H). Keep empty proposed bins.
# Each collective sum includes each block exactly once. For exact search there
# is one block and new keys are appended in order, grouping equal values.
histograms(pos,Z,Fset,cuts):
    Hists = empty map per (active node, selected feature)
    if cuts != ALL: initialize every proposed key in Hists to (0,0,0)
    for block in blocks(store):
        in parallel for f in Fset:
            j = 0 per active node                     # reset on each block
            for (u,x,z) in gather(block,f,pos,Z):
                if cuts == ALL: s = x
                else:
                    v = cuts[u,f]
                    while j[u] < length(v) and v[j[u]] < x: j[u] += 1
                    require j[u] < length(v)
                    s = v[j[u]]
                Hists[u,f][s] += z                    # default zero
    return Hists summed across disjoint worker partitions by (u,f,s)

score(A): return A.G^2 / (A.H + lambda)

bestSplit(total,hists):
    # total includes all active rows at one node, including all-absent rows.
    # hists maps selected feature to the corresponding ordered histogram.
    best = NONE
    for f in increasing feature index:
        observed = sum of all entries in hists[f]
        absent = total - observed
        require 0 <= absent.n <= total.n
        if absent.n == 0: absent = (0,0,0)
        if observed.n == 0: continue
        P = (0,0,0)
        for s in increasing keys of hists[f]:
            P += hists[f][s]
            if P.n == 0: continue
            for default in [RIGHT, LEFT]:
                L = P if default == RIGHT else P + absent
                R = total - L
                if L.n == 0 or R.n == 0: continue
                require L.H > 0 and R.H > 0
                if min(L.H,R.H) < mu: continue
                raw = score(L) + score(R) - score(total)
                if policy == paper and raw/2 <= gamma: continue
                if policy == delayed and raw <= delta: continue
                if best == NONE or raw > best.raw:
                    best = (f,s,default,raw)
    return best

side(row,rule):
    if row[rule.f] is ABSENT: return rule.default
    if row[rule.f] <= rule.s: return LEFT
    return RIGHT
```

A prefix plus **all** missing rows tests default left. Taking the complementary suffix of observed rows gives the same children as the reverse scan in Algorithm 3. Test the last cut too. It separates all present from all missing even if every stored value is identical. The reverse edge case with all missing on the left gives a mirror partition on training rows. I skip empty observed prefixes. When several cuts send all observed rows left, the first such cut wins among them. With global cuts $0,2,4$ and a node holding just value 1 and an absent value, the empty prefix at 0 is skipped. Under unit weights, squared loss, zero margin, labels 0 and 2, no penalties and unit shrinkage, both 2 and 4 give raw gain 2. Keeping 2 routes a future value of 3 right to score 2. Keeping 4 would send it left to score 0. If the training node has no missing rows both defaults tie, so this reconstruction sends future missing rows right. In general ties prefer smaller feature index, then smaller cut, then default right. Explicit zeros belong to ordinary intervals.

**Trace through a split.** Take one feature, unit weights, $F=0$, squared loss, $\lambda=1$, $\gamma=0$, $\mu=1$, depth one and $\eta=0.5$. Values are $(0,0,2,\text{absent})$ and labels are $(-1,-1,1,1)$. The total is $(4,0,4)$. At cut 0, default right yields children $(2,2,2)$ and $(2,-2,2)$ with $\Delta=4/3$. Default left gives $(3,1,3)$ and $(1,-1,1)$ with $\Delta=3/8$. The presence-only cut also gives $3/8$. Exact search and a sketch retaining both keys agree. After shrinkage the two zeros receive $-1/3$ and both the 2 and the unknown receive $1/3$. On the next round the first gradient is $2/3$. Dropping the two zeros before **prediction** sends both to the positive leaf. Dropping them before **fitting** leaves only the separation at 2, with different statistics. If omitted entries encode known zeros, materialize those zeros consistently before fitting and scoring. Keep a separate marker for genuinely unknown values. Merely forcing the default to match the route of zero can lose a candidate. With one omitted zero and one stored 1, the sole observed cut is 1 and both go left. Storing zero supplies a cut at 0 that separates them. A compact equivalent must account for the zeros and their weights during proposal, aggregation and routing.

## Fit, select and use an ensemble

The optional `refine` policy is a proposed test for descendants whose observations fall in one global interval. It spends at most $R$ extra node-feature sketches per level, ordered by observed curvature. It keeps all original cuts. The baseline `global` corresponds to $R=0$. Supplying a new feature to a frozen model is not required.

```text
# options include integer R>=0 and fixed seed. N is the set of active nodes.
# common[f] maps each feature to its tree-wide or static cut vector.
# Each call to propose derives active nodes from the distinct values of pos.
atLevel(pos,Z,Fset,method,common):
    if method == exact: return histograms(pos,Z,Fset,ALL)
    if method == local:
        return histograms(pos,Z,Fset,propose(pos,Z,Fset,b))
    cuts[u,f] = copy(common[f]) for each u in values(pos), f in Fset
    A = histograms(pos,Z,Fset,cuts)
    if method != refine or R == 0: return A
    targets = empty list
    for (u,f) in cuts:
        nonempty = [z for z in A[u,f].values where z.n > 0]
        if length(nonempty) == 1 and nonempty[0].n >= 2:
            append (-nonempty[0].H, u, f) to targets
    changed = false
    for (_,u,f) in first R entries of lexicographically sorted targets:
        subset = {i:u for i in pos if pos[i] == u}
        extra = propose(subset,Z,{f},b)[u,f]
        new = sorted union of cuts[u,f] and extra
        if new != cuts[u,f]:
            cuts[u,f] = new
            changed = true
    if changed: return histograms(pos,Z,Fset,cuts)
    return A

# A node holds its triple, candidate leaf value and either NONE or a rule
# plus two children. A node key is its path of LEFT/RIGHT symbols from root,
# ordered LEFT before RIGHT. A fresh node starts with rule NONE.
grow(X,Z,Fset,method,staticCuts):
    # X is the nonempty set of sampled training keys, Z holds their triples.
    root = fresh node
    pos = {i:root for i in X}
    common = staticCuts                             # NONE unless static
    if method in {global,refine}:
        Q = propose(pos,Z,Fset,b)
        common = {f:Q[root,f] for f in Fset}
    for depth = 0 through d:
        N = distinct values of pos
        if N empty: break
        for u in N:
            u.total = global sum of Z[i] over i in pos with pos[i] == u
            require u.total.n > 0 and u.total.H > 0
            u.leaf = -eta*u.total.G/(u.total.H+lambda)
            if u.total.H < mu: u.leaf = 0
        if depth == d: break
        A = atLevel(pos,Z,Fset,method,common)
        for u in N:
            u.rule = bestSplit(u.total,A[u,*])
            if u.rule != NONE:
                u.child[LEFT], u.child[RIGHT] = two fresh nodes under u
        next = empty map
        for i in pos:
            u = pos[i]
            if u.rule != NONE:
                next[i] = u.child[side(D[i],u.rule)]
        pos = next
    if policy == delayed:
        for u in postorder from root:                # children before parent
            if u.rule != NONE and both children have rule NONE and u.rule.raw < tau:
                discard children and set u.rule = NONE
    return reachable nodes from root with stored rules and scaled leaf outputs

treeValue(tree,row):
    u = tree.root
    while u.rule != NONE: u = u.child[side(row,u.rule)]
    return u.leaf

margin(model,row):
    F = model.base
    for tree in model.trees in stored order: F += treeValue(tree,row)
    return F

predict(model,rows):
    require rows obey model.schema
    for key i in supplied order:
        F = margin(model,rows[i])
        require finite F
        emit (i, sigmoid(F) if model.task == binary else F)
```

Independent column work uses a fixed row set and current node map. With distributed rows, form global totals once per node and broadcast the same rules before updating each worker's map. A node's total is the sum over rows, **never** the sum over columns. These sums can be formed in one pass by node. The procedures write a new tree only. The minimum child test is a historical control. Applying it to an undersized root gives a zero step, following the historical weight routine. Positive-curvature children with $\mu=0$ still require a strictly positive denominator.

```text
# fit uses common immutable options. Task is square or binary.
# base is a finite raw score. seed, round and purpose specify independent
# deterministic uniform permutations of ordered lists. Trials use fixed sizes.
# start is NONE or a compatible immutable ensemble. Continuing from it
# opens a new validation window. Resume instead restores the entire checkpoint.
# Check compatibility of feature identities, units, marker and comparison rule
# (closed left), scaled leaf encoding, task and base. Reject incompatible input.
# Each checkpoint includes identities of data, store and options. On failure
# retain the preceding commit, reconstruct its scores by traversal and retry
# only after fixing the cause. Changed inputs or options require a fresh fit.
fit(D,V,task,base,start):
    validate inputs and options
    store = prepare(D,method,disk,B,J)
    staticCuts = NONE
    if method == static:
        p0 = {i:rootKey for i in D}                   # one dummy node
        Z0 = {i:(1,0,D.a[i]) for i in D}
        T0 = propose(p0,Z0,all m features,b)
        staticCuts = {f:T0[rootKey,f] for f=0 through m-1}
    model = (schema,task,base,empty tree list) if start == NONE else copy(start)
    require model schema, task and base match
    F[i] = margin(model,D[i]) for each training key
    U[i] = margin(model,V[i]) for each validation key
    s = risk(V,U,task)
    require finite F,U,s
    commit checkpoint (model,F,U,bestLoss=s,bestSize=length(model.trees),done=0)
    # Resume here after verifying the same data, options, seed and store.
    while done < K:
        r = length(model.trees)
        X = first max(1,floor(rowFraction*size(D))) keys of
            permutation(training keys,seed,r,"row")
        Fset = first max(1,floor(columnFraction*m)) indices of
            permutation(all m features,seed,r,"column")
        Z = {i:pair(i,F[i],task) for i in X}
        require finite triples with positive H
        tree = grow(X,Z,Fset,method,staticCuts)
        require finite reachable leaf scores and valid rules
        Fnew[i] = F[i] + treeValue(tree,D[i]) for every training key
        Unew[i] = U[i] + treeValue(tree,V[i]) for every validation key
        require finite Fnew,Unew
        s = risk(V,Unew,task)
        require finite s
        loss,sizeKept = bestLoss,bestSize
        if s < bestLoss: loss,sizeKept = s,r+1
        atomically replace checkpoint and live state with
            (model with tree appended,Fnew,Unew,loss,sizeKept,done+1)
    return copy of model with trees restricted to [0:bestSize]

# Serving after selection, without labels
chosen = fit(D,V,task,base,start)
predictions = collect predict(chosen,unseenRows) in supplied order
```

Use zero as a transparent initial margin for a binary demonstration, or initialize to log odds from a training-only rate strictly between zero and one. For regression the training weighted mean is the best constant under squared loss. Figure 1 implicitly uses zero. The historical learner converts its logistic base probability to a margin. Do this once. Storing shrunk leaves avoids reapplying the learning rate at prediction. Sampling removes rows only from construction. Scoring every training row keeps future derivatives current. For binary validation, evaluating the loss at the signed margin avoids subtracting two large near-equal values for a correct positive. The validation comparison includes the incoming model and keeps the earliest prefix on equal loss. An independent test set is still needed for reporting.

For the four-row trace above, let validation contain a zero with label $-1$ and an absent value with label 1, equally weighted. With one round and all rows, mean loss falls from $1/2$ to $2/9$. Both validation examples pick the corresponding shrunk leaf. Returning the selected model and scoring a new row with value exactly zero gives $-1/3$. In a separate binary example a margin of zero followed by a stored step of 1 gives probability $1/(1+e^{-1})$. No labels enter that computation.

A failed operation discards the uncommitted tree, provisional margins, histograms and trial loss. If initialization fails there is no new checkpoint. Otherwise keep the last committed model, cached scores, winner, step, data and option identities. Reopen verified blocks on retry, rebuild static cuts deterministically if necessary and repeat the same round. Check that cached margins match a traversal in the same order, or rebuild them before generating derivatives. Returning a selected prefix must leave the longer resume checkpoint intact.

## Where the reconstruction and the releases differ

| Decision | Consequence for reproduction |
| --- | --- |
| Which side gets equality? | Algorithm 2 uses a closed upper endpoint. The June 2016 [tree traversal](https://github.com/dmlc/xgboost/blob/9ef86072f45660f8d10c0b8cf349bbfbb69c4bdf/include/xgboost/tree_model.h#L536-L545) sends observed values left under strict less-than. The [exact updater](https://github.com/dmlc/xgboost/blob/9ef86072f45660f8d10c0b8cf349bbfbb69c4bdf/src/tree/updater_colmaker.cc#L481-L540) often uses midpoints and special outer thresholds. The [histogram updater](https://github.com/dmlc/xgboost/blob/9ef86072f45660f8d10c0b8cf349bbfbb69c4bdf/src/tree/updater_histmaker.cc#L460-L483) skips the first sketch key, offsets later keys and adds a high sentinel. Between observed 0 and 2, $x\le0$ and $x<1$ agree on training values yet disagree on 0.5. Keep the comparison operator with each imported model or reject the import. |
| How are equal scores and missing directions handled? | [TrainParam and SplitEntry](https://github.com/dmlc/xgboost/blob/9ef86072f45660f8d10c0b8cf349bbfbb69c4bdf/src/tree/param.h#L156-L168) use density, indicator status and configuration to decide which exact scan directions to run. Lines 289–295 favor the lower feature index and otherwise preserve the first equal winner. The reconstruction always tests both directions for an interior cut. Summation order can still change a near tie. |
| When is a split removed? | With the extra absolute penalty and step clipping off, historical `CalcGain` returns $S$. The [grower](https://github.com/dmlc/xgboost/blob/9ef86072f45660f8d10c0b8cf349bbfbb69c4bdf/src/tree/updater_colmaker.cc#L602-L615) tests a small tolerance before the [pruner](https://github.com/dmlc/xgboost/blob/9ef86072f45660f8d10c0b8cf349bbfbb69c4bdf/src/tree/updater_prune.cc#L47-L59) compares the unhalved improvement with `min_split_loss` when both children are leaves. Even setting $\tau=2\gamma$ leaves equality and ordering differences. With raw gain 1, $\gamma=1$, $\tau=2$ and a tiny tolerance, immediate testing rejects the split. Delayed testing collapses it if both children are leaves but retains it if one child keeps a profitable split. |
| Which sketch is being tested? | The 2016 [summary code](https://github.com/dmlc/xgboost/blob/9ef86072f45660f8d10c0b8cf349bbfbb69c4bdf/src/common/quantile.h#L183-L219) samples an interior rank range. Its extended version at lines 335–428 treats heavy entries separately. `Query` there looks up bounds by **value**. Algorithm 4 asks for a **value by rank**. The paper proof above applies to the appendix grid, without certifying the code's thinning, floating-point repairs or special handling. |
| How often are cuts built? | The [2016 registrations](https://github.com/dmlc/xgboost/blob/9ef86072f45660f8d10c0b8cf349bbfbb69c4bdf/src/tree/updater_histmaker.cc#L875-L890) include local and global updaters. [Version 2.1.0](https://github.com/dmlc/xgboost/blob/213ebf7796b757448dfa2cfba532074696fa1524/doc/treemethod.rst#L40-L49) describes `approx` using root Hessians and `hist` reusing cuts from input weights. Its [approximate updater](https://github.com/dmlc/xgboost/blob/213ebf7796b757448dfa2cfba532074696fa1524/src/tree/updater_approx.cc#L274-L308) extracts curvatures after sampling and can reuse batches for constant curvature. The old local updater was [removed](https://github.com/dmlc/xgboost/blob/213ebf7796b757448dfa2cfba532074696fa1524/doc/treemethod.rst#L108-L117). Our `static` option isolates reuse with the same sketch routine. It does not reproduce all later binning rules. |

The historical exact updater also supports Bernoulli row sampling and samples among nonempty columns. The demonstration uses fixed positive sample sizes across all declared columns. Record the permutation generator and seed derivation along with row order for reproducibility. Different implementations of a uniform shuffle need not agree on a numeric seed. The [2016 parameter defaults](https://github.com/dmlc/xgboost/blob/9ef86072f45660f8d10c0b8cf349bbfbb69c4bdf/src/tree/param.h#L61-L73) include depth 6, learning rate 0.3, minimum child curvature 1, squared penalty coefficient 1 and zero minimum split loss. The first two differ from the published experimental recipe. The paper does not specify all the others for the benchmark runs. Per-level column sampling, multiple trees per round, clipping and an absolute leaf penalty would change the implementation. They are outside this reconstruction of Equations 1–9.

## What the measurements support

Section 6.2 specifies maximum depth 8, shrinkage 0.1 and all columns unless stated. The single-server comparisons on the first three datasets used two eight-core Xeon E5-2470 processors and 64 gigabytes of memory, using all cores unless varied. Allstate and Higgs each used ten million randomly selected training rows with the remainder for evaluation, plus named subsets. Yahoo used its official split. The plotted curves and tables provide no repeated-run intervals.

| Question | Evidence from the supplied paper | Decision and alternative explanation |
| --- | --- | --- |
| Can fewer cuts work? | Figure 3 tracks test area under the receiver operating characteristic curve (AUC) on Higgs, 28 features. Around iteration 90 exact, global $\epsilon=0.05$ and local $0.3$ reach about 0.82. Global $0.3$ is near 0.80. | Try a finer root grid before paying for local recomputation. This plot matches round counts, without matching time, actual distinct cuts or uncertainty. The figure's rough reciprocal relation is not a measured bucket count. |
| Does skipping absences matter? | Figure 5 on 10,000 Allstate rows, largely sparse from one-hot encoding in a 4,227-feature dataset, reports over 50-fold acceleration. | The plotted 16-thread gap looks closer to 1.5 versus 0.06 seconds per tree. Do not transfer the headline ratio to every thread count or to dense data. Match the missing semantics before timing. |
| Does reading ahead help? | Figure 7 reports roughly a factor of two on the larger exact searches, with little separation at one million rows. Figure 9 tests $2^{12},2^{16},2^{20},2^{24}$ rows per approximate block on both ten-million-row sets. | Try $2^{16}$ where a 16-bit offset suffices. Test adjacent feasible sizes and thread counts. Work per thread and cache pressure move together. Figure 8 illustrates a dependency, without measuring cache misses. |
| Does sampling half the columns help? | Table 3, 500 exact trees on Higgs-1M, reports seconds per tree and test AUC of 0.6841 and 0.8304 for XGBoost, 0.6401 and 0.8245 with half the columns, 28.51 and 0.8302 for scikit-learn, 1.032 and 0.6224 for R's gbm. | Some informative features may be left out. Tree growth, parallelism and implementation also differ among libraries. The speed comparison supports the tested system. It cannot isolate regularization. |
| Does ranking give the same answer? | Table 4, 500 trees on Yahoo's Learning to Rank Challenge, lists 473,000 rows in Table 2 and 700 features. Seconds per tree and normalized discounted cumulative gain at rank 10 are 0.826 and 0.7892 for exact XGBoost, 0.506 and 0.7913 at half columns, 2.576 and 0.7915 for Tyree's approximate parallel booster. Figure 10 shows the thread sweep. | The small improvement from sampling could reflect regularization or variation. Retest with queries kept intact and equal tuning budgets. The fast variant does not lead the table on ranking quality. |

On Criteo the authors used 13 integer features and 26 identifier fields, replacing each identifier with a historical count and average click-through rate. The first ten days supplied statistics for the following ten days of training, giving 67 columns and 1.7 billion rows. The minimum history, unseen-value rule and smoothing are unspecified. A same-row label average would change the available information.

- **Single machine, §6.5.** A c3.8xlarge had 32 virtual cores, 60 gigabytes of memory and two 320-gigabyte solid-state drives. Figure 11 attributes about threefold speedup to compression and another factor of two to sharding. At the one common basic point near 200 million rows the graph reads roughly 1,700, 300 and 200 seconds per tree. Those ratios differ from the caption. Basic runs then lack disk space. The cache transition near 400 million rows changes the regime. Only the combined path reaches 1.7 billion. Section 4.3 reports a compression ratio of 26–29 percent, without a per-dataset breakdown.
- **Cluster, §6.6.** Figure 12 uses ten iterations on 32 m3.2xlarge machines with eight virtual cores, 30 gigabytes of memory and two 80-gigabyte drives each, reading from Amazon Simple Storage Service. The authors report over tenfold speed relative to Spark MLlib and about 2.2-fold relative to H2O per iteration. The panel including loading especially disadvantages H2O. Missing full-size baselines prevent a matched comparison there. Figure 13 varies machines from 4 to 32 on all rows. The caption attributes slightly better than linear scaling to file cache, whereas the text calls it linear. More machines increase aggregate memory and disk throughput too. These tests establish processing capacity under those conditions. No corresponding predictive-quality curve establishes a gain on clicks.

## Adaptation, costs and checks that could change the choice

### Select controls in a defensible order

1. **Inputs and objective.** Try binary loss for a claim indicator with features available at underwriting time. A score for expected cost needs new supervision and a suitable loss. A real-valued outcome with comparable error costs can use the squared path directly. A table of query-document pairs without query boundaries cannot reproduce a within-query ranking experiment. The scalar classifier emits probabilities for individual labels. It supplies neither pair construction nor a ranking objective. Keep query groups and a separate evaluation protocol if ranking is the requirement.
2. **Capacity and duration.** For a diagnostic on moderately sized data, try all rows and columns, depth 3 and 6, $\lambda=1$, $\mu=1$, $\gamma=0$ and a constant $\eta=0.1$. These are proposed trials with unit weights. Depth 3 limits the number of interactions per path, while 6 tests a larger search. Set the cap from affordable per-round time and serving depth. If validation is still improving at the cap, extend it if feasible. If early updates overshoot, try 0.05 with up to twice as many rounds. No warmup, decay or distinct parameter groups are required by the paper. The constant rate is the peak. Only the new leaves receive this scaling.
3. **Weak support.** Inspect child curvature and the gap between train and validation scores. At initial binary probability 0.5, four unit-weight observations contribute total curvature 1, while one squared-loss observation suffices. If tiny leaves produce extreme changes, compare $\mu$ at 1 and 4 or $\lambda$ at 1 and 10 separately. Raise $\gamma$ to remove splits with small net reductions, using the observed distribution of unpenalized half-gains to choose meaningful trials. If no split survives, check units, child constraints and missing semantics before increasing depth.
4. **Search and sampling.** On the same training subset compare exact search with $b=32$ and 128, tracking the actual count of cuts, disagreement on fixed nodes, validation and time. These budgets test resolution. They are independent of the paper's plotted $\epsilon$ settings. With all rows included and constant positive curvature before multiplication by row weights, each $h_i$ is proportional to its input weight. Thus static and per-tree proposals agree in this reconstruction for the same weights, blocks and merge order in exact arithmetic. Nonconstant curvature can shift the grid. Test half the features when many columns compete, or a separate 80 percent row trial if the fit varies strongly with individual rows. Recheck effective penalties after sampling. [LightGBM](https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf) instead studies biased row sampling with correction and combining mostly exclusive features. Neither restores a useful threshold absent from every candidate set.

### A bounded trial for lost resolution

Use `refine` only if inspection on training rows shows that a global grid merges distinct values in a consequential descendant. [McRank](https://proceedings.neurips.cc/paper_files/paper/2007/file/b86e8d03fe992d1b0e19656875ee557c-Paper.pdf) adjusts occupied bin widths in preprocessing. XGBoost's own local algorithm rebuilds all selected node-feature grids. The trial above intervenes between those two choices. It spends the next available sketch on one occupied interval with high observed curvature. That signal can favor a constant column, overlook a low-curvature error or miss a useful boundary when two bins are occupied.

For one block with equally weighted values 1 through 8 and $b=2$, global keys are 1, 5 and 8. Suppose previous splits leave values 2 through 5 together with current squared-loss gradients $(1,1,-1,-1)$, each with curvature 1. No global cut separates them. A local sketch returns 2, 4 and 5. With the four-row example's penalties, shrinkage and depth room, cuts 2 and 4 each give $3/8$, so choose 2. A value of 2 receives $-1/4$ instead of zero. Exact search could also cut at 3 with gain $4/3$. This is a construction showing both the opportunity and the residual error.

**Preserve the incoming model.** Pass a compatible selected model as `start`. At conversion copy the base, comparison convention, feature identities, missing routes, tree order and shrunk leaves. Recompute scores on all new training and validation rows. Check routes on boundary values and missing values before continuing. There are no learned thresholds to convert into the new grid. Old thresholds remain stored unchanged. The new search operates only in `atLevel` for the next tree. The same current margins give the same derivatives before that first change. Membership and fitted leaf values can change immediately, and the following round's derivatives can then differ. No earlier split receives a gradient. If the selected prefix adds zero trees or a node gets no extra keys, its original prediction or candidate set respectively survives. Turning refinement off later leaves the added trees in place. Restore the incoming checkpoint to undo their influence. Incompatible units, missing semantics, comparison operators or target links require a verified conversion or refit.

Compare $R=0$ and 1 first with identical rows, sampling seeds, tree cap and shrinkage. With $R=0$ the call returns the global histogram unchanged. Check split recovery against exact search on fixed nodes, then validation, slice performance, time and peak storage against a larger global grid and full local search. Repeat with the same tuning budget per option, allowing each to choose depth, rate and duration. Reject refinement if it only recovers training gain or loses under the available time budget. Failure after limited tuning does not by itself identify whether the trigger, grid budget or training recipe caused the loss. A model already trained without raw values cannot recover them from its bin identifiers alone. Keep original features available for this trial.

### Account for the complete cost

Let $n$ be training rows, $v$ validation rows, $E$ the number of observed training coordinates including stored zeros, $P$ blocks and $q$ the largest cut count per feature at an active node. For $K$ new trees of depth at most $d$, §4.1 gives exact split work of order $E\log n+KdE$ with one presort instead of $KdE\log n$ with repeated sorting. Approximate sorted blocks reduce presorting to order $E\log B$. The paper contrasts a linear scan with a binary search per value costing an extra $\log q$ factor. These are scan estimates. Actual costs include the following.

- With $L$ active nodes and $m'$ selected features, a histogram holds up to $Lm'q$ triples. Scanning data and moving the ordered cut cursors costs up to order $E+PLm'(1+q)$ per level, plus reduction and scoring. The extra term includes cursor initialization even for entirely absent features. Exact grouped maps here can hold order $E$ entries. A streaming exact scan could instead keep per-node running sums and best candidates. Quantile collection requires another pass for each proposal scope. Summaries need up to $b+1$ retained entries per block and node-feature pair, plus scratch for the block being processed. Prune locally before storage to realize that cap. A sorted merge is linear with two cursors. Precompute midpoints and use ordered queries for linear work in the source length plus grid size. Rebuilding every midpoint array per query would multiply those costs. Communication includes both merged summaries and reduced histograms. The displayed refinement may make $R$ additional scans and one histogram rebuild per level.
- Keep the original table, sorted columns, row keys, derivative and position arrays, training and validation scores, the ensemble and any staged checkpoint. A literal batch list of all exact block summaries can consume order $E$ before pruning. Disk operation needs bounded page buffers per shard and the current statistics in memory. Compression trades processor work for reads. Test cold and warm caches, disk capacity, worker imbalance and total bytes transferred.
- Each complete round also computes up to $n$ derivative pairs, routes participating rows at each depth, traverses the new tree on $n+v$ rows, computes validation loss and commits state. With constant-time coordinate lookup, scoring costs order $(n+v)(d+1)$ per round. A sparse lookup or extra disk pass adds cost. A warm start also traverses the incoming trees. The model stores only reachable nodes for prediction, up to order $2^d$ per full tree. A new row traverses one path per retained tree and uses one final transformation. It needs neither sketches nor training gradients.

## Review and remaining gaps

The precise benchmark commit, ranking objective settings, compression codec and run variability remain unresolved. The proposed controls, continuation protocol and selective refinement have no measured results here. Neither the pseudocode nor the historical binaries were run.
