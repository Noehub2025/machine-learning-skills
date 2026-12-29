# How to train a convolutional classifier made of logic gates

A filter in LogicTreeNet asks a small Boolean question at every image position. Eight bits from a local patch enter seven two-input gates. Training adjusts what each gate does. Deployment fixes the seven answers once per filter and reuses them everywhere. This gives the model a way to recognize a shape in different locations while keeping its hard forward pass entirely discrete.

For a concrete operating point, the base model scored 80.17% on the ten-class Canadian Institute for Advanced Research image benchmark (CIFAR-10) with 16.0 million gates. The authors report 24 nanoseconds per image on a Xilinx VU13P field-programmable gate array (FPGA), limited by input transfer. Their largest model reached 86.29% with 61.0 million gates. The paper gives the gate count and accuracy for that model, but only the smaller models went through the reported FPGA timing study. These are results for the authors' input encoders, training procedures and hardware designs. [Petersen et al., NeurIPS 2024, Tables 1–2](https://proceedings.neurips.cc/paper_files/paper/2024/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf#page=8)

## What changed in 2024

The closest predecessor already learned a distribution over the 16 possible two-input Boolean functions. It drew fixed input wires, flattened the image, used three or more random layers in representative models, and classified by counting active output gates assigned to each class. Once training finished, each gate took its most likely operation. A random circuit can compare distant pixels, but its wiring supplies no reason to learn the same local comparison elsewhere. A Gaussian initialization also made intermediate values drift toward one half in deep circuits. The 2024 work changed where signals meet, what gets shared and how gates begin training. [2022 method](https://proceedings.neurips.cc/paper_files/paper/2022/file/0d3496dd0cec77a999c98d35003203ca-Paper-Conference.pdf) · [2024 method, Sections 2–3](https://proceedings.neurips.cc/paper_files/paper/2024/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf#page=3)

| Decision | Mechanism and consequence |
| --- | --- |
| Learn a tree per output channel | A complete tree of depth $d$ uses $2^d$ ordered inputs and $2^d-1$ gates. The leaf offsets and node parameters move together over the image. Depth lets several comparisons interact within a single patch. Padding and strided pooling still affect behavior at boundaries and after a one-pixel shift. |
| Pool four neighboring outputs | Training takes the largest continuous response. In the hard circuit this is Boolean OR. A single selected location supplies the derivative, so a fused implementation can recompute just its tree in the backward pass. |
| Favor a wire at initialization | The logit for the operation that copies the first input starts at 5. A gate can later change to any truth table. This preserves a stronger path for signals and can leave many removable wires after discretization. |
| Design the training and inference layouts separately | The differentiable model stores real logits shared across spatial positions. A spatially unrolled circuit may instantiate the selected operation at every position. A routing group constrains the wires, and synthesis can eliminate constants, projections and unused work. A parameter count cannot substitute for a circuit count. |

## Build the signal path

The pseudocode is original. It specifies a portable reconstruction, with source gaps called out where they matter. “Soft” means differentiable training or soft evaluation. “Hard” means evaluating the stored Boolean tables. Use zero-based indices throughout. Training batches contain independent images. The forward routines below describe one image and apply separately to every example.

### Encode the input

The small and medium CIFAR-10 models use two bits of intensity precision represented by three binary planes per color channel. The public predecessor supplies the exact three-threshold convention. The base, large and giant models instead start with five-bit samples and apply fixed thresholded edge and curvature filters. Supplying 31 plain threshold planes would train another architecture. Appendix A.2 gives one-bit precision on MNIST. The one-bit cutoff below is a tutorial choice. [Section 3.5](https://proceedings.neurips.cc/paper_files/paper/2024/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf#page=6) · [Author code for three thresholds](https://github.com/Felix-Petersen/difflogic/blob/469702c01ff0bfac9cdc6a395134252e11a56bd8/experiments/main.py#L55-L65)

Inputs: X contains unsigned 8-bit samples in channel, row, column order. MODE selects an encoding. For DETECT5 the contract takes a nonempty ordered filter bank. Each filter supplies integer (channel, row-offset, column-offset, coefficient) taps and an integer threshold. Signed accumulation, zero extension, truncation to the top five bits and strict thresholds define this illustrative bank interface. Historical coefficients, rounding and boundary policy for those detectors were not verified.

~~~text
ENCODE(X, MODE, bank):
    if MODE is THREE:
        for t = 1..3, c = 0..C-1, each position (i,j):
            bits[(t-1)*C+c,i,j] = int(4*int(X[c,i,j]) > 255*t)
    if MODE is ONE:
        require C == 1
        bits[0,:,:] = int_elementwise(X[0,:,:] >= 128)
    if MODE is DETECT5:
        require bank supplied
        Q = floor_elementwise(X / 8)                  # integer coordinates 0..31
        for filter f in order, each position (i,j):
            v = 0
            for (c,dr,dc,weight) in f.taps:
                v += weight * read_with_zero_extension(Q,c,i+dr,j+dc)
            bits[f.index,i,j] = int(v > f.threshold)
    return bits
~~~

A red byte of 128 gives $(1,1,0)$ in its three threshold planes. A five-bit pair $(3,8)$ and the illustrative horizontal difference taps $(-1,+1)$ with threshold 4 give one. The latter check demonstrates the bank interface only. An exported detector uses the identical integer rule. An accumulator wide enough for $31\sum |w|$ in magnitude prevents overflow from flipping the threshold result.

### Define a gate once for learning and deployment

For each gate ID, its four binary digits list the answers for inputs $00,01,10,11$, most significant digit first. Thus ID 1 is AND, ID 3 returns the first input, ID 5 the second and ID 6 exclusive OR (XOR). The soft extension combines these four answers with the bilinear weights for two independent Bernoulli inputs. This is a *local* polynomial definition. Two paths that share an upstream activation can be correlated, so deep soft outputs need not equal the true probability of a Boolean circuit with those shared random inputs. [Equation 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf#page=3) · [Public gate identities](https://github.com/Felix-Petersen/difflogic/blob/469702c01ff0bfac9cdc6a395134252e11a56bd8/difflogic/functional.py#L7-L74)

Definitions: a,b are scalars in [0,1] in soft mode and bits in hard mode. A soft node holds 16 finite logits, shared by all uses of its node ID. A hard node holds one integer op from 0 to 15. argmax_first returns the smallest maximizing index. Softmax subtracts its maximum before exponentiation. The readout temperature has no role in this gate.

~~~text
TABLE(op,u,v): return (op >> (3 - (2*u+v))) AND 1

INIT_NODE():
    z = sixteen zeros
    z[3] = 5
    return z

GATE(node,a,b,mode):
    if mode == HARD: return TABLE(node.op,a,b)
    p = softmax(node.z)
    m = [(1-a)*(1-b), (1-a)*b, a*(1-b), a*b]
    for op = 0..15:
        h[op] = sum over u,v in {0,1} of m[2*u+v]*TABLE(op,u,v)
    return dot(p,h)

FREEZE(model):
    circuit = copy encoding, wiring, shapes and class assignments from model
    for each distinct learned node n:
        circuit[n].op = argmax_first(model[n].z)
    return circuit
~~~

Initially $p_3=e^5/(e^5+15)\approx0.9082$ and each other gate has probability about 0.00612. At any input pair the sixteen soft functions sum to eight. The initial gate therefore computes $[(e^5-1)a+8]/(e^5+15)$, with slope about 0.902 along the first wire and zero along the second. Its hard version returns $a$ exactly. The initial soft values are close to a copy, never exact copies of a binary zero or one. With upstream derivative $r$, each logit gets $r p_i(h_i-f)$. Even gates with identical starting logits can receive different first updates because their truth tables respond differently to the observed inputs. Fully symmetric inputs, losses or wiring can still cancel a gradient. [Section 3.2 and Figure 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf#page=5)

### Fix the wiring and slide the trees

CIFAR-10 uses four depth-three blocks with 3-by-3 receptive fields, one pixel of zero padding, and $k,4k,16k,32k$ output channels. Pooling produces spatial sizes $16,8,4,2$. The Modified National Institute of Standards and Technology (MNIST) digit classifier maps $28$ to $24$ with a valid 5-by-5 first block and pools to $12$. Two padded 3-by-3 blocks then pool to $6$ and $3$, with channel widths $k,3k,9k$. CIFAR-10 has 15 learnable gate levels (four times three plus three head layers) and eight fixed levels for four two-level OR pools, giving logical depth 23 before the readout. The three head layers have $1280ko,640ko,320ko$ gates. The head multiplier $o$ is two for CIFAR-10 B/L and MNIST S/M, one for the other variants. Flattened inputs to the head number $128k$ or $81k$, respectively. [Appendix A.1 and Figure 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf#page=14)

Inputs: Config specifies ordered block tuples (output channels, field size K, padding P, depth d), head widths, groups G, encoder and classes J. The tutorial uses G=1 without a routing constraint, or G=k/8 for the paper's grouped layout. All model dimensions are positive integers, d>=1, G>=1, and input/output geometry is fixed. An input channel may be visible to every group in the first block. In subsequent blocks and the head, each signal has one fixed owner group. The first-layer fanout and the exact random sampling and group numbering below are portable choices. Widths and class allocations must allow positive equal-sized class groups and nonempty source groups. Sampling is seeded; save actual wiring.

~~~text
BUILD(cfg, seed):
    rng = seeded_generator(seed)
    available = channel IDs from cfg.encoder, visible to all first-stage groups
    for block spec (N,K,P,d) in cfg.blocks:
        for output q = 0..N-1:
            group = q mod G
            local = available visible to group
            channels = sample_without_replacement(rng, local, min(2,len(local)))
            # Ensure both selected channels occur if available; reuse allowed.
            labels = shuffled(rng, channels + independent_draws(rng,channels,2^d-len(channels)))
            for leaf t = 0..2^d-1:
                wire[q,t] = (labels[t], uniform_int(rng,0,K-1), uniform_int(rng,0,K-1))
            for tree position r = 1..2^d-1: node[q,r] = INIT_NODE()
        store block spec, wires, nodes; available = q IDs with owner q mod G
    available = flattened (q,row,col) indices in channel-major order, owner q mod G
    for each head width N:
        for j = 0..N-1:
            group = j mod G
            pair[j] = two independent draws from available indices owned by group
            node[j] = INIT_NODE()
        store layer; available = j IDs with owner j mod G
    require last head width divisible by J
    assign contiguous equally large ranges of last-layer IDs to classes
    return model with cfg, nodes, wires and assignments

TREE(X,block,q,i,j,mode):
    for t = 0..2^d-1:
        (c,dr,dc) = block.wire[q,t]
        V[2^d+t] = read_with_zero_extension(X,c,i+dr-P,j+dc-P)
    for r = 2^d-1 down to 1:
        V[r] = GATE(block.node[q,r],V[2*r],V[2*r+1],mode)
    return V[1]                          # d,K,P are from this block

POOL_BLOCK(X,block,mode):
    Hc = height(X)+2*P-K+1; Wc = width(X)+2*P-K+1
    require Hc,Wc positive and even      # historical shapes meet this condition
    for q, I = 0..Hc/2-1, Jp = 0..Wc/2-1:
        for t = 0..3:
            roots[t] = TREE(X,block,q,2*I+t//2,2*Jp+t%2,mode)
        if mode == HARD: Y[q,I,Jp] = OR of the four roots
        else:
            w = argmax_first(roots)
            Y[q,I,Jp] = roots[w]; W[q,I,Jp] = w
    return Y, W if soft else empty
~~~

At depth two, let the bottom nodes compute AND and XOR and the root OR. Leaves $(1,1,1,1)$ give $(1,0)$ then 1. At a second placement leaves $(1,0,1,1)$ give $(0,0)$ then 0 under the same three gates. If four roots are $(0.4,0.6,0.6,0.1)$, the soft pool returns 0.6 with winning offset 1. A probabilistic OR would give 0.9136 and would differentiate all four placements. The hard alternatives agree on binary inputs. The published fused implementation needs the winning *placement*, including its row and column; inside its tree both input branches can contribute a gradient. [Sections 3–3.3 and Appendix A.2.1](https://proceedings.neurips.cc/paper_files/paper/2024/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf#page=15)

### Train, select, and evaluate the classifier

Definitions: FORWARD returns class sums and the soft tape needed for derivatives. SUM groups final gate activations, with each vote contributing once even in grouped hardware. T is a positive number of completed updates, E a positive integer validation interval and tau a positive class-score temperature. The teacher option below is a *portable* choice of soft-target cross-entropy. The paper only specifies class-score supervision for CIFAR-10 B/L/G. The input bank and teacher must be supplied to reproduce a specified variant. Here $0\leq\alpha\leq1$ and the teacher temperature is positive. A frozen teacher sees the corresponding training example, in its own documented input representation. The validation set is nonempty. All ties use the first maximizing index.

~~~text
FORWARD(raw,model,mode):
    x = ENCODE(raw,model.cfg.encoder.mode,model.cfg.encoder.bank)
    for cut in model.cfg.extra_thresholds:              # empty in all historical models
        append to x one channel of int_elementwise(raw[0,:,:] > cut)
    tapes = []
    for block in order:
        y,w = POOL_BLOCK(x,block,mode)
        if mode == SOFT: append (x,w,block) to tapes
        x = y
    h = flatten_channel_row_col(x)
    for layer in model.head:
        next = new vector of this layer’s output width
        for node j with pair (left,right):
            next[j] = GATE(layer.node[j],h[left],h[right],mode)
        if mode == SOFT: append (h,layer) to tapes
        h = new vector holding next for this layer
    for class c: sums[c] = sum(h[j] for j assigned to c)
    return named_pair(sums,tapes)

FIT(train,valid,model,settings):
    initialize AdamW moments to zero, best_accuracy = -1
    for step = 1..T:
        take a nonempty training batch
        examples = []; loss = 0
        for each (raw,label) in batch:
            sums,tape = FORWARD(raw,model,SOFT)
            l = sums / tau
            target = one_hot(label)
            if portable_teacher_enabled:
                target = (1-alpha)*target + alpha*softmax(frozen_teacher(raw)/teacher_temperature)
            loss += -dot(target,log_softmax(l)) / size(batch)
            append (tape,sums,target) to examples
        grads = zeros_like(all gate logits)
        for (tape,sums,target) in examples:
            grads += REVERSE_ONE(tape,sums,target,tau,size(batch))
        apply one AdamW step with grads to all gate logits
        if step mod E == 0 or step == T:
            candidate = FREEZE(model)
            correct = sum(argmax_first(FORWARD(x,candidate,HARD).sums)==y for x,y in valid)
            if correct/size(valid) > best_accuracy:
                best_accuracy = correct/size(valid)
                best_hard = copy(candidate); best_soft = copy(model)
    return named_pair(best_hard,best_soft)

PREDICT(raw,hard):
    counts,_ = FORWARD(raw,hard,HARD)
    return named_pair(counts,label=argmax_first(counts))
~~~

For a historical-size fit, build the configuration and run FIT. Send its best_hard to PREDICT or EXPORT. Keep its matching best_soft to initialize the adaptation below. If update 2 wins validation and update 3 loses, both returned snapshots describe update 2, even though the optimizer has reached update 3. They have identical wiring and agree after hardening. The optimizer changes only gate logits. Fixed wires, detector coefficients, class assignments and the teacher get no gradient. Soft evaluation can use the forward path without an optimizer step. The tutorial selects by hard validation accuracy, retaining the earlier checkpoint on ties. The paper reports evaluation intervals and best-validation selection, without resolving every tie or evaluation-mode detail. For a portable AdamW (Adam with decoupled weight decay) implementation, a declared starting configuration is moment coefficients 0.9 and 0.999, bias correction, epsilon 1e-8 after the square root, and the rate/decay from the chosen table row. These internal settings are tutorial choices. To resume training also save the soft logits, moment estimates, scheduler/step, data order, generator state, wires, encoder and best-validation state. A deployed truth table alone loses the alternatives that produced its gradient.

For clarity, a fused backward implementation can use the following derivatives instead of keeping every tree activation. Holding the current parameters fixed until *all* examples and placements have contributed is essential. A late optimizer update belongs after summation, not inside a spatial loop.

Inputs: Each soft node's upstream scalar is r. For that node let p=softmax(z) and define Tuv[op]=TABLE(op,u,v). A gate may receive the same upstream input index twice. Gradients into an earlier activation or parameter vector add wherever identifiers repeat. Padding is a fixed zero. Use the saved block input, winners and the exact forward logits in the replay. The head tape records the inputs for each successive random layer.

~~~text
GATE_BACK(a,b,z,r):
    p = softmax(z)
    h = (1-a)*(1-b)*T00 + (1-a)*b*T01 + a*(1-b)*T10 + a*b*T11
    dz = r * p * (h - dot(p,h))                         # vector, elementwise
    da = r * dot(p,(1-b)*(T10-T00) + b*(T11-T01))
    db = r * dot(p,(1-a)*(T01-T00) + a*(T11-T10))
    return da,db,dz

REVERSE_ONE(tape,sums,target,tau,batch_size):
    gradient = zeros_like(all gate logits)
    dscore = (softmax(sums/tau)-target)/(tau*batch_size)
    dh[j] = dscore[class_of(j)] for every final output j
    for head layer in reverse:
        initialize dh_prev=0 shaped like its saved input h
        for j, (a,b) index pair in that layer:
            u,v,g = GATE_BACK(h[a],h[b],node[j].z,dh[j])
            dh_prev[a] += u; dh_prev[b] += v; gradient[node[j]] += g
        dh = dh_prev
    dy = reshape dh to final pooled block output shape
    for (X,W,block) in reverse block order:
        dx = zeros_like(X)
        for each (q,I,Jp) in dy:
            t = W[q,I,Jp]; i=2*I+t//2; j=2*Jp+t%2
            recompute V at (q,i,j) exactly as in TREE with mode SOFT
            dV = zeros_like(V); dV[1] = dy[q,I,Jp]
            for r = 1..2^d-1:
                n = block.node[q,r]
                u,v,g = GATE_BACK(V[2*r],V[2*r+1],n.z,dV[r])
                dV[2*r] += u; dV[2*r+1] += v; gradient[n] += g
            for each leaf t with wire (c,dr,dc):
                if (i+dr-P,j+dc-P) inside X:
                    dx[c,i+dr-P,j+dc-P] += dV[2^d+t]
        dy = dx
    return gradient
~~~

For final activations $(1,0,1,1)$ in two class groups, counts are $(1,2)$ and the predicted class is index 1. With temperature 2 and target class 0, the two output-logit derivatives before the division by temperature are approximately $(-0.6225,0.6225)$. Each gate in the first group receives $-0.3112$ for a batch of one. If both inputs of one gate point to the same hidden value, that value gets both partial derivatives. A tied max sends the complete upstream derivative to its saved winner under the stated convention. The fusion changes intermediate storage; it must produce the same gradients as the unfused version with the same winner rule.

### Export a discrete circuit

An FPGA implementation can elaborate the hard forward pass as a network of wires, Boolean gates and integer adders. Hardening selects the most likely *operation* at each node, rather than rounding the soft activation after each computation. For example, on a binary input where the highest-probability operation (0.4) returns 0 and two alternatives (0.3 each) return 1, rounding the soft value would change the result. The table ID, both wire indices, padding and flatten order must survive the translation. The same class ordering and tie convention must reach the caller.

Inputs: hard is the selected frozen circuit from FIT (or ADAPT), including any extra threshold planes in FORWARD. Raw input uses the training sensor format. A Boolean wire may be a raw bit, constant, or previous gate. The pseudocode builds the symbolic hard forward pass with the same loops as ENCODE and FORWARD. The detector arithmetic, comparisons, counter widths and offsets must be represented exactly. The adder zero-extends each pair to the required result width. The class counter for n votes has at least ceil(log2(n+1)) bits.

~~~text
EXPORT(hard):
    require stored operation IDs and the selected validation checkpoint’s wiring
    create symbolic input wires for every raw image bit
    emit encoder comparisons and fixed filters as in ENCODE, then extra thresholds as in FORWARD
    follow TREE and POOL_BLOCK coordinates and FORWARD's head pairs:
        for each learned node output at each placement:
            op = its stored hard ID; A,B = its two input wires
            out = 0 if op==0, 1 if op==15, A if op==3, B if op==5
                  else emit a two-input gate with truth table op on (A,B)
        emit each four-root pool as OR(OR(root0,root1),OR(root2,root3))
    for class c:
        partial = []
        for owner group g:
            votes = all final wires assigned to c in g, preserving multiplicity
            append SUM_TREE(votes) to partial                 # local to group
        count[c] = SUM_TREE(partial)                          # only here join groups
    label = lowest index maximizing unsigned count[c]
    retain output cones of all counts and label; discard unreachable gates
    return circuit with named input and output wires

SUM_TREE(items):
    if empty: return unsigned zero
    while length(items)>1:
        replace adjacent pairs by exact zero-extended unsigned sums; carry odd tail unchanged
    return sole item
~~~

With two groups and four consecutive class votes $(1,1,0,1)$, local sums are 1 from indices 0 and 2 and 2 from indices 1 and 3. Only their totals cross group boundaries, giving 3. If two votes for the same class both reduce to a wire $x$, the adder must still see two terms. On input $x=1$, deduplicating the *votes* would turn 2 into 1 even though deduplicating the driver is safe. The above export gives one valid unoptimized arithmetic implementation for the contracted encoder. The 2024 authors' synthesis performs additional simplifications and keeps the full convolutional layout in its published gate counts, including padded-boundary gates. For MNIST-L, Appendix A.3 gives 3,216,128 training-time main-network gates and 697,758 main-network gates after synthesis. Table 3 reports 1.27 million for the complete circuit. The group adder alone asymptotically needs about seven elementary gates per vote in their accounting. [Appendix A.3](https://proceedings.neurips.cc/paper_files/paper/2024/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf#page=16)

## Choose a configuration and interpret the evidence

The CIFAR-10 training split was 45,000 images for fitting and 5,000 for selection every 2,000 steps. For MNIST the split was 50,000 and 10,000, with selection every 5,000 steps. Test scores in the main paper use the hard classifier. The class temperature divides a *sum* of outputs, so doubling the number of votes while retaining the same temperature changes the reachable logits and gradients. The authors suggest scaling temperature initially with the square root of votes per class, with additional adjustment for task confidence and teacher supervision. This is a tuning heuristic. [Appendix A.2, Table 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf#page=15)

| Dataset and model | Width $k$ | Head factor $o$ | Class temperature | AdamW rate / decay | Batch | Hard accuracy / full gate count |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| CIFAR-10 S | 32 | 1 | 20 | 0.02 / 0.002 | 128 | 60.38% / 0.40 M |
| CIFAR-10 M | 256 | 1 | 40 | 0.02 / 0.002 | 128 | 71.01% / 3.08 M |
| CIFAR-10 B | 512 | 2 | 280 | 0.02 / 0.002 | 128 | 80.17% / 16.0 M |
| CIFAR-10 L | 1,024 | 2 | 340 | 0.02 / 0.002 | 128 | 84.99% / 28.9 M |
| CIFAR-10 G | 2,560 in Table 6 | 1 | 450 | 0.02 / 0.001 | 128 | 86.29% / 61.0 M |
| MNIST S | 16 | 2 | 6.5 | 0.01 / 0 | 512 | 98.46% / 147 K |
| MNIST M | 64 | 2 | 28 | 0.01 / 0 | 256 | 99.23% / 566 K |
| MNIST L | 256 | 1 | 35 | 0.01 / 0 | 128 | 99.35% / 1.27 M |

The G width is genuinely ambiguous. Section 3.4 says 2,048. Table 6 says 2,560, and its 80 Ki votes per class follow from $320\times2560/10=81{,}920$. A build based on the table should identify its choice. The paper also leaves the teacher identity, exact target/loss mix, five-bit detector bank, and full training schedule insufficiently specified for exact B/L/G replication. A label-only two-bit build has a much better defined input path. The pinned logic-network training entry point flattens inputs and constructs only randomly connected logic layers. It uses Adam. A separate baseline entry point builds a dense neural network. The convolutional kernels, wiring generator, detector bank and FPGA backend used for the paper were not verified there. [Public training caller](https://github.com/Felix-Petersen/difflogic/blob/469702c01ff0bfac9cdc6a395134252e11a56bd8/experiments/main.py#L119-L182)

**Which changes mattered in the measured configuration?** In CIFAR-10 L, replacing residual initialization by Gaussian initialization reduced accuracy from 84.99% to 76.18%. Removing OR pooling gave 81.45%. Replacing the four depth-three trees by depth-one trees gave 80.98%, and four depth-two trees gave 83.32%. Removing weight decay gave 83.94%, and allowing eight input channels instead of two gave 83.53%. Figure 7 shows both a lower level and large swings for Gaussian initialization over hundreds of epochs. These comparisons support retaining the initialization in that recipe. They do not assign the gain separately to initial derivative size, bias toward cheap pass-through gates, or interaction with stopping time. A paired initialization-strength sweep with common wires, matched update counts and a second comparison at matched wall time can distinguish poor early optimization from a persistently worse accuracy–gate tradeoff. Matching nominal depth alone cannot match synthesized area. [Table 5 and Figures 7–8](https://proceedings.neurips.cc/paper_files/paper/2024/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf#page=9)

**What do the figures add?** Figure 4 tracks three activity rates in the second block. Before training the post-pool mean was about 66.5% and the pre-pool mean about 50%. Over training, the pre-pool curve drops toward 32% while the post-pool and stride-only curves approach the upper 40s. This is evidence for learned compensation in that block, not a formula for four independent bits. Figure 8's heatmaps show more first-input pass-throughs after residual initialization on MNIST. Each heatmap has its own color scale. Figure 10 shows a gap between soft and hard test accuracies early in one CIFAR run. The late accuracies nearly coincide. Measuring how many predictions changed would require paired predictions on individual images. The hard training curve remains much higher than either test curve. Figure 11 averages over five seeds in one MNIST configuration. Its best region is below 5 for that run, and the text reports 13% at $z_3=1.5$. That curve alone cannot select initialization for deeper CIFAR circuits. [Figures 4, 8, 10 and 11](https://proceedings.neurips.cc/paper_files/paper/2024/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf#page=4)

**What did the efficiency comparisons buy?** Table 1 pairs G with the 86.28% Network-in-Network XNOR baseline. Dividing 1,780 M by 61 M gives about 29.2 in the authors’ logical-cost accounting. LogicTreeNet includes input preprocessing and the group adder. The binary neural network comparison uses an asymptotic estimate of about eight gates per binary multiply-accumulate, one XNOR and about seven gates for its share of the population count. This ratio measures estimated logical work at similar accuracy. Physical area requires mapping each design to a device. Models above 88% appear in the same table with more gates. B's FPGA interval of 24 ns corresponds to roughly 41.7 million images/s. The 45.6 microseconds per CIFAR-10 image in Table 2 is the reciprocal of FINN CNV-max's throughput (21.9 thousand images/s at 80.1%). On its ZC706 board FINN separately measured 283 microseconds of single-image latency. MNIST S reached 98.46% with 147 K gates and 4 ns per image. Table 3 compares it on the same XC7Z045 chip with 98.40%, 5.28 M gates in the 2024 accounting and 641 ns per image. Table 3 labels the baseline “FINN CNV,” but FINN's original MNIST configuration was the large fully connected LFC-max. Its 1.561 million images/s yields the 641 ns interval, while its measured latency was 2.44 microseconds. The intervals support throughput comparisons. LogicTreeNet’s host latency, energy and G-model timing require separate measurements. Table 4's MNIST S individuals give $98.21\%\pm0.31\%$ before model selection. The selected 98.46% is a different statistic. Small fixed random circuits deserve multiple wiring seeds. [FINN, Section 5.1 and Tables 3–4](https://phwl.org/assets/papers/bnn_fpga17.pdf#page=8) · [Tables 1–4](https://proceedings.neurips.cc/paper_files/paper/2024/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf#page=8)

For one depth-three pooled output, the unfused soft forward reads up to 32 leaf values and evaluates four copies of a seven-node tree. A fused operation can hold intermediate values in registers and write only the pooled response and winner. Backward recomputes one seven-node tree, then differentiates it and accumulates into shared parameters. Parameters, optimizer moments and block-boundary inputs still occupy memory. The authors report savings of 68% in memory accesses and 90% in memory footprint on average, and a typical L epoch of 30 seconds on one RTX 4090. Their “up to 200 times” comparison is per-gate layer speed against the earlier random implementation. Depth-three fused kernels were usually compute-bound in their measurements. Their limited depth-four exploration encountered more than tenfold expense when fused due to register pressure. A portable interpreter or a different device has a different cost profile. [Sections 3.3, A.2.1–A.2.2](https://proceedings.neurips.cc/paper_files/paper/2024/file/db988b089d8d97d0f159c15ed0be6a71-Paper-Conference.pdf#page=15)

## Adapt an existing circuit to finer intensity information

Consider a grayscale inspection camera whose deployed classifier sees one threshold per pixel. Subtle defects fall on the same side of that threshold. Training cannot recover intensity discarded before the first gate. If the raw sensor values and task labels still exist, an additional binary threshold can distinguish some such samples. Begin with a matched soft checkpoint and its original wiring. Preserve the old cutoff, channel numbering, network widths, temperature and class ordering. The proposal below replaces selected *second-input leaf wires* with a second threshold reading the same pixel. It requires original logits for training. A hard-only circuit cannot reconstruct the old soft model or its AdamW moments.

Inputs: old_soft is FIT's selected soft checkpoint for mode ONE with no additional threshold channels. The candidate cutoff is an integer strictly between 127 and 255 for examining structure in brighter pixels (or between 0 and 127 if dark pixels are the target). The sensor can supply the original bytes. One simple selection rule uses only the fitting set: select a cutoff that most often distinguishes paired pixels from different classes known to require comparison at the same registered location. Both pixels must occupy the old threshold bin of interest. Pairs may come from training annotations or a fixed list of aligned examples. This procedure requires different classes, alignment and informative pixels. For data without such pairs, supply a prespecified sensor cutoff and evaluate it under the same budget. The first-stage heap IDs and mapping to right-leaf slots are those of TREE. R and T are positive integer update counts with R<T. E, class temperature and loss refer to FIT. The new channel has index 1. On equal validation accuracy, retain the earlier checkpoint.

~~~text
SELECT_CUTOFF(pairs,allowed_cutoffs):
    require nonempty pairs and allowed_cutoffs
    for cut in increasing allowed_cutoffs:
        score[cut] = sum((a>cut)!=(b>cut) for paired raw bytes a,b)
    return first cutoff maximizing score if max(score)>0 else NO_SPLIT

ADAPT(old_soft,cut,train,valid,R,T,E):
    if cut == NO_SPLIT: return NO_CANDIDATE
    old_hard = FREEZE(old_soft)
    S = every first-block bottom node (q,r) such that old_hard[q,r].op==3
        and its right leaf reads channel 0
    if S empty: return NO_CANDIDATE
    model = copy(old_soft); append cut to model.cfg.extra_thresholds
    # For both inputs the padding bit is zero outside the image.
    for (q,r) in S:
        t = 2*r+1-2^d
        save old wire (0,dr,dc) from first_block.wire[q,t]
        mark this slot with alternative wire (new_channel,dr,dc)
    initialize candidate AdamW moments and update counter to zero
    best_accuracy = -1
    for update s = 1..T:
        alpha_s = min(1,(s-1)/max(1,R))                 # require 1 <= R < T
        for each selected slot inside TREE, at its normal placement:
            V[2^d+t] = (1-alpha_s)*old_bit + alpha_s*new_bit
        use the soft FORWARD, loss, reverse pass and one AdamW update from FIT
        # REVERSE_ONE replays TREE with the same alpha_s; encoder has no parameters.
        if s >= R+1 and (s mod E == 0 or s == T):
            hard = FREEZE(model); replace each marked wire by its new binary wire
            remove interpolation marks from hard
            score = sum(int(PREDICT(x,hard).label==y) for x,y in valid) / size(valid)
            if score > best_accuracy: best_accuracy=score; best=copy(hard)
    return best

cut = SELECT_CUTOFF(training_pairs,allowed_cutoffs) if using aligned pairs else prespecified_cut
hard_adapted = ADAPT(old_soft,cut,train,valid,R,T,E)
if hard_adapted != NO_CANDIDATE:
    return PREDICT(new_image,hard_adapted), EXPORT(hard_adapted)
~~~

At the first forward pass $\alpha=0$, so every old soft activation and the entire output agree exactly. All logits remain trainable. Their first task gradients match the old graph's gradients on the same batch, including any zero gradients. Resetting moments for *both* runs makes their first optimizer steps comparable. The new input has no weights or optimizer state. On a later step with $(\mathrm{old},\mathrm{new})=(1,0)$ and $\alpha=1/4$, the second input becomes $0.75$. Truth tables that use that input then distinguish this example; gate-specific derivatives can move probability away from the projection. For the matched control, start FIT from a separate copy of old_soft with the same zero moments, rate, batch sequence and update count, then compare hard scores at the same eligible validation steps as the adapted model. The saved gate was exactly independent of the second wire in its original **hard** circuit even if its original **soft** distribution used it. At $\alpha=1$ the interpolator can be deleted exactly for that final graph. Changing a gate's later learned choice can change predictions, which is the purpose of fitting. The hard integer selector never needs the interpolator or two evaluations per leaf. For a pixel outside the field both candidates return the same zero.

**Separate the three comparisons.** First compare old and converted outputs at $\alpha=0$ in soft mode, and the old hard classifier with the rewired copy before any updates. For the latter, ID 3 makes the output independent of the second wire for every binary image. Next compare additional training of the old circuit with this adaptation at the same optimizer settings, split, batch order and number of updates. Last, give each alternative the same time for retuning; the extra input reader and validation/export costs count. Record hard accuracy, errors on the previously indistinguishable cases, synthesized gates including the threshold, and board timing. Finding more defects can still fail the task if the extra false alarms exceed the operating limit.

A concrete pilot, conditional on a working small MNIST-style one-bit baseline, is 20,000 complete updates per arm at the baseline batch size and class temperature, with a 2,000-update input ramp and hard validation every 5,000 updates. Use the checkpoint's learning rate and decay for the matched continued-training comparison; retain its schedule if known. Without a continuation schedule, compare a constant pilot rate in both arms. For equal-budget retuning, compare peak rates of one quarter and one times the old rate, a linear warmup over the first 5% of updates and linear decay through the remaining updates. Use one parameter group for all gate logits in both arms. These lengths and rates are engineering starting points. If the hard gap grows while the soft loss improves, compare hardening interventions before extending the ramp. If both arms are still improving at the cutoff, equal-time learning curves and repeated wiring seeds are more informative than a single endpoint. If the new threshold fails to distinguish cases on the held-out camera, changing optimization cannot restore that information. The ramp adds one extra first-layer read and a few floating operations per selected leaf use in training. The deployed circuit needs the extra comparator, its fanout, and its routing.

A second, distinct failure occurs when soft accuracy looks good but the hard circuit loses predictions. Yousefi et al. (2025) studied noisy gate selection and a straight-through derivative in randomly wired logic networks. Their paper explicitly treats transfer to the convolutional version as a possibility. For a controlled trial keep the same filter wiring, pooling, encoder and checkpoint. Change only the gate-selection step below; compare a soft continuation at the same wall-clock budget and evaluate both without noise. This intervention cannot repair information lost in the encoder. [Mind the Gap, Sections 3–5](https://proceedings.nips.cc/paper_files/paper/2025/file/b144c7c9d0c0e050a0d83b7b8c8734e8-Paper-Conference.pdf#page=5)

Definitions: This optional trial replaces the soft GATE in FIT. Temperature gamma>0 controls the gate selector; tau still scales class sums. StopGradient keeps its argument's forward value but returns zero derivative. Choose fresh random draws per node per update, reuse them across the batch, all placements and backward replay, then discard them after the optimizer step. This sharing convention is a proposed extension to convolution. The vector h comprises the 16 bilinear values in GATE.

~~~text
for each distinct node n at start of update:
    for op = 0..15:
        U = uniform_open_interval(0,1)
        perturbed[n,op] = n.z[op] - log(-log(U))
    prob[n] = softmax(perturbed[n]/gamma)
    one[n] = one_hot(argmax_first(perturbed[n]))
    weight[n] = prob[n] + StopGradient(one[n]-prob[n])
for every call to GATE during this update:
    return dot(weight[n],h)
in REVERSE_ONE, replace GATE_BACK for this update at every hard-sampled node:
    dz = r*prob[n]*(h-dot(prob[n],h))/gamma
    da = r*dot(one[n],(1-b)*(T10-T00) + b*(T11-T01))
    db = r*dot(one[n],(1-a)*(T01-T00) + a*(T11-T10))
    accumulate da,db,dz as in REVERSE_ONE, keeping the exact shared draws
sum REVERSE_ONE contributions as in FIT and apply one AdamW step
for validation/export: use FREEZE with unperturbed n.z, then PREDICT
~~~

Here the input derivative follows the selected truth function, while each logit differentiates through the noisy softmax. At initialization the deterministic deployed operator can stay identical while the sampled training predictions differ immediately. Use the previous logits as-is, start candidate and control with the same optimizer-state policy, and first test a gate temperature of 1 as a trial. Start at the existing learning schedule. Tune the peak rate and gate temperature on validation under the same budget if gradient variability or the hard gap changes materially. Training adds 16 random draws and a selector vector per distinct gate per update. Separate storage of the draws, or exact replay of the same random draws, is necessary for fused recomputation. Hard inference cost is unchanged for a fixed topology before simplification; the final synthesized count can change if different operators win. Reject the trial when deterministic hard validation and total cost fail to improve over the paired control. Removing a gap by making both soft and hard accuracy worse gives no benefit.

## Where transfer breaks

A multiclass sensor task with local motifs, stable binary features and a fixed output alphabet can reuse this architecture. Transferring weights also requires the old bit meanings, channel order, leaf offsets and class mapping to agree. A pretrained real-valued convolution kernel has weighted sums and learned channel mixing. There is no general one-to-one conversion from those weights to the truth tables of a fixed sparse tree. Distillation from its output scores is an alternative source of supervision if the input still retains the necessary information.

For localization, two images can produce the same per-class vote count while an object moves to a different position. The published argmax then returns exactly the same output although the required coordinates differ. A spatial output head, coordinate labels and a different objective would be needed. A new head trained on binary maps would be a new system. Neither an FPGA throughput number for classification nor the trainability of a depth-three filter establishes localization accuracy.

For use on hardware, gate count is an indicator of work. Local memory limits, wire congestion, logic-table packing, pipeline depth and the sensor link can dominate. Decide first whether the bottleneck is real-valued training, loss after gate selection, or movement of input bits on the target board. The corresponding comparisons are fused versus unfused updates, soft versus hard validation on the *same* examples, and measured time per image at the actual input width. Each answers a different engineering question.

Source versions, figures and implementation checks
