# E(n) Equivariant Graph Networks: Geometry, Updates, and Transfer

## Conclusion and scope

An E(n) Equivariant Graph Neural Network (EGNN) couples scalar message passing to a coordinate update whose directions are relative displacements and whose coefficients are learned invariant scalars. This gives a simple way to predict positions while respecting translations, rotations, reflections and node relabeling. The symmetry follows from the complete computation, including inputs, neighbors and outputs. It does not imply energy conservation, stable physical simulation, recognition of handedness, or complete geometric expressiveness.

The supplied sixteen-page paper is Satorras, Hoogeboom and Welling, *E(n) Equivariant Graph Neural Networks*, arXiv:2102.09844v3, 16 February 2022, including Appendices A–E. Its publication year is 2021. [P1](https://arxiv.org/abs/2102.09844v3), [publication record](https://proceedings.mlr.press/v139/satorras21a.html). The three demonstrated applications use different paths: coordinate prediction with a fixed input velocity, graph reconstruction from random latent coordinates, and molecular scalar prediction with coordinates held fixed. The last experiment does not establish a benefit from moving coordinates.

This report supplies original, framework-neutral pseudocode, explicit teaching conventions, and concrete but untested adaptations. The official code was inspected at commit e9ca6c0c3e1d30a7598efbd66034121b4af8dccc, dated 2 January 2022. Its experiment implementations, later clean example, paper equations and the tutorial are distinguished below. No model, training program or benchmark was executed.

## 1. Coverage and construction

| Component | Engineering question answered |
| --- | --- |
| Scalar messages, relative displacement and simultaneous updates | How do interactions change geometry without treating coordinate components as unrelated features? |
| Fixed input velocity | How does forecasting use observed motion, and what does its output represent? |
| Learned edge gates and fixed-coordinate readout | How is the invariant molecular variant constructed? |
| Random-coordinate encoder and distance decoder | How can symmetric featureless graphs be reconstructed without learned node identifiers? |
| Initialization, training, selection and state | What can learn at the first update, and what is returned after training or failure? |
| Depth, width, sparsity, scale and output changes | Which modifications preserve symmetry, functions or neither, and what training changes follow? |
| Denoising, conservative forces and chirality-sensitive features | How can the mechanism be adapted, with explicit costs and limits? |

Exact historical datasets, winning checkpoints and dependency behavior are not reconstructed. Every comparator's full implementation is outside scope. Graph reconstruction is not an unconditional graph generator, and a fixed-horizon position predictor is not a physical time integrator.

The message passing framework already supplied shared edge operations, neighbor aggregation and node updates; the [maintained MPNN report](mpnn-2017-neural-message-passing.md) provides that foundation. Radial equivariant fields already formed weighted sums of relative displacements: Köhler et al.'s Eq. 1 uses distance- and time-dependent coefficients in an equivariant flow. EGNN adds learned node-state interactions to such coefficients and updates scalar states alongside coordinates. The flow's likelihood and invertibility conditions are not inherited merely by using a radial update. [R1, §5, Eq. 1](https://proceedings.mlr.press/v119/kohler20a/kohler20a.pdf)

Distance-based invariant molecular models also predate EGNN. P1's Table 1 contrasts them with vector/tensor representations and the two coupled EGNN paths. A generic message passing framework is not inherently rotation-sensitive: that depends on its inputs and operations. Avoiding spherical harmonics does not prove all alternatives slower or unnecessary. The contribution is the combination, its task instantiations and evidence.

## 2. What the diagrams and evidence establish

All supplied pages were read; figures and consequential equation/table pages were inspected as images.

| Locator in supplied PDF | Reading and consequence |
| --- | --- |
| Figure 1, p. 1 | Transform-then-network and network-then-transform agree. Scalar bars stay attached to the same objects; spatial arrows rotate. This commuting diagram is not a full layer specification. |
| Equations 3–8, pp. 2–3; Table 1, p. 4 | Edge features feed both node sums and displacement coefficients. Mean coordinate aggregation differs from sum feature aggregation. |
| Table 2 and Figure 2, p. 5 | Five-particle endpoint prediction. The sample-count axis is logarithmic; error is mean squared error, without displayed uncertainty bands. Forward timing excludes training. |
| Figure 3, p. 6 | Identical structural embeddings collapse the cycle graph; random inputs break symmetry. Decoding retains node correspondence. |
| Figure 5, p. 7 | The left table evaluates held-out reconstruction; the right plot deliberately overfits one hundred graphs while varying edge probability. |
| Table 3, p. 8 | Targets have different units; DimeNet++ uses different splits. The adjacent text explicitly removes coordinate updates. |
| Appendices C–D, pp. 12–15 | Perceptron order, residuals and recipes. Table 4 headers/text use latent dimensions four, six and eight; its caption's two, four and eight is inconsistent. |
| Appendix E, p. 16 | Complete aligned pairwise distances identify geometry up to orthogonal transformation and translation. Finite aggregation need not retain that information. |

For three thousand training trajectories, P1 reports position mean squared error $0.0071$ for EGNN versus $0.0104$ for the radial field and $0.0107$ for the ordinary graph network. All are four layers; these three use width $64$. Learning rates were selected separately; tensor methods also received different feature/type searches and activations. EGNN's reported forward time is $0.0062$ seconds for one hundred samples on a GTX 1080 Ti, versus $0.0039$ for the radial field and $0.0032$ for the ordinary graph network. This supports a useful accuracy/cost tradeoff in that setup, not universal superiority or speed. [P1, §5.1, Table 2, Appendix C.1]

Symmetry restricts what training must learn; scalar state supplies richer conditioning than a distance-only radial field. These mechanisms plausibly explain parts of the sample-efficiency pattern. Capacity, nonlinearities, optimization and implementations remain competing explanations. A discriminating study would match scalar networks with and without the equivariant coordinate path, compare unchanged recipes and equal tuning budgets, and include rotation augmentation as a control. This report does not claim that study occurred.

Graph autoencoding reports $0.06\%$ and $0.11\%$ wrong potential edges on the two graph families. Noise-GNN also improves strongly over identical input features. Thus geometric equivariance alone cannot explain the gain; symmetry-breaking inputs and decoder constraints matter. At latent dimension four, EGNN is worse than the ordinary graph network on Community Small. [P1, §§5.2, D.1]

Later analysis narrows the distance argument. Joshi et al. distinguish local invariant aggregation from geometric information propagated through equivariant states; their fully connected equivalence result assumes sufficiently powerful neighborhood functions. It does not certify a finite EGNN. This matters when replacing a complete graph by local neighborhoods. [R2, §§4.2–4.3, Propositions 9–11](https://arxiv.org/html/2301.09308v3#S4.SS2)

PaiNN offers persistent scalar and vector channels, rather than moving the physical coordinate carrier. Its approximately parameter-matched aspirin ablations favor vector propagation and vector interactions under their energy/force setting. These results motivate checking lost directional information in local adaptations; they do not causally explain EGNN's original scores. [R3, §§3.3, 4.1, 5.3.1](https://proceedings.mlr.press/v139/schutt21a/schutt21a.pdf)

## 3. Implement the defining layer

### 3.1 Inputs and symmetry

For one graph use $M$ valid nodes, spatial dimension $n$, scalar features $h_i\in\mathbb R^d$, coordinates $x_i\in\mathbb R^n$, and invariant edge attributes $a_{ij}$. Scalar features may have many channels: each channel stays unchanged by spatial rotation. Atom type, speed and distances qualify; raw position components do not.

A spatial transform is $x_i'=Qx_i+t$, with $Q^\top Q=I$, including reflections. Velocity transforms as $v_i'=Qv_i$ without translation. Scalar outputs stay fixed; position outputs transform with both $Q$ and $t$. Node relabeling must move features, edges, coordinates, targets and random draws together.

Do not feed raw coordinate/velocity components or an untransformed world direction into a scalar perceptron and retain this guarantee. Gravity, boundaries and chiral labels may require a smaller symmetry group or additional jointly transformed inputs. Orthogonal equivariance is not coordinate-scale invariance.

The base construction uses every directed pair $(i,j)$ with $j\ne i$, where $i$ is receiver. Store each direction once. Packed batches require endpoints in the same graph. Remove padding and self-pairs before distance/message computation, especially if padded coordinates are nonfinite. Empty graphs are invalid. A singleton has zero neighbor-message sum and zero interaction displacement. Its node network can still change features, and its input-velocity path can still move it.

### 3.2 Networks and synchronous updates

Write $s(z)=z\,\operatorname{sigmoid}(z)$ for Swish on scalar channels. Concatenation preserves receiver/sender order. Parameters are independent across layers and shared across equivalent nodes/edges within a layer:

$$
\begin{aligned}
r_{ij}&=x_i-x_j,\quad \rho_{ij}=r_{ij}^{\top}r_{ij},\\
m_{ij}&=s\!\left(W_{e2}s(W_{e1}[h_i;h_j;\rho_{ij};a_{ij}]+b_{e1})+b_{e2}\right),\\
q_{ij}&=w_x^\top s(W_xm_{ij}+b_x),\\
u_i&=\frac{1}{M-1}\sum_{j\ne i}r_{ij}q_{ij},\quad
\bar m_i=\sum_{j\ne i}m_{ij},\\
h_i^+&=h_i+W_{h2}s(W_{h1}[h_i;\bar m_i]+b_{h1})+b_{h2},\\
x_i^+&=x_i+u_i .
\end{aligned}
$$

For a singleton replace the undefined division by a zero increment. Edge hidden and message widths are $d$. With $d_a$ attribute channels, $W_{e1}$ has shape $[d,2d+1+d_a]$; $w_x$ has length $d$; the node maps have widths $2d\to d\to d$. A first layer that changes feature width omits its residual and adjusts input widths.

Compute distances from incoming coordinates. Every node reads the same old states; write new arrays after all messages are computed. No coordinate or hidden-state detachment occurs between layers.

~~~text
function layer(h, x, pairs, attributes, mode, input_velocity=None):
    old_h, old_x = h, x
    scalar_sum = zeros_for_each_valid_node(message_width)
    vector_sum = zeros_for_each_valid_node(spatial_dimension)
    degree = zeros_for_each_valid_node()
    for (receiver i, sender j) in pairs:
        require i != j and graph_id[i] == graph_id[j]
        r = old_x[i] - old_x[j]
        rho = dot(r, r)
        m = edge_two_layer_network(concat(old_h[i], old_h[j], rho,
                                          attributes[i,j]))
        scalar_message = m
        if mode == fixed_coordinate_with_gates:
            gate = sigmoid(dot(w_gate, m) + b_gate)
            scalar_message = gate * m
        scalar_sum[i] += scalar_message
        if mode != fixed_coordinate_with_gates:
            q = dot(w_coord, swish(W_coord @ m + b_coord))
            vector_sum[i] += r * q
            degree[i] += 1
    for each valid node i:
        h_new[i] = node_network(concat(old_h[i], scalar_sum[i]))
        if this_layer_has_feature_residual: h_new[i] += old_h[i]
        if mode == fixed_coordinate_with_gates:
            x_new[i] = old_x[i]
        else:
            displacement = vector_sum[i] / max(degree[i], 1)
            if mode == fixed_input_velocity:
                multiplier = velocity_two_layer_network(old_h[i])
                displacement += multiplier * input_velocity[i]
            x_new[i] = old_x[i] + displacement
    require all computed messages, states and outputs are finite
    return h_new, x_new
~~~

The named networks refer to the exact affine/nonlinearity sequences above. The velocity network maps $d\to d\to1$ with Swish between affine maps. Gates are independent directed-edge sigmoids, not a softmax. The tutorial gates only the fixed-coordinate variant needed here. The release's general layer gates messages before its coordinate network too; enabling that combination defines a different coordinate path.

Because $\rho_{ij}$ is invariant, the scalar coefficients are invariant. Relative displacement transforms as $Qr_{ij}$, its weighted sum as $Qu_i$, and the residual output as $Qx_i^++t$. The same induction preserves scalar invariance and permutation consistency. [P1, §§3–3.3, Appendices A–C]

### 3.3 Initialization, gradients and boundary traces

The tutorial initializes affine weights independently with Xavier uniform bounds $\pm\sqrt{6/(f_{\mathrm{in}}+f_{\mathrm{out}})}$ and zero biases. Multiply coordinate output weights by $10^{-3}$, matching the release's small-gain initialization; use no coordinate exit bias. This starts the base coordinate path near identity but does not make the whole network an identity. Velocity multipliers and scalar residuals are generally nonzero. Exact historical defaults for every other affine layer are not claimed.

For incoming coordinate gradient $g_i$, a coefficient receives a contribution $g_i^\top r_{ij}/(M-1)$, plus downstream paths through later layers. Its output weights can learn immediately when geometry and task gradients supply a nonzero signal. Earlier coordinate-network weights receive gradients scaled by the small exits; they are small, not identically blocked. Scalar networks learn through consumed node updates and later coefficients. If exits are exactly zero, the exit can learn first while its hidden network initially receives no gradient through that path. Zeroing the hidden network as well can remove the signal on which the exit must learn.

When the only output is $x^L$, the final layer computes that coordinate output from $h^{L-1}$ and $x^{L-1}$; its outgoing $h^L$ has no consumer. The final node-update network then receives no task gradient and can be omitted. Its edge network still learns through the coordinate coefficient. Apply this distinction to particle prediction, graph autoencoding and the denoiser. A scalar readout, such as the molecular head, does consume $h^L$. Exclude genuinely unused parameters from optimization; weight decay alone does not make an unused path useful.

With two one-dimensional nodes $x_1=0$, $x_2=2$, equal coefficients $0.25$ and no velocity, displacements are $-0.5$ and $0.5$: outputs are $-0.5$ and $2.5$. Positive coefficients push apart under this sign convention. Translating inputs by five gives $4.5$ and $7.5$; reflection reflects the outputs. This is an analytical trace, not a program result.

Equivariance does not force equal opposite effects. Coefficients $q_{12}=0.25$ and $q_{21}=0.5$ yield outputs $-0.5$ and $3$, shifting the mean from $1$ to $1.25$. Momentum conservation does not follow.

Coordinate-wise clipping also breaks equivariance. Clip $(2,0)$ at component magnitude one to obtain $(1,0)$. Rotating the original by forty-five degrees and then clipping yields a vector of norm $\sqrt2$, not one. The experiment code contains such a clip and comments that it was not activated; that is not a verified runtime measurement here. The tutorial rejects nonfinite updates. An optional cap $u\min(1,c/\lVert u\rVert)$ for scalar $c>0$, with zero unchanged, preserves rotation behavior but changes the function and needs separate assessment.

## 4. Three complete task paths

### 4.1 Fixed-horizon particle positions

Input an observed frame of positions, velocities and charges with aligned particle identities. Record the horizon. The paper generates longer trajectories and uses simulation steps three thousand to four thousand; release frame indices depend on storage frequency. A stored index is not a physical time unit.

Set $x^0$ to observed positions, $h_i^0=W_{\mathrm{in}}\lVert v_i^{\mathrm{init}}\rVert+b_{\mathrm{in}}$, and $a_{ij}=c_ic_j$. Apply four width-$64$ velocity-mode layers for the published-size model:

$$
\Delta x_i^\ell=\phi_v^\ell(h_i^\ell)v_i^{\mathrm{init}}+
\frac{1}{M-1}\sum_{j\ne i}(x_i^\ell-x_j^\ell)\phi_x^\ell(m_{ij}^\ell).
$$

~~~text
v0 = observed_velocities; x = observed_positions; h = input_affine(norm(v0,axis=coordinate))
for each valid within-graph ordered pair i!=j: attribute[i,j] = charge[i]*charge[j]
for p in four independent velocity layers: h,x = p.layer(h,x,pairs,attribute,fixed_input_velocity,v0)
loss = mean_graph(mean_atom_and_coordinate((x - aligned_future_position)^2))
return x,loss
~~~

Each layer receives the same observed velocity, not the previous layer's displacement. Layer number is internal depth, not elapsed time. The intermediate quantity called velocity need not have calibrated velocity units. Return $x^L$ as future positions in the input frame; there is no extra coordinate head or multiplication by horizon.

For graph $b$, minimize $\ell_b=(M_bn)^{-1}\sum_i\lVert x_i^L-y_i\rVert^2$ and average over graphs. Differentiate through every coordinate layer and velocity multiplier and through the scalar updates consumed by later layers. The final unused node update can be omitted as explained in §3.3; observed inputs and targets are fixed data. The release also supplies initial squared distance as a persistent edge attribute. The primary tutorial follows the paper's charge-only attribute; adding the initial distance widens the edge input and is a named variant. [P1, §5.1, Appendix C.1; C1, main_nbody.py and EGNN_vel]

Return positions, particle identifiers, units/frame and horizon. Do not roll this predictor forward repeatedly without a valid next velocity; position-only labels do not supply one.

### 4.2 Featureless graph autoencoding

Input symmetric binary adjacency $A$ with zero diagonal and an explicit node list, including isolates. Coordinates are latent variables. Use every off-diagonal pair with $A_{ij}$ as an attribute even when zero. Restricting messages to present edges removes the global context used here.

At every training presentation sample independent $\epsilon_i\sim\mathcal N(0,I_n)$, with principal latent dimension $n=8$, and set $x_i^0=\epsilon_i$, $h_i^0=1$. The first layer maps one channel to width $64$ without a feature residual; the next three use width-$64$ residual updates. Coordinates follow the base layer. Decode $z=x^L$ by

$$
\ell_{ij}=\beta-\alpha\lVert z_i-z_j\rVert^2,\qquad
p_{ij}=\operatorname{sigmoid}(\ell_{ij}).
$$

Learned scalars $\alpha,\beta$ start at $0.1,1$ in this tutorial, reexpressing the release's sign convention. They are unconstrained; enforcing positive $\alpha$ is a further change. P1 Eq. 9 puts equivalent opposite signs inside its exponential. Set diagonal outputs to zero and exclude their loss.

~~~text
function reconstruct_graph(A, node_ids, epsilon):
    require symmetric binary A with a zero diagonal
    h = ones(number_of_nodes, 1)
    x = epsilon aligned with node_ids
    pairs = all ordered distinct node pairs
    for each of four independent layers:
        h, x = layer(h, x, pairs, attributes=A, mode=base)
    loss = 0
    for each unordered pair i < j:
        logit = beta - alpha * squared_distance(x[i], x[j])
        loss += 2 * (softplus(logit) - A[i,j] * logit)
        P[i,j] = P[j,i] = sigmoid(logit)
        predicted_A[i,j] = predicted_A[j,i] = (logit >= 0)
    set diagonals of P and predicted_A to zero
    return loss, x, P, predicted_A
~~~

The factor two matches a directed off-diagonal sum. Use stable softplus and average these graph losses across the batch without dividing each by pair count. Larger graphs then receive more pair weight. A per-graph mean changes the objective and rate scale. Paper/release use batch one and summed binary cross entropy. A singleton returns its seeded coordinate and zero adjacency/probability matrices, with zero reconstruction loss and no learning signal. Keep its zero contribution in a mixed batch's declared graph mean; an all-singleton batch consumes an attempt but performs no optimizer, weight-decay or scheduler update. Reject a training set with no supervised pairs.

Conditional equivariance requires relabeling the same noise with its node. Resampling after permutation gives an equal output distribution, not sample-wise equality. Validate with a recorded bank of fixed noise arrays indexed by graph/node identifiers; average per-draw graph losses, not logits, for selection. Bank size is a declared evaluation choice. Basic deployment returns one seeded encoding with its node order and decoder state. Do not average unaligned latent encodings. Pair probabilities can be averaged for an explicitly chosen, proportionally more expensive ensemble.

For a four-cycle with identical scalar inputs and coordinates, nodes receive the same aggregate and every displacement is zero; all pairs decode identically. Independent coordinates remove that obstruction but do not guarantee optimization or sufficient dimension. Exposing $A$ to reconstruct $A$ is not missing-edge prediction.

The release shrinks coordinates toward the origin after each layer and uses cosine decay, unlike the paper's base update and fixed-rate description. Shrinkage scales an input translation across layers rather than preserving it exactly, although final pair distances remain translation-invariant in this respect. The tutorial omits shrinkage. Appendix C.2's assertion that NetworkX discards isolates is unsupported by the inspected generator/conversion path and current generator contract; preserve the node list. Historical stored graphs were not verified. [C1, models/ae.py, main_ae.py, graph.py; R5](https://networkx.org/documentation/stable/reference/generated/networkx.generators.random_graphs.gnp_random_graph.html)

### 4.3 Molecular scalar properties

Input atom identities, coordinates, a target definition, units and split identifiers. Retain explicit hydrogen atoms for the QM9 setting. Train one model per property. Keep coordinates fixed through seven width-$128$ layers with independent sigmoid edge gates. All valid distinct atom pairs participate.

P1 describes atom-type features. A concrete release-compatible choice has fifteen scalar channels: five type one-hot channels multiplied by powers zero, one and two of $Z_i/Z_{\max}$, where $Z_i$ is nuclear charge and $Z_{\max}$ the recorded charge scale. Map them affinely to width $128$. Do not silently substitute a bond-only graph. The optional repeated node attributes are disabled by the main script's default and omitted here.

Apply a node-wise affine–Swish–affine head, sum valid atom outputs, then another affine–Swish–affine head to one normalized scalar; hidden widths are $128$. Mask before pooling: biases otherwise give padded nodes a contribution. Appendix C.3 says “averaged” once, but its displayed operation, §5.3 and the code use sum pooling.

Define targets before normalization. For an atomization residual subtract a specified per-atom reference contribution $b(G)$; for a direct property use $b(G)=0$. Fit training-only mean $\mu$ and mean absolute deviation $s_y$ of $y-b(G)$, requiring $s_y>0$. Minimize graph-mean absolute error against $(y-b(G)-\mu)/s_y$. Return

$$
\hat y=b(G)+\mu+s_y\hat y_{\mathrm{norm}}.
$$

~~~text
residual_train = [y[g]-reference(g) for g in training_graphs]
mu=mean(residual_train); s=mean(abs(residual_train-mu)); require s>0
f[i]=concat(onehot(species[i])*(Z[i]/Zmax)^p for p in [0,1,2])
h=input_affine(f); x=coordinates
for layer in seven independent layers: h,x=layer(h,x,valid_pairs,edge_attributes,fixed_coordinate_with_gates)
v=node_linear2(swish(node_linear1(h)))
pooled[g]=sum(v[i] for valid i in graph g)
pred=graph_linear2(swish(graph_linear1(pooled)))
loss=mean_graph(abs(pred-(y-reference-mu)/s))
return reference+mu+s*pred,loss
~~~

The release enables thermochemical subtraction in its inherited loader and applies target-specific unit conversions. Exact reference values and processed artifacts were not authenticated; an input manifest must supply them before claiming reproduction. Do not mix residual and total-energy labels, fit statistics on validation/test, or compare eV errors directly with a meV table.

A nonlinear graph head after sum pooling is not guaranteed extensive: its result for two separated molecules need not equal the sum of their results. This scalar model supplies neither vector dipoles nor forces. Those need a different output contract and, for forces, coordinate derivatives.

## 5. Train, select and return a model

The following policies complete the tutorial, not the historical environment. Paper/release starts for original-size settings are:

| Path | Recipe and boundary |
| --- | --- |
| Particle prediction | Four layers, width $64$, batch $100$, ten thousand epochs; constant learning rate selected per model. The release's EGNN command uses $5\times10^{-4}$ and script weight decay $10^{-12}$. |
| Graph reconstruction | Four layers, width $64$, latent dimension $8$, batch one, one hundred epochs, learning rate $10^{-4}$, weight decay $10^{-16}$; select by validation binary cross entropy. Released cosine decay is a distinct variant. |
| Molecular property | Seven layers, width $128$, batch $96$, one thousand epochs, cosine decay, peak $5\times10^{-4}$ except $10^{-3}$ for orbital energies/gap; weight decay $10^{-16}$. |

These are conditional historical starts, not universal durations. The tutorial uses Adam with $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$ and coupled weight decay added to gradients. Record them; another optimizer's decay need not be equivalent.

Schedule by successful optimizer updates. Fix total budget $T$ from dataset, batches and duration. Constant rates remain constant; cosine uses $\eta_t=\frac{\eta_{\mathrm{peak}}}{2}[1+\cos(\pi t/T)]$ for $0\le t<T$. If warmup is introduced, record length $W$, increase linearly over those updates, then decay over the remaining budget. Validation never advances the clock. This corrects the released QM9 script, which advances its scheduler on training, validation and test calls.

~~~text
initialize model, Adam moments, successful_update = 0, best = None
record variant, units, normalization, splits, pair policy and noise policy
for each training batch until the declared update/attempt budget:
    save recoverable pre-update state, including randomness and data cursor
    clear gradients
    prepare valid nodes and within-graph pairs before distances
    compute the complete task path and its declared batch loss
    if required intermediate state or loss is nonfinite: stop run as invalid
    differentiate through all taught trainable paths
    add declared coupled weight decay to parameter gradients
    if any gradient is nonfinite: stop run as invalid
    compute candidate Adam moments and parameters at this update's rate
    if candidate parameters or optimizer state are nonfinite:
        restore pre-update state and stop run as invalid
    commit candidate state; increment successful_update
    when validation is due:
        use fixed evaluation randomness and the declared metric weighting
        reject a nonfinite validation metric
        if strictly better: save the complete current checkpoint as best
        ties retain the earlier successful-update checkpoint
if best is None: return "no valid selected model" and failure record
restore best; evaluate untouched test data once if available
return model, preprocessing, decoder/readout, metadata and limits
~~~

A failed run may retain an earlier finite selected checkpoint, labeled with failure and completed budget. Do not claim the planned run completed. Stop rather than silently dropping difficult batches. Recovery restores all state and changes a documented setting; it is a new comparison.

Persistent state comprises parameters, Adam moments/step, update count, schedule, random generators, sampler position, target/reference statistics, architecture, type vocabulary and evaluation-noise bank. There is no required moving teacher, batch-normalization state or cross-sample recurrent cache. Hidden states and coordinates are per-example activations recreated for each pass.

Select particle models by graph-mean position error at the declared horizon, graph encoders by fixed-bank mean summed binary cross entropy, and property models by physical-unit mean absolute error. Candidates use identical targets, held-out objects, weighting and budget accounting. For equal candidate scores choose lower measured deployment cost, then a predetermined candidate order. If none satisfies declared validity constraints, return no eligible model.

Also report graph reconstruction error and F1 over off-diagonal unordered pairs, counted once. Reconstruction error is the mismatched-pair count divided by the potential-pair count; report it as unavailable whenever that count is zero, including a singleton or an evaluation set consisting only of singletons. A pooled pair error excludes such zero-count terms; a per-graph error average must report how many graphs had a defined denominator. With true-positive, false-positive and false-negative counts $TP,FP,FN$, use $F1=2TP/(2TP+FP+FN)$ when the denominator is positive; assign one when it is zero. Thus an empty label set with false-positive predictions scores zero. Separate pooled metrics from per-graph averages. These diagnostics do not replace the selection loss.

## 6. Modify structure and training together

### 6.1 More or fewer layers

Moving coordinates changes distances supplied to subsequent layers. Deleting a layer removes both a geometric transformation and a scalar-state update. Keeping every other checkpoint layer is not function-preserving merely because shapes match. Measure the immediate prediction change, then fine-tune with a new optimizer/schedule or explicitly mapped retained moments. Compare the old learning rate with lower candidates under equal recovery budgets; inspect displacement, scalar activation and gradient norms per layer.

To insert a layer without changing the initial function, match its feature width, retain a feature residual, and zero its node-residual exit and coordinate exit. Initialize hidden weights independently and nonzero. In velocity mode also zero the velocity network's final weights and bias. Fixed-coordinate mode has no coordinate path. Do not silently add normalization, dropout, latent shrinkage or an auxiliary output.

The new layer then returns its input in exact arithmetic. Consumed exit weights/biases can receive gradients immediately when their inputs and downstream loss supply a nonzero signal; upstream new hidden weights learn only after the exits move. For a coordinate-only output, inserting a scalar update after the last coordinate computation leaves it unused. Place it before a later coordinate layer if its features must affect prediction, or omit that unused scalar exit. Keep old parameters/states; new parameters need zero moments and their own update counter if retaining old Adam moments. Alternatively reset all optimizer state and label a new recovery run. Preserving the initial function does not preserve later optimization trajectories.

Warmup is justified when opening residual paths produces abrupt update growth, not merely because depth increased. Inspect coordinate-increment/characteristic-length ratios and scalar-residual/incoming-feature ratios. Adjust coordinate-exit scale and peak rate before adding training duration. A tiny rate cannot repair missing information. Reject a reduction whose best budgeted recovery violates task quality or output validity.

### 6.2 Width, latent dimension and units

Hidden width changes all perceptron shapes and initialization scales. Rebuild a new width with the same operations and fresh Xavier scaling, preserving compatible input/output definitions. Arbitrary slicing/padding is not a guaranteed checkpoint conversion. Compare fresh old/new widths with equal tuning effort and account for per-update cost. There is no supported rule that rate must increase or decrease with width.

Latent coordinate dimension in autoencoding differs from hidden width. Unit-variance independent Gaussian coordinates give expected initial squared distance $2n$. Increasing $n$ changes both capacity and scale. A controlled fresh comparison can use noise standard deviation $\sqrt{n_{\mathrm{ref}}/n}$ to preserve expected squared distance; record that departure from the original noise distribution, recheck decoder scale/rate, and compare with unchanged unit variance.

Padding an existing latent embedding with zero coordinates preserves distances but leaves those dimensions unable to learn under the unmodified radial update: every displacement component there remains zero. To use new dimensions, add independent nonzero noise, accept the initial function change, and retrain with fixed validation draws. Identical copied components can preserve an unwanted symmetry.

For a unit conversion $x'=ax$, $a>0$, squared distances become $a^2\rho$. Prefer an input/output adapter: convert coordinates and velocities to the model's saved units before inference, then convert predicted positions back. Preserve time and target-property units explicitly.

A limited weight conversion for the three original task paths can instead keep scalar states and coefficients unchanged. At fixed time units, use $v'=av$ and divide the speed-embedding weights by $a$. Divide every layer's first edge affine squared-distance column, including any persistent original-distance attribute column, by $a^2$. Keep other scalar weights and biases unchanged. Coordinate and velocity outputs then scale by $a$ through their vector inputs. For graph autoencoding also scale the same sampled latent coordinates by $a$, set $\alpha'=\alpha/a^2$, and keep $\beta$ fixed: the decoded logits remain equal. Resampling standard unit-variance noise would not preserve that initial function.

Scale physical radius, direction-normalization length and displacement-cap metadata by $a$ where those options are used; do not apply the unmodified coefficient conversion to normalized directions, whose coefficients have length units and need an additional factor $a$. Keep target-property normalization and references unchanged if target units are unchanged. These formulas exclude the new signed-volume and energy/force heads; use the canonical-unit adapter for those. Reset optimizer state and start a separately selected recovery schedule after weight conversion. A preserved inference function does not preserve gradients, loss scale or Adam trajectories. Compare predictions after converting outputs back, then compare recovery budgets; this is not general scale equivariance.

For an end-to-end decoder trace, let the original squared latent distance be $4$, $\alpha=0.1$ and $\beta=1$: the logit is $0.6$. With $a=2$, converted layers and scaled input draws produce squared distance $16$. The converted $\alpha'=0.025$ still gives $0.6$; retaining $0.1$ would give $-0.6$ and reverse the thresholded edge.

### 6.3 Local neighborhoods and coordinate stability

Radius neighborhoods reduce message work only with efficient search and bounded degree. Declare whether edges are built once from observed coordinates or rebuilt from hidden coordinates. The tutorial's local variant builds once from valid input positions, includes every neighbor strictly inside radius $R$, and uses no identifier-based tie breaking. This preserves symmetry but limits information paths.

Feature sums now contain fewer terms; coordinate means divide by actual receiver degree, with empty means zero. Retaining the full graph's $M-1$ denominator changes increment scale again. Compare copied weights immediately, then fine-tune while logging degree-conditioned errors and coordinate increments. Recheck initialization, rate, duration and output weighting; normalization cannot recover omitted long-range interactions.

A proposed smooth variant multiplies both scalar and vector contributions by

$$
w(r)=
\begin{cases}
\tfrac12[1+\cos(\pi r/R)],&0\le r<R,\\
0,&r\ge R.
\end{cases}
$$

In this fixed-input variant, evaluate the envelope at observed input distance $r=\lVert x_i^0-x_j^0\rVert$ in every layer, while messages can still use current hidden-coordinate distances. Do not detach the input-distance envelope when coordinate derivatives are needed. Replace the coordinate mean's integer degree by a fixed positive scalar $\kappa$, for example the training-set mean neighbor count when positive, because degree changes discontinuously at the cutoff. If there are no training neighbors, reject this setting rather than divide by zero. Evaluate only finite valid pairs; save $R,\kappa$ and graph policy. The edge list does not discover pairs that become close only after hidden updates. This changes the original function even for a copied checkpoint. A physical cutoff does not eliminate a real long-range force.

Distinct nodes can coincide. Evaluate the cutoff as a function of $\rho=r^2$ with its smooth extension at zero, rather than differentiating an unguarded square root there. Its expansion is $w(\rho)=1-\pi^2\rho/(4R^2)+\pi^4\rho^2/(48R^4)-\cdots$, so $w'(0)=-\pi^2/(4R^2)$ and $w''(0)=\pi^4/(24R^4)$. For tiny $\pi^2\rho/R^2$, evaluate this cosine power series and its derivatives until the first omitted term is below the working precision; outside that neighborhood use the cosine expression, and at or beyond $\rho=R^2$ use zero. Preserve these derivative limits in the differentiable primitive. Adding epsilon inside the norm instead changes the cutoff function.

For unstable long displacements, an alternative direction is $r_{ij}/\sqrt{\lVert r_{ij}\rVert^2+\epsilon^2}$ with positive length scale $\epsilon$. Keep unnormalized squared distance as a separate scalar input. Differentiate the denominator; detaching changes gradients and is particularly inappropriate for energy-derived forces. This smooth choice differs from both released normalization options. Retune coordinate-exit scale because its multiplier now has length units. Compare normalization, rate reduction and depth reduction separately.

### 6.4 Frozen coordinates and new outputs

For invariant prediction, freezing coordinates removes coordinate parameters and their gradients. Copy compatible scalar weights/readout, recognizing that later distances change unless removed updates were zero. An unchanged-recipe comparison measures ease of adoption; matched-budget recovery measures adapted quality. Failed recovery does not isolate the cause.

For additive energy, replace the nonlinear graph-level head by a scalar atom head followed by a sum, with fixed element reference energies when supplied. Initialize the new head freshly and keep compatible copied scalar backbones trainable. A graph-level scalar cannot simply be interpreted as atomwise energy. For forces use §8.2, not a coordinate displacement divided by guessed elapsed time.

## 7. Cross-scenario use: a complete denoising proposal

The physical predictor, abstract graph encoder and molecular scalar model already demonstrate different coordinate meanings. A further proposed use is denoising an unordered point set with known noisy-to-clean point correspondence. Nodes are points, coordinates are noisy positions, and features are genuinely orientation-independent measurements, or a constant when none exist. Output one corrected position for each same point. This does not solve surface completion or point matching.

Split by independent object or acquisition, not points within one object. Use paired scans with known correspondence, or corrupt clean training scans with a declared isotropic noise distribution. Estimate a fixed length scale from training data only and use it on every partition. Record the expected deployment noise range. Synthetic isotropic corruption is an untested sensor model; anisotropic errors require orientation information transformed with the sensor.

Build input radius pairs once as in §6.3. Select the radius to supply local observations without bridging distinct surfaces. Start with original unnormalized directions, receiver coordinate means, four independent width-$64$ layers, no velocity, and small coordinate exits. Keep feature residuals after a learned input embedding. Return $x^L$ converted to physical units.

~~~text
for each independent training scan:
    obtain aligned noisy and clean positions
    convert both to the saved length unit
    filter invalid points jointly, preserving identifiers and correspondence
    build symmetric directed radius pairs from noisy positions
    h = learned_affine(valid scalar measurements or constant ones)
    x = noisy positions
    for layer in independent_layers:
        h, x = base_layer_with_local_receiver_means(h, x, pairs)
    loss = mean_over_points(squared_norm(x - clean_positions))
average scan losses; use the training and selection procedure in §5
~~~

Train fresh by default: molecular/particle weights have different feature meaning and units. If an input-compatible backbone is deliberately reused, reinitialize coordinate exits, label it as a transfer candidate, and compare with fresh training. Small nonzero exits let upstream coordinate features learn immediately. Differentiate through corrected positions, not a nearest-neighbor assignment to an unaligned cloud.

Use an Adam pilot around the closest computational recipe, for example the particle command's $5\times10^{-4}$ and lower candidates, not its ten-thousand-epoch duration. Allocate equal successful-update budgets and decay over that budget. Select by held-out scan-mean physical position error subject to a maximum displacement bound defined from measurement requirements before inspecting validation outcomes. Inspect sharp surfaces and noise/degree ranges. If all candidates oversmooth boundaries or violate displacement limits, return no eligible denoiser.

A tabular matrix with three unrelated columns does not acquire meaningful Euclidean symmetry by calling those columns coordinates. A chiral label, absolute world-height target or untransformed external field also invalidates the base assumptions.

## 8. Concrete limits and candidate improvements

### 8.1 Handedness is erased

Pair distances and the base scalar readout give identical outputs for reflected configurations with matched atom identities. Thus the invariant scalar model cannot distinguish enantiomers from geometry alone. This is a structural restriction, appropriate for reflection-invariant targets and unsuitable for handedness-sensitive labels.

Geometry-Complete Perceptron Networks introduce chirality-sensitive local frames and scalar/vector processing. Their construction and chirality task establish a nearby solution, not completeness or novelty of the simpler proposal below. [R4, §3.2.1 and chirality results](https://arxiv.org/html/2211.02504v4#S3.SS2.SSS1)

A concrete alternative uses a signed volume from three independently learned neighbor moments. In three dimensions, first express displacements in the saved length unit, then define

$$
a_i=\sum_j f_1(h_j,\rho_{ij})r_{ij},\quad
b_i=\sum_j f_2(h_j,\rho_{ij})r_{ij},\quad
c_i=\sum_j f_3(h_j,\rho_{ij})r_{ij},\qquad
\chi_i=a_i^\top(b_i\times c_i).
$$

Each $f_k$ is an independent scalar affine–Swish–affine network, using the same permitted neighbor set. Node permutation preserves correspondence; proper rotations preserve $\chi_i$ and reflections reverse its sign. Add $w_\chi\chi_i$ to the scalar residual update, with $w_\chi\in\mathbb R^d$ initially zero when extending compatible weights.

~~~text
compute three independently parameterized invariant weights for each pair
sum weight[k] * relative_displacement into moment[k] at each receiver
chi = dot(moment[1], cross(moment[2], moment[3]))
h_new = original_h_new + learned_vector_w_chi * chi
continue the network under the new proper-rotation symmetry contract
~~~

The zero exit preserves the old initial function. Its first gradient depends on $\chi_i$ and a downstream task gradient; moment networks learn through this path only after the exit moves. Insert this feature before a later coordinate layer or a scalar output head. Adding it only to the unused final scalar state of a coordinate-output model supplies no learning signal. Identical moments or coplanar neighborhoods give zero determinant. Initialize moments independently and inspect their values before blaming rate. Symmetric equal-type neighborhoods can still collapse them; this is not a complete handedness descriptor.

Train with labels that distinguish relevant handedness and transform reflected labels consistently. Do not retain unchanged-label reflection augmentation for this target. Give new parameters an explicit rate group; lower it or add warmup if the new scalar path dominates. Evaluate matched mirror pairs and held-out examples, compare a frame-based alternative under equal budgets, and reject unreliable distinctions. Full E(3) symmetry is deliberately reduced to proper rotations and translations.

### 8.2 Equivariant displacements are not conservative forces

Directed coefficients need not be symmetric, and even symmetric pair coefficients with many-body state dependence are not automatically derivatives of an energy. Endpoint position loss supplies neither an energy objective nor calibrated time stepping.

A conservative adaptation uses fixed physical coordinates, a smooth scalar backbone and an additive atom-energy head:

$$
E_\theta(X,Z)=\sum_i[e_{\mathrm{ref}}(Z_i)+\psi_\theta(h_i^L)],
\qquad F_i=-\frac{\partial E_\theta}{\partial x_i}.
$$

The atom head $\psi$ is affine–Swish–affine with scalar output; reference energies are fixed supplied values or zero. PaiNN also derives forces from energy in its molecular-dynamics setting, so this construction is established rather than a novelty claim. [R3, §5.2]

For the proposed build, use input-coordinate neighborhoods and the smooth envelope in §6.3, with no coordinate movement or detached distance computations. A concrete loss convention uses physical-unit labels for $B$ graphs:

$$
\mathcal L=\frac{1}{B}\sum_{b=1}^{B}
\left[
\frac{(\hat E_b-E_b)^2}{s_E^2}
+\frac{\lambda}{nM_b s_F^2}\sum_{i=1}^{M_b}\lVert\hat F_{bi}-F_{bi}\rVert^2
\right].
$$

Each graph has equal weight; each graph's force term averages its spatial components and atoms. The energy term uses total graph energy, not an atom average. Another weighting changes the objective. Fit $s_E$ as the training population standard deviation of reference-subtracted graph energies and $s_F$ as the square root of the training graph-mean, component-mean squared force. Clamp each below by a positive, declared physical-unit scale floor stored in the manifest, so constant targets cannot cause division by zero. Require finite labels, estimates and strictly positive finite scales before constructing losses; keep scales fixed after training starts.

For joint supervision choose $\lambda>0$ under predeclared requirements for both outputs; $\lambda=0$ defines energy-only training. For energy-only data omit the force term and its scale entirely. For force-only data omit the energy term and use a positive force weight, with force-error selection alone; absolute energy accuracy and an energy-tolerance constraint are then unavailable. Force-only training leaves an energy offset undetermined. Never represent an absent label by zero.

~~~text
active_force_loss = training and force_labels_present and lambda > 0
need_forces = active_force_loss or (not training and forces_requested)
enable coordinate differentiation on physical input X if need_forces
compute scalar states from distances and smooth neighbor weights
E = sum(atom_energy_head(states) + fixed_reference_energy_by_type)
if training:
    if active_force_loss:
        F = negative_gradient(E, X, create_derivative_graph=True,
                              retain_energy_graph=True)
    else:
        do not compute F
    loss = graph_mean_of_available_terms_with_atom_component_force_means
    differentiate loss with respect to trainable model parameters
    apply the finite-state optimizer procedure in §5
else:
    save the energy values for output
    if forces are requested:
        F = negative_gradient(E, X, create_derivative_graph=False)
    return requested energy/force values and physical units
~~~

Force loss needs mixed coordinate/parameter derivatives; keep both the differentiable force computation and the energy graph until the combined loss is differentiated. Creating a derivative graph and retaining the original graph are distinct requirements. Energy-only training skips force computation, so it cannot accidentally release the energy graph before backpropagation. For a coordinate on which energy does not depend, its mathematical force is zero; handle that unused input explicitly rather than treating a missing derivative as a nonzero force. During force inference retain coordinate differentiation even though parameters are not updated; higher-order training graphs are unnecessary. Training costs exceed scalar inference or a direct coordinate head. If energy is $s_E\tilde E$ and normalized coordinates are $X/L_0$, physical force is $-(s_E/L_0)\nabla_{\tilde X}\tilde E$.

Use small nonzero energy-head output weights to permit first-step backbone force gradients; a zero head blocks that signal initially. Reuse scalar weights only for compatible atoms, units and conditions. Reset new-head state and reselect peak rate, warmup and batch size because derivatives change scale and memory. When training uses a positive-weight force term, select checkpoints by physical-unit graph-mean, atom/component-mean squared force error, subject to graph-mean absolute energy error below a predeclared tolerance when energy labels are also available. For energy-only training, including $\lambda=0$ with unused force labels, select by that energy error. With force-only labels omit the energy constraint and report that absolute energy is uncalibrated. Apply §5 tie/failure handling.

Simulation additionally needs positive masses, consistent units and physical step $\Delta t$. A concrete velocity-Verlet step computes $F(X)$, then $V_{1/2}=V+\Delta t F(X)/(2m)$ and $X'=X+\Delta t V_{1/2}$; rebuild neighbors, compute $F(X')$, and set $V'=V_{1/2}+\Delta t F(X')/(2m)$. Check all forces/positions/velocities before committing the complete state; otherwise retain the last valid state and stop. Finite-step integration does not conserve learned energy exactly. Choose step size against held-out trajectory stability and error using a smaller-step reference. No training or rollouts were executed here.

### 8.3 Information and cost limits

Complete distances identify geometry only while correspondence and values are retained. Finite sums can lose associations, cutoffs omit distances, scalar channels compress information, and one coordinate vector per node does not represent arbitrary tensor features. Width cannot restore a forbidden reflection distinction; depth cannot always recover missing local orientation. Compare persistent vector channels or higher-order representations when the target needs them. Implementing an entire alternative architecture is outside the proposed changes here.

With $P$ directed pairs, width $d$, dimension $n$ and depth $L$, dense perceptron work is approximately $O(L(M+P)d^2)$ and geometry work $O(LPn)$, assuming edge-attribute width is bounded by $O(d)$. Straightforward backward storage is $O(LP(d+n)+LM(d+n))$ for retained edge and node activations. Even a sparse graph still incurs node-network work; when $n>d$, retained edge geometry cannot be hidden in the message-storage term. Full graphs have $P=M(M-1)$; radius graphs help only under their actual density/search cost. Cache distances across layers only when coordinates remain fixed. Training adds parameter gradients, two Adam moment arrays, validation and tuning. Reconstruction still emits quadratic adjacency even if latent storage is $O(Mn)$.

For memory reduction, chunk messages while retaining the same global receiver sums/denominators, and checkpoint perceptrons for backward recomputation. Regrouping must preserve pair participation and graph loss weights. This is exact-arithmetic regrouping with possible floating-point reduction differences, not a measured speed claim. Sparse output is useful only when the consumer accepts a thresholded graph rather than every pair probability.

## 9. Remaining gaps, sources and review

Source/code mismatches do not prevent the declared tutorial, but do prevent calling it a replay of every historical experiment. Generated trajectories/graphs, winning configurations, thermochemical artifacts, dependency-specific initialization and achieved runtime remain unverified. Denoising, signed-volume, smooth-local and conservative adaptations are implementable proposals without measured benefits; none is claimed novel.

- **P1:** supplied EGNN arXiv v3, all sixteen pages, figures, tables and Appendices A–E.
- **C1:** [official pinned repository](https://github.com/vgsatorras/egnn/tree/e9ca6c0c3e1d30a7598efbd66034121b4af8dccc); the source inspection records files and passage coverage.
- **R1:** Köhler et al., equivariant flows, §5 and Eq. 1.
- **R2:** Joshi et al., geometric expressivity, inspected v3, §§4.2–4.3.
- **R3:** Schütt et al., PaiNN, §§3.3, 4.1, 5.2–5.3.
- **R4:** Morehead and Cheng, geometry-complete perceptrons, inspected v4, chirality and §3.2.1.
- **R5:** official NetworkX generator documentation, checked for the node/edge construction contract.

This draft is not accepted until that record names a complete version without blockers.
