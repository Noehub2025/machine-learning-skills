# Neural Message Passing: Construction, Adaptation, and Limits

## Conclusion and scope

A message passing neural network (MPNN) is a framework for updating graph objects through learned interactions and then producing a task output. Gilmer et al. did not invent every part of this framework. Their useful contribution is the common formulation, a study of molecular representations and architectural choices, an edge-conditioned matrix message with an iterative set readout, and a multiple-tower construction that reduces selected computation. The engineering unit is the complete combination of input information, graph connectivity, message, update, readout, and learning procedure.

This report reconstructs *Neural Message Passing for Quantum Chemistry*, the supplied 14-page arXiv:1704.01212v2 manuscript dated 12 June 2017, including its appendix. [P1, §§2, 5–8](https://arxiv.org/abs/1704.01212v2) It teaches a complete, explicitly declared edge-network construction and all consequential variants proposed in the paper. Source-specific historical settings, new implementation choices, analytical deductions, and proposed transfers are distinguished. No method code, dataset fitting, model training, or benchmark evaluation was executed.

Use this family when the task supplies objects, meaningful relations, and targets that can be computed from the information exposed to the graph. For molecular property prediction, geometry availability, explicit hydrogen atoms, target definitions, and whether the requested output is a scalar or a spatial vector are consequential choices. Being invariant to atom order does not establish chemical validity, generalization to larger molecules, or suitability for molecular dynamics.

## 1. Coverage and source boundaries

| Component | Treatment and reason |
| --- | --- |
| Message/update/readout framework | Full definition, graph invariance, synchronous execution, gradients, and complete graph-level output. |
| Earlier graph fingerprints, gated graph networks, interaction networks, tensor networks, and spectral layers | Explain what was inherited and what changed; teach the necessary gated recurrence and spectral correspondence. Do not reproduce unrelated predecessor applications. |
| Discrete edge matrices, edge networks, pair messages | Construct all three and distinguish their information and optimization properties. |
| Two direction channels and tied time steps | Explicit parameter ownership; bidirected storage must not silently double the messages. |
| Set2Set and gated-sum readouts | Explicit recurrences, graph membership, initial state, and prediction heads. |
| Virtual edges, master node, multiple towers | Implementable constructions, synchronization, parameter shapes, costs, and adaptation rules. |
| Quantum chemistry experiments | Preserve target units, split conditions, training and selection rules, privileged-input qualifications, and search differences. |
| Cross-domain use and improvements | Complete node-regression transfer; smooth distance compression and gated long-range routes; concrete failure cases and comparisons. |
| Historical score reproduction | Not established: exact preprocessing, split artifacts, winning configurations, and original executable implementation were not authenticated. This does not prevent the declared construction below. |

The public proceedings record identifies the paper as PMLR 70:1263–1272 (2017). The supplied arXiv revision is the authority for page numbers here. A later implementation of “MPNN” is not automatically the program behind these results. Targeted publisher, arXiv, and repository searches did not identify an authenticated original implementation for this report; no third-party port is presented as that implementation.

## 2. What changed from earlier methods

Let a graph have nodes $v$, input vectors $x_v$, edge attributes $e_{vw}$, hidden width $d$, and a finite number $T$ of propagation steps. With column-vector states, the common computation is

$$
m_v^{t+1}=\sum_{w\in\mathcal N(v)}M_t(h_v^t,h_w^t,e_{vw}),\qquad
h_v^{t+1}=U_t(h_v^t,m_v^{t+1}),\qquad
\hat y=R(\{h_v^T\}_{v\in G}).
$$

The same node update and message parameters are used at equivalent graph locations. A permutation of node identifiers must also permute features, coordinates, and edge endpoints. The sum is unchanged by the order of neighbors, node states permute consistently, and an invariant graph readout removes the remaining node order. This argument assumes preprocessing itself respects that permutation. Sorting by an arbitrary identifier and using it as a feature violates the premise. [P1, §2, Eqs. 1–3]

The useful predecessor comparisons are operational:

- **Neural graph fingerprints:** separately summing neighboring node features and edge features loses which edge was paired with which neighbor. For neighbors with states $a,b$ and edge types $p,q$, the pairs $(a,p),(b,q)$ and $(a,q),(b,p)$ give the same separate sums. Messages $A_p a+A_q b$ and $A_q a+A_p b$ can differ. This is a concrete reason to condition each interaction on its own edge before aggregation. [P1, §2]
- **Gated Graph Neural Networks:** discrete edge-type matrices, padded node annotations, finite recurrent propagation, and gated updates are inherited. Gilmer's edge network replaces a lookup table $A_e$ with a function $A(e)$ that generates a matrix from a vector edge attribute. This permits a continuous distance and bond indicators together. The two direction channels and recurrent weight tying also follow this predecessor. [P1, §§2, 5; R1, §3](https://arxiv.org/abs/1511.05493)
- **Interaction networks:** concatenating sender, receiver, and edge attributes before a neural message is an existing alternative. Receiver dependence enlarges the available computation; it does not guarantee easier learning or better results. [P1, §§2, 5.1]
- **Tensor networks:** elementwise feature interactions and residual node updates already supplied another molecular construction. The unifying framework is broader than the best-performing edge-network model. [P1, §2]
- **Spectral graph layers:** a node-index kernel can be expressed as messages, although this does not make an eigendecomposition local or transferable to every graph. For the normalized graph-convolution special case, add self-loops first, compute their degrees, and use $c_{vw}=\tilde A_{vw}/\sqrt{\tilde d_v\tilde d_w}$. The update is $\sigma(W^\top\sum_w c_{vw}h_w)$. The transpose follows the column-vector convention. Appendix wording that calls a node state an $N$-dimensional vector should not override the feature width in the equation. [P1, Appendix 10.1; existing graph-convolution report](gcn-2017-graph-convolution.md)

Set2Set is inherited from a set-processing architecture, not a new attention mechanism introduced by this paper. Here it reads the final node states rather than decoding an ordered sequence. Multiple towers instead change the internal factorization of propagation: several narrower recurrences communicate through a node-wise mixing network. [P1, §§5.3–5.4; R2, §4.2](https://arxiv.org/abs/1511.06391)

## 3. What visual inspection establishes

The supplied paper has one schematic figure, not a complete neural architecture drawing. Its operations must be reconstructed from equations and adjacent prose rather than inferred from the illustration alone.

| Inspected material | Observation and engineering consequence |
| --- | --- |
| Figure 1, PDF p. 1 | A molecule branches into a density functional theory (DFT) calculation and an MPNN, both leading to property targets. The displayed times are illustrative historical comparisons, not measured deployment latency for this tutorial. The figure does not specify recurrence, gradients, or graph construction. |
| Equations and adjacent text, pp. 3, 5–6 | The update has a message phase followed by a node update; directions have separate learned functions. The tower equation's time labels are inconsistent with its surrounding “temporary next state” description. The implementable interpretation is propagate all towers, mix their next states, then advance time. |
| Table 1, p. 6 | Atom type, atomic number, donor/acceptor indicators, aromaticity, hybridization, and hydrogen count are distinct input fields. “Learned features” does not mean no chemical preprocessing. |
| Tables 2–4, p. 8, with p. 7 qualifications | Table 2 compares the selected single models and five-model ensembles. Tables 3–4 use a partial-charge input unavailable before the referenced DFT calculation; those comparisons cannot justify a deployable topology-only predictor. |
| Table 5, p. 12 | Error ratios use target-specific chemical-accuracy thresholds. An average ratio is not an average error in a common physical unit. |
| Tables 6–8, p. 13 | Data-size behavior varies by target. Tower comparisons use differing widths and tuning counts; the text explicitly describes minimum test-error selection for one baseline. |
| Tables 9–10, p. 14 | Pair messages lose on 11 of 13 targets in this joint-training comparison. Input-information changes are coupled to message-function changes; the table does not isolate a pure distance-feature effect. |

## 4. Evidence and competing explanations

The evaluated collection contains 130,462 molecules with H, C, N, O, and F and at most nine heavy atoms. Explicit hydrogens produce graphs with up to 29 atoms. The reported random split reserves 10,000 validation and 10,000 test molecules, leaving 110,462 training molecules. The principal Faber comparisons share that split; its exact identifiers were not recovered here. These small-molecule, computed-geometry conditions do not establish performance on larger molecules or graphs from another domain. [P1, §§4, 6–8]

The following denominators define the paper's chemical-accuracy error ratios. Each ratio is physical-unit mean absolute error (MAE) divided by the listed threshold. The four thermodynamic energy targets use the paper's **atomization-energy convention**, not an interchangeable raw total-energy field. The appendix defines the gap as lowest unoccupied molecular orbital (LUMO) energy minus highest occupied molecular orbital (HOMO) energy. [P1, Appendix 10.2–10.3, Table 5]

| Target | Meaning | Unit | Chemical-accuracy denominator |
| --- | --- | --- | --- |
| $\mu$ | Dipole moment | Debye | $0.1$ |
| $\alpha$ | Isotropic polarizability | $\mathrm{Bohr}^{3}$ | $0.1$ |
| $\epsilon_{\mathrm{HOMO}}$ | Highest occupied orbital energy | eV | $0.043$ |
| $\epsilon_{\mathrm{LUMO}}$ | Lowest unoccupied orbital energy | eV | $0.043$ |
| $\Delta\epsilon$ | LUMO minus HOMO energy | eV | $0.043$ |
| $\langle R^2\rangle$ | Electronic spatial extent | $\mathrm{Bohr}^{2}$ | $1.2$ |
| ZPVE | Zero-point vibrational energy | eV | $0.0012$ |
| $U_0$ | Atomization internal energy at $0\,\mathrm K$ | eV | $0.043$ |
| $U$ | Atomization internal energy at $298.15\,\mathrm K$ | eV | $0.043$ |
| $H$ | Atomization enthalpy at $298.15\,\mathrm K$ | eV | $0.043$ |
| $G$ | Atomization free energy at $298.15\,\mathrm K$ | eV | $0.043$ |
| $C_v$ | Heat capacity at $298.15\,\mathrm K$ | $\mathrm{cal}\,\mathrm{mol}^{-1}\,\mathrm K^{-1}$ | $0.050$ |
| $\omega_1$ | Highest fundamental vibrational frequency | $\mathrm{cm}^{-1}$ | $10.0$ |

The heat-capacity unit is corroborated by the [PyTorch Geometric QM9 target documentation](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.QM9.html). That loader lists 19 targets, separates raw and atomization energies, and does not list this highest vibrational frequency. Its first thirteen columns are therefore not P1's thirteen-target contract. The public collection's original size and a modern loader's processed size also differ from P1's stated collection; this report does not guess the missing historical filtering or field conversion. For example, the Table 2 single-model gap ratio $1.60$ means $1.60\times0.043=0.0688\,\mathrm{eV}$ MAE. Averaging ratios gives equal weight to these different chemical-accuracy scales, not equal physical-unit errors.

The main reported construction uses an edge network, Set2Set, explicit hydrogens, and one separately trained model per target. Table 2 reports average error ratios of $0.68$ for selected single models and $0.52$ for an ensemble of five models selected by validation error. Eleven of thirteen target ratios are below one; the energy gap and zero-point vibrational energy remain above one, including for the ensemble. These are errors against computed labels, not direct errors against nature. The deep tensor network entry uses a different split and training count, as the table footnote states. [P1, §8, Table 2]

P1 reports that separate target training outperformed joint training in these experiments, sometimes by up to 40%; it also reports preferring wider tied-step models to the tested untied alternatives. These observations do not isolate objective weighting, capacity, optimization, or tuning as causes. Separate target models multiply training, storage, and inference work, further multiplied by any ensemble. Before adopting that choice elsewhere, compare separate models against the joint head under a matched development and deployment budget. [P1, §8]

Several distinctions change the design advice:

1. **Information versus architecture.** Complete distances and explicit hydrogens improve several targets in the supplied comparisons, but geometry supplies information that a connectivity graph lacks. Table 10 also changes the message family between its first and second columns. Do not attribute the whole difference to a superior aggregation rule. The paper's “without spatial information” results still use a DFT-derived partial-charge feature in the qualified experiments; absence of distances is not absence of expensive upstream information.
2. **Propagation versus readout.** A Set2Set query can combine node states from distant parts of a graph without sending that information back into individual node states. A master node or virtual edges changes propagation itself. Their similar graph-level performance does not make them interchangeable for a node-level task.
3. **Towers versus regularization and search.** The authors suggest an ensemble-like explanation. Towers are not independent predictors: their states mix every step and they share a final readout and objective. Changed width allocation, block constraints, training behavior, and search effort are competing explanations. The test-selection statement and unequal trial counts in Appendix 10.4 preclude treating the table as a clean estimate of a tower-only benefit.
4. **Expressive operations versus useful optimization.** A receiver-dependent pair message can represent interactions unavailable to a sender-only linear message, yet performs worse in the reported comparison. This does not prove receiver conditioning is intrinsically harmful. It leaves parameterization, scale, optimization, and task fit unresolved.

Later work supplies specific alternative mechanisms. SchNet uses continuous distance-conditioned feature filters and smooth activations for energy and force modeling, showing that the full per-edge matrix and bond indicators are not necessary for every molecular task. DimeNet adds interactions between directed edges through angular information. These mechanisms motivate changes to computational cost and local geometry; they do not identify the cause of each original Table 2 improvement. [R3, §§3–4](https://arxiv.org/abs/1706.08566), [R4, §§3–5](https://arxiv.org/abs/2003.03123)

Likewise, later analysis separates insufficient propagation radius from compression of many incoming signals into fixed-width states. More rounds address the former but can leave the latter. This is a useful diagnostic distinction, not evidence that every failure of the present model is caused by information compression. [R5, §1](https://arxiv.org/abs/2006.05205)

A useful comparison therefore holds available features, graph construction, target transformation, validation selection, and development budget fixed. Compare the old construction with the changed construction under the old recipe, then with a justified retuned recipe. If tuning effort differs, give the old construction an equivalent opportunity. Report per-target errors and costs, not only a pooled ratio. These are proposed comparison rules; no such experiment ran here.

## 5. Implement the edge-network construction

### 5.1 Inputs, graph ownership, and a concrete teaching configuration

For each graph, supply a stable graph identifier, atom identifiers, element types, a symmetric bond table, coordinates in angstroms when geometry is used, and scalar targets with units and observation masks. All arrays must use the same atom order. Coordinates and labels must refer to the same molecular state. The molecular teaching route requires all hydrogens as explicit atoms; do not invent their coordinates or treat a hydrogen-count field as an equivalent substitute.

The original full feature schema is Table 1. Exact donor/acceptor and aromaticity perception depends on preprocessing not fully specified in P1. To make the tutorial independently constructible, its default node input is deliberately simpler: five one-hot element entries in the order H, C, N, O, F, followed by atomic number divided by nine. Thus $f=6$. This is an explicit alternative input representation, not a reproduction of the best model's Table 1 features. Reject unknown elements rather than map them silently to a known type. To use the original feature schema, supply all fields under a recorded, consistent chemical-perception convention and increase $f$ before choosing $d\ge f$.

For every distinct atom pair, construct two directed records. Each record stores sender, receiver, graph identifier, and

$$
e_{vw}=\left[\|r_v-r_w\|_2/(1\,\mathrm{\mathring A}),\ b_{\rm single},b_{\rm double},b_{\rm triple},b_{\rm aromatic}\right]\in\mathbb R^5.
$$

The four bond indicators are all zero for a nonbonded pair. A nonbonded pair is an actual edge in this complete geometric graph, not padding. Exclude self-pairs. Each directed record appears exactly once. Bond-only variants use only the two records per chemical bond. Do not create edges between different graphs in a batch.

A declared starting construction for small graphs uses $d=64$, $T=3$, an edge-network hidden width $b=64$, a Set2Set query width $q=64$, and $M=3$ read iterations. These are complete tutorial choices, not recovered winning settings. They give a modest first model with three propagation rounds; use larger $T$ only when needed interaction paths or validation support it. Increase $d$ if bottleneck or capacity comparisons justify the extra matrix cost. The paper searched $3\le T\le8$ and $1\le M\le12$; those ranges describe its experiments, not universal bounds.

Construct $h_v^0=[x_v;0_{d-f}]$. The batch can be a disjoint union with segment identifiers rather than padded dense tensors. If padding is used, exclude padded atoms from edges, readout softmax, sums, targets, and metrics; masking the final scalar alone is insufficient. Reject an empty molecular graph. An isolated real atom is valid: its message sum is zero, and its recurrent self-state and readout still exist.

### 5.2 Generate the messages before summing them

Use independent incoming and outgoing edge networks, each shared over graph locations and all $T$ steps:

$$
A_c(e)=\operatorname{reshape}_{d\times d}\left(W_{2,c}\operatorname{ReLU}(W_{1,c}e+b_{1,c})+b_{2,c}\right),\qquad c\in\{\mathrm{in},\mathrm{out}\}.
$$

Here $W_{1,c}\in\mathbb R^{b\times5}$, $W_{2,c}\in\mathbb R^{d^2\times b}$, and reshape uses one declared row-major ordering. The matrix acts on a column state. Initialize every affine matrix independently with Glorot-uniform entries, whose interval is $[-\sqrt{6/(n_{\rm in}+n_{\rm out})},\sqrt{6/(n_{\rm in}+n_{\rm out})}]$, and all biases to zero unless stated otherwise. This specifies a reproducible initialization convention without claiming the original program used it. Different channels have different parameter objects.

For directed records $E$, define

$$
m_{v,\rm in}^{t+1}=\sum_{(w\to v)\in E}A_{\rm in}(e_{wv})h_w^t,\qquad
m_{v,\rm out}^{t+1}=\sum_{(v\to w)\in E}A_{\rm out}(e_{vw})h_w^t,
\qquad m_v^{t+1}=[m_{v,\rm in}^{t+1};m_{v,\rm out}^{t+1}].
$$

On the bidirected molecular graph, each physical neighbor contributes once to each separately parameterized channel. Do not append another reverse record inside a routine that already receives both directions. Combining the channels by addition would change the input contract of the recurrent update and remove its ability to weight them separately. [P1, §5]

Edge features are static during this forward pass, so their generated matrices can be reused across recurrent steps. Retain their gradient paths. Recompute them after every parameter update and whenever coordinates or edge features change; a detached cross-step cache would prevent the edge network from learning. Memory-saving implementations may recompute matrices per step or edge chunk instead of retaining all of them.

### 5.3 Apply one simultaneous gated update

The gated recurrent unit (GRU) below fixes the convention; framework defaults can use different reset placement or the complementary interpretation of the update gate:

$$
\begin{aligned}
z_v&=\sigma(W_zm_v+U_zh_v+b_z),&
r_v&=\sigma(W_rm_v+U_rh_v+b_r),\\
\tilde h_v&=\tanh(W_nm_v+U_n(r_v\odot h_v)+b_n),&
h_v^{\rm next}&=(1-z_v)\odot h_v+z_v\odot\tilde h_v.
\end{aligned}
$$

Each $W$ has shape $d\times2d$, each $U$ has shape $d\times d$, and each bias has length $d$. The same GRU parameters serve every node and time step. The current recurrence has no dropout or batch normalization. All messages and gates for time $t+1$ read the complete old array $h^t$; replace it only after all next states are computed. An in-place node sweep makes node order affect the result and changes which paths can communicate within one step. Backpropagate through every recurrent step, accumulating contributions into the shared parameters. [P1, §5; recurrence convention informed by R1, §3.2]

### 5.4 Read a graph with Set2Set and produce its scalar

Project each final node with its original annotation:

$$
p_v=W_p[h_v^T;x_v]+b_p\in\mathbb R^q,\qquad W_p\in\mathbb R^{q\times(d+f)}.
$$

For each graph independently, reset query $u_0$, cell $c_0$, and combined state $s_0$ to zero, with widths $q,q,2q$. At read step $j$, compute a long short-term memory (LSTM) update from $s_{j-1}$ and $u_{j-1}$:

$$
\begin{aligned}
[a_i;a_f;a_o;a_g]&=W_Ls_{j-1}+U_Lu_{j-1}+b_L,\\
c_j&=\sigma(a_f)\odot c_{j-1}+\sigma(a_i)\odot\tanh(a_g),\\
u_j&=\sigma(a_o)\odot\tanh(c_j),\\
\ell_v&=p_v^\top u_j,\quad
\alpha_v=\frac{\exp(\ell_v-\ell_{\max})}{\sum_{w\in G}\exp(\ell_w-\ell_{\max})},\quad
r_j=\sum_{v\in G}\alpha_vp_v,\quad s_j=[u_j;r_j].
\end{aligned}
$$

$W_L$ has shape $4q\times2q$ and $U_L$ has shape $4q\times q$. Use the stated affine initialization, except initialize the forget-gate bias to one. The maximum and denominator include only real nodes in the same graph. Read states are per-example computation, not learned persistent buffers or states carried into another molecule. Do not detach $p_v$, the attention weights, or intermediate queries. This is a fully specified standard-cell realization of the paper's inherited read process. [P1, §5.3; R2, Eqs. 3–7]

After exactly $M\ge1$ reads, predict a standardized scalar with $\hat z=w_o^\top\operatorname{ReLU}(W_os_M+b_o)+b_y$, where $W_o\in\mathbb R^{q\times2q}$. The output is linear; a sigmoid would impose an unjustified bounded target. For multiple targets, use one output row per target, with the loss and normalization rules below. Set2Set returns a $2q$-dimensional graph vector, not the final node matrix. Its attention is a readout, not another propagation step.

```text
predict_standardized(graphs, parameters):
    validate atoms, graph membership, coordinates, bonds, and nonempty graphs
    records = []; node_inputs = []; graph_id = []; row = {}
    require distinct graph IDs
    for graph in graphs:
        for atom v in graph:
            key = (graph.id,v); require key not in row
            row[key] = len(node_inputs); graph_id.append(graph.id)
            node_inputs.append(concat(one_hot(graph.element[v], [H,C,N,O,F]), graph.atomic_number[v]/9))
        for each unordered distinct pair {v,w} within this graph:
            bond = [bond_type[v,w] == t for t in [single,double,triple,aromatic]]
            e = concat(norm2(position[v]-position[w]) in angstroms, bond)
            for sender,receiver in [(v,w),(w,v)]:
                i = len(records); records.append((graph.id,row[graph.id,sender],row[graph.id,receiver],e))
                for c in [in,out]:
                    hidden = max(0, W1[c] @ e + b1[c])
                    A[c,i] = reshape_row_major(W2[c] @ hidden + b2[c], [d,d])
    old = zero_pad(node_inputs, hidden_width)
    for step in 1 .. propagation_steps:
        incoming = zeros_like(old)
        outgoing = zeros_like(old)
        for i,(graph,sender,receiver,e) in enumerate(records):
            incoming[receiver] += A[in,i] @ old[sender]
            outgoing[sender] += A[out,i] @ old[receiver]
        new = stated_GRU(old, concatenate(incoming, outgoing))
        old = new
    memory = affine(concatenate(old, node_inputs))
    graph_order = [G.id for G in graphs]; state arrays are keyed by these IDs
    reset query, cell, and combined read state separately for each graph
    repeat read_steps times:
        query, cell = stated_LSTM(combined, query, cell)
        scores = nodewise_dot(memory, query[graph_id])
        weights = stable_segment_softmax(scores, graph_id)
        read = segment_sum(weights * memory, graph_id)
        combined = concatenate(query, read)
    return stack(linear_head(ReLU(hidden_head(combined[id]))) for id in graph_order)
```

The named recurrent cells and softmax are the equations directly above, not unspecified innovation helpers. No parameters update inside this forward procedure.

### 5.5 Training, selection, and physical-unit output

Fix train, validation, and test graph identifiers before fitting preprocessing. For each observed target $k$, compute training-only mean $\mu_k$ and population standard deviation $s_k$. If no training labels exist, do not train that target. If $s_k=0$, declare a constant-target baseline and assess it separately rather than divide by zero. Otherwise train on $z_{ik}=(y_{ik}-\mu_k)/s_k$. Save units and transforms with the model.

For a minibatch, minimize the mean squared error over its observed graph-target pairs:

$$
\mathcal L=\frac{\sum_{i,k}o_{ik}(\hat z_{ik}-z_{ik})^2}{\sum_{i,k}o_{ik}},\qquad o_{ik}\in\{0,1\}.
$$

Skip an empty-label batch before dividing. The graph contributes one scalar per observed target, not one copy of that scalar for every atom. With incomplete multitask labels, this objective weights targets by their observed counts; use equal-target averages only as an explicitly different objective with nonempty per-target denominators. For gradient accumulation, accumulate the unnormalized numerator gradients across microbatches, divide by the total observed-pair count once, and take one optimizer step. Do not average microbatch means when their denominators differ.

P1 uses Adam, batch size 20, standardized targets, squared-error learning, and mean absolute error (MAE) evaluation. It reports three million steps, approximately 540 epochs, 50 random trials per ordinary model/target combination, learning rates uniformly sampled from $[10^{-5},5\times10^{-4}]$, and linear decay beginning between 10% and 90% of training toward a factor in $[0.01,1]$ of the initial rate. These are expensive historical settings, not prerequisites for writing or using this report. Appendix tower experiments have the different searches described in Section 4.

For a declared initial small-graph trial, use Adam with $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$, no weight decay, no dropout, and batch size 20 if memory permits. Select a peak rate from the paper's range using the same validation protocol; $10^{-4}$ is a conditional starting candidate, not a recovered optimum. Set a finite budget $S$ before training. Use no warmup initially, hold the rate through $0.5S$, and decay linearly to $0.1$ times the peak at $S$. This fully defined tutorial schedule is inside the published search family. If deeper recurrences show large or unstable early updates, compare a smaller peak with a linear ramp from zero to that peak during the first 5% of the same budget, followed by the stated hold and decay; do not add uncounted training or interpret warmup as a proof of stability.

Adam state consists of first and second moments for each trainable parameter and one committed-update counter $t$:

$$
a_t=\beta_1a_{t-1}+(1-\beta_1)g_t,\quad
b_t=\beta_2b_{t-1}+(1-\beta_2)g_t^2,\quad
\theta_t=\theta_{t-1}-\eta_t\frac{a_t/(1-\beta_1^t)}{\sqrt{b_t/(1-\beta_2^t)}+\epsilon}.
$$

Initialize moments and counter to zero. Compute candidates before committing any part of the update. If loss, gradients, candidate moments, or candidate parameters are nonfinite, stop the trial with a failure status and preserve the last committed state; do not keep a partly applied update. No forward-running statistics exist in the declared model. A resumed unchanged run restores parameters, moments, counter, learning-rate position, training transforms, data-order/random state, and selection state. A structural conversion is a new recovery run, specified below, rather than a pretend exact resume.

Evaluate validation after each completed epoch and at the final budget boundary, using all observed validation labels. For a single target select the lowest physical-unit validation MAE; for joint training select the mean per-target MAE divided by that target's saved training standard deviation, over targets that have validation labels. Predeclare this set. A target lacking validation labels cannot receive a separately validated performance claim. Keep the earlier checkpoint on a tie. Do not select on test errors. A trial with no valid validation evaluation returns no selected model; a failed trial may return its earlier selected checkpoint together with the failure status. Distinguish that selected checkpoint from the last state saved for resumption.

At use time, load the selected checkpoint and its complete feature, graph, and target contracts, reset all per-graph recurrent states, and compute $\hat y_k=s_k\hat z_k+\mu_k$. For the paper-style five-model ensemble, first select up to five valid trials by the same validation criterion with recorded trial order breaking ties, then average their physical-unit predictions. If fewer than five valid models exist, state the actual count. If none exists, return no prediction. Test labels do not choose ensemble members.

```text
physical_predictions(graphs, selected_model):
    z = predict_standardized(graphs, selected_model.parameters)
    for graph row i and each trained nonconstant target k:
        result[graphs[i].id,target_name[k]] = training_mean[k] + training_std[k]*z[i,k]
    return result with saved target units

alternative_message(source,center,e,c):            # per incidence of a directed record
    if discrete:
        if bonded: t = index(bond_type,[single,double,triple,aromatic])
        else if distance_bins: t = 4 + count(cut <= e.distance for cut in [2,2.5,3,3.5,4,4.5,5,5.5,6])
        else: t = 4                               # virtual nonbond type when enabled
        return matrix[c,t] @ old[source]
    return B2[c] @ max(0,B1[c] @ concat(old[source],old[center],e)+b1[c])+b2[c]

gated_sum(graph):                                # alternative to Set2Set
    pooled = zeros(q)
    for v in graph:
        pooled += sigmoid(I @ concat(old_final[v],old_initial[v])+bI) * (J @ old_final[v]+bJ)
    return Wout @ max(0, Wh @ pooled+bh) + bout

master_step(graph, h, g, incoming, outgoing):
    g_next = GRU_master(g, sum(C @ h[v] for v in graph))
    h_next[v] = GRU_node(h[v], concat(incoming[v]+gamma*(B @ g), outgoing[v])) for v in graph
    return h_next,g_next
```

For a scalar illustration, two distinct atoms with states 2 and 3 generate two records. With incoming matrix 1 and outgoing matrix 2, the channels for the first atom are $(3,6)$ before the simultaneous update. If the final standardized prediction is 2 for a target whose training mean is 3 and scale is 4, this graph returns 11 in that target's units. The distance bins, gated readout and explicit master interfaces are tutorial realizations of the supplied paper. No matching release checkpoint or author source for this construction was verified. [P1 §§2, 5–8 and Appendix](https://arxiv.org/abs/1704.01212v2)

```text
for each target k:
    ys = observed values of k on training graphs only
    if len(ys)==0: mark target unavailable; continue
    mu[k] = mean(ys); sd[k] = sqrt(mean((ys-mu[k])**2))
    if sd[k]==0: keep separate constant baseline mu[k]
for each training batch:
    O = [(i,k) where label observed and target trained with sd[k]>0]
    n = global_sum(len(O)); if n==0: continue without an optimizer step
    z = predict_standardized(graphs,weights)
    loss = global_sum(sum((z[i,k]-(label[i,k]-mu[k])/sd[k])**2 for i,k in O))/n
    update the differentiable parameters once with the declared Adam rule
for each checkpoint on the validation schedule:
    p = physical_predictions(validation_graphs,checkpoint)
    e[k] = mean_i(abs(p[i,k]-label[i,k])) on observed validation labels of target k
    score = e[k] for one target else mean_k(e[k]/sd[k]) on declared validated targets
    if finite(score) and (no selection or score<best): selected=copy(checkpoint); best=score
if no selection: return no_valid_model
return physical_predictions(requested_graphs,selected)
```

Graphs A and B can both name their first atom 0. Rows keyed by $(A,0)$ and $(B,0)$ remain distinct during propagation and softmax readout. If only B has an observed training label, this batch contributes one term.

### 5.6 Analytical boundary checks

- **Direction and synchronization:** for one undirected bond between nodes $a,b$, the two records produce incoming $A_{\rm in}h_b$ and outgoing $A_{\rm out}h_b$ at $a$, once each. Updating $a$ before forming $b$'s messages would let $b$ receive a within-step return path absent from the specified recurrence.
- **Membership:** combine a two-atom and a three-atom graph. The first graph's Set2Set denominator has two entries, not five. Changing the second graph must not change the first graph's output.
- **Padding:** a zero-valued dummy state still changes a softmax denominator if retained. Exclude it before the softmax; multiplying its output by zero afterward does not repair the normalization.
- **Target inversion:** with $\mu=10$, $s=2$, and standardized prediction $0.5$, the output is $11$ in the stored target unit. Evaluate that output against the matching unit, not against an unconverted raw label.
- **Caching:** a finite parameter update invalidates previously generated edge matrices even if graph geometry did not change. Their values depend on the changed network weights.

These checks are derivations of the specified procedure, not executed tests or measured accuracy.

## 6. Implement the other paper variants

### 6.1 Discrete matrices and pair messages

For a bond-only discrete model, replace each edge network with a trainable table of four $d\times d$ matrices for each direction. A virtual nonbonded edge adds a fifth type. For the paper's distance-bin representation, bonded pairs retain their four bond types and nonbonded pairs use ten distance types. A precise tutorial endpoint rule is $[0,2)$, eight consecutive half-unit intervals covering $[2,6)$, and $[6,\infty)$, with distances measured in angstroms. This resolves otherwise overlapping endpoint notation. The edge-type lookup changes discontinuously at a bin boundary; the continuous edge network does not have that particular discontinuity. It is inappropriate to silently substitute distance bins when coordinate derivatives are required. [P1, §6]

For the pair-message alternative, set $M_c(h_v,h_w,e)=B_{2,c}\operatorname{ReLU}(B_{1,c}[h_w;h_v;e]+b_{1,c})+b_{2,c}$ with widths $(2d+5)\to b\to d$, one network per channel. Keep the GRU, loss, and readout contracts. Initialize the new networks independently and discard obsolete edge-matrix-network optimizer state. Receiver dependence changes the represented function; merely loading compatible old GRU weights does not preserve predictions. Compare normalized message and update magnitudes before changing the learning rate. Do not conclude from the paper's negative result that this more flexible form is always worse.

### 6.2 Gated-sum readout and additive targets

The paper's Eq. 4 can be built as

$$
R_G=\sum_{v\in G}\sigma(I[h_v^T;h_v^0]+b_I)\odot(Jh_v^T+b_J).
$$

Choose $I\in\mathbb R^{q\times2d}$ and $J\in\mathbb R^{q\times d}$, then a $q\to q\to K$ head with ReLU only in its hidden layer. These affine networks are a declared minimal realization of its learned functions. Removing Set2Set discards its iterative query-dependent combination. Reinitialize this new readout and its optimizer moments; retained propagation weights can start from a checkpoint, but the new predictor is not function-preserving.

For an extensive target where separated noninteracting components should add, use an atom-wise scalar head and sum its outputs instead of a nonlinear head after a pooled vector. Enforce no communication across independent components. An overall per-graph offset can break exact additivity; use compatible atomic reference contributions or an explicitly additive inverse transform rather than adding the same global intercept once per disconnected combined system. Mean pooling instead discards direct multiplicity. Neither change is universally right for all thirteen quantum targets.

### 6.3 Virtual edges and a master node

Virtual edges fill every missing distinct pair with a special type. They reduce graph distance at the cost of quadratic edge count and change the set and magnitude of incoming messages. Use a separate learned type or edge indicator so a virtual interaction is distinguishable from a chemical bond. The geometric default already contains all pairs; adding another “virtual” copy would duplicate interactions rather than extend its reach.

A concrete master-node construction for a sparse graph adds a state $g^t\in\mathbb R^{d_g}$, initialized to zero per graph, with its own GRU. At each step compute

$$
a_G^t=\sum_{v\in G}C h_v^t,\qquad
g^{t+1}=\operatorname{GRU}_g(g^t,a_G^t),\qquad
h_v^{t+1}=\operatorname{GRU}(h_v^t,[m_{v,\rm in}^{t+1}+\gamma Bg^t;m_{v,\rm out}^{t+1}]),
$$

where $C\in\mathbb R^{d_g\times d}$, $B\in\mathbb R^{d\times d_g}$, and the master GRU uses message width $d_g$. Its equations are Section 5.3 with that input width. Initialize $B,C$ and master weights independently; exclude the master from the ordinary molecular readout. This is a specified member of P1's master-node family; the manuscript does not fix all master interfaces.

All right-hand sides read the old states. A signal from atom $a$ reaches $g$ after one step and another atom $b$ after two, not one. Use $T\ge2$ if the route is intended to couple atoms. For a fresh model set $\gamma=1$. To add the route to a trained sparse model without changing its initial output, keep the old computation unchanged and initialize the trainable scalar $\gamma=0$. Initially the master branch's inner parameters receive no task gradient through this route; at later propagation steps, a nonzero master state can give $\gamma$ a gradient. Once it changes, the branch can learn. Zeroing both the broadcast matrix and gate would remove this initial learning path. Do not promise exact preservation after the gate updates.

Use the same gate in training and inference. Freeze nothing by default; compare a recovery run with and without the route under the same fresh optimizer and budget. Reset optimizer moments for the recovery run, reuse target transforms, and select rates for the changed message scales. A growing master norm or repeated saturation suggests reducing its initialization/message scale or rate; it does not prove that the physical task needs no global interaction. The master still compresses an entire graph into a fixed-width state.

### 6.4 Multiple towers

Choose $k$ dividing $d$ and let $r=d/k$. At a time step, slice each node state into $k$ contiguous blocks, use independent $r$-wide messages and GRUs, concatenate their temporary next states, and apply one shared node-wise mixing network:

$$
\bar h_v^{t+1,j}=\operatorname{GRU}_j\left(h_v^{t,j},[m_{v,\rm in}^{t,j};m_{v,\rm out}^{t,j}]\right),\qquad
h_v^{t+1}=G_2\operatorname{ReLU}(G_1[\bar h_v^{t+1,1};\cdots;\bar h_v^{t+1,k}]+b_1)+b_2.
$$

Set both mixing matrices to shape $d\times d$ as a declared implementation. Each tower's discrete matrices have shape $r\times r$; its GRU input has width $2r$. Use the same tower and mixing parameters across recurrent steps, with different parameter objects across towers. Preserve the final width-$d$ readout interface. Independent random tower parameters and dense mixing avoid deliberately identical copies. With padded input annotations, some tower states can start at zero; dense mixing transfers active features into them after the first round. Do not initialize the mixing network as isolated blocks if those empty towers are expected to learn from other channels.

```text
for each recurrent step:
    for j in [0,k):                               # tower width r = d/k
        x = old[:, j*r:(j+1)*r]
        inc = zeros_like(x); out = zeros_like(x)
        for source,dest,type in directed_records:
            inc[dest] += table[j,in,type] @ x[source]
            out[source] += table[j,out,type] @ x[dest]
        temp[j] = GRU_j(x, concat_features(inc,out))
    old[v] = G2 @ max(0, G1 @ concat_j(temp[j][v]) + b1) + b2 for all nodes v
```

A warm start from a full-width discrete model can copy its corresponding diagonal blocks into each tower's edge matrices and recurrent matrices, preserving the appropriate incoming/outgoing column offsets. Copy recurrent biases by channel slice; initialize the new dense mixing network independently. Off-diagonal old interactions are lost, so this is not a function-preserving conversion. Reset optimizer moments and retune recovery against a full-width control. For the edge-network variant, select matching output matrix entries for each diagonal block of its final layer; its smaller tower-specific hidden layers need a separately declared mapping or fresh initialization. Fresh edge towers with the stated formulas are complete; exact conversion of arbitrary edge-network checkpoints is not claimed. P1 reports unsuccessful attempts to improve results by combining towers and edge networks, so computational feasibility is not evidence of a gain.

## 7. Structural changes and coupled training decisions

| Change | Operations and weight/state handling | Initial learning and training decisions |
| --- | --- | --- |
| More or fewer propagation steps | Change the unroll count while retaining tied parameters. No new optimizer tensors are required for the weights, but a recovery run resets its schedule and moments. | Extra rounds are repeated nonlinear transformations, not inserted identities. They change message scale, saturation, gradients, and cost. Compare radius-sensitive errors, training loss, and gradient norms; lower peak rate or add bounded warmup if updates become unstable. Shorter recurrence can lose necessary interactions. |
| Untie steps | Copy each tied parameter into a separate parameter set for each existing step. The initial forward computation is identical at the same depth. Reset their optimizer moments for recovery. | Copies generally receive different gradients because they occur at different steps. Exact equality at conversion does not guarantee matching later updates. Added copies increase optimizer memory; compare with spending the same budget on width. |
| Change hidden width | Allocate new edge-network output rows, both GRU channel blocks, recurrent blocks, readout projection, and any towers consistently. Copy entries by semantic indices, not a flat prefix of a reshaped edge-matrix vector. Initialize new entries independently, keep the same raw-feature prefix, and reset optimizer state. | Nonlinear gates and random new interactions change predictions. New hidden rows can acquire gradients through nonzero downstream connections; zeroing every incoming and outgoing connection can leave them inactive. Assess training recovery and target error; do not claim exact narrower-checkpoint preservation. |
| Change read iterations or query width | Changing $M$ reuses LSTM weights but changes its output. Changing $q$ also changes memory projection, all LSTM matrices, and head input. A fresh readout is a complete default for changed $q$. | Readout iterations do not enlarge node propagation radius. If validation saturates while recurrent compute grows, reduce $M$ before assuming larger $d$ is needed. Recheck readout gradients and peak rate. |
| Remove hydrogens or geometry | Rebuild graph inputs and edge semantics. Hydrogen count is an alternative feature, not a lossless replacement for hydrogen geometry. For topology-only use discrete bond messages with the defined alternatives. | Old checkpoints no longer receive the same function inputs. Use fresh affected layers and a recovery or fresh-training comparison. Hyperparameter changes cannot reconstruct absent conformer information. |
| Normalize message sums | Replace sum by mean or a selected degree scaling, with zero-degree messages set to zero before division. Record degree from the actual graph, including virtual edges. | Mean reduces sensitivity to degree but loses direct multiplicity. If degree is needed, use the explicitly defined adapter below. Adding that adapter at zero preserves the old forward function; changing the sum does not. Recheck update scale and size-stratified errors. |

For a preserving degree-feature addition, keep the original raw input $x_v$, width, readout annotations, and all existing parameters unchanged. Introduce a trainable vector $a\in\mathbb R^d$ and set $h_v^0=\operatorname{pad}(x_v)+a\log(1+\deg(v))$, with $a=0$ initially. No extra raw-input column enters the readout. The initial states and thus every subsequent message, update, and output equal those of the old model. Nevertheless, the adapter can learn: $\partial\mathcal L/\partial a=\sum_v\log(1+\deg(v))\,\partial\mathcal L/\partial h_v^0$, which need not vanish. Zero degree supplies no signal through this route. Initialize its optimizer moments to zero and use the declared recovery reset for existing moments and schedule. A frozen backbone must still propagate derivatives to $a$. Assess this feature addition separately from sum normalization; changing both at once loses the preserving comparison.

When structure changes, keep the input meaning, target scale, and selection metric fixed unless the task itself changes. Use a new, recorded optimizer/schedule for a recovery comparison. A conditional first rate comparison is the old peak and one-third of it, with equal total budget; extend only if stability or convergence evidence requires it. If freezing the old propagation temporarily, the forward path still needs derivatives into any earlier trainable adapter. Freeze parameter updates, not every tensor computation. Remove frozen parameters from optimizer updates so momentum or decay does not move them. Unfreezing starts explicitly initialized optimizer state for those parameters; preserve the already trained new module and its state unless a declared reset is part of the comparison.

Shortening training requires a new decay endpoint inside the new budget rather than truncating a long schedule at its peak. Longer training must likewise declare its new decay interval. New and old parameter groups may need different rates, but their ratio is a comparison choice, not a rule inferred from model size. Unknown benefit is not a reason to omit implementable adaptation instructions.

## 8. Transfer to contrasting tasks

### 8.1 Molecules with only connectivity

Use element inputs and the symmetric bond table; build two records per bond and use the four-type matrices. Omit coordinates completely rather than substituting zero distances as if every atom were coincident. Keep graph readout and physical-unit scalar targets. Add virtual edges or a master route only when their interaction and cost rationale applies. The label may depend on an unobserved conformer, so predictions can reflect the training conditional distribution rather than a unique structure's property. DFT partial charges cannot be an input to a predictor whose purpose is to avoid that same calculation.

### 8.2 Directed infrastructure graphs with node-level regression

For a graph of facilities, let each node supply measurements available by a fixed prediction cutoff and let each directed edge supply known capacity and relation type. Targets are future load at each node. Fit each continuous input's mean and scale on training observations; use one-hot known categories with an explicit unknown category, retaining a missingness indicator where a measured feature is absent. A missing measured value is imputed with its training mean before standardization; prediction-time missingness follows the same rule. Do not include future measured load in node or edge features.

Replace the molecular feature builders with these declared vectors, and initialize an edge network with input width equal to the new edge-vector width. Use only actual directed relations, preserving the distinction between incoming and outgoing channels; if the task forbids reverse influence, remove the outgoing channel and use GRU matrices with input width $d$. Do not keep complete molecular all-pairs connectivity. The per-node head is $\hat z_v=w^\top\operatorname{ReLU}(Wh_v^T+b)+c$, with hidden width $d$, and its inverse target transform returns load in the recorded unit. There is no Set2Set in this route.

Use the masked squared loss over observed node targets, with the denominator equal to their count. If graphs should contribute equally despite differing label counts, first average within each nonempty graph and then across those graphs; record this alternative objective. Validation and test must reflect the intended time and graph-transfer conditions. Prediction returns `(graph identifier, node identifier, physical-unit load)` in original node order. Unobserved targets are not zero labels. Reset per-example hidden states before each forecast; this construction is not a persistent temporal state model.

Fresh input, message, and node-head parameters are the default for this domain change. Architecture reuse does not imply pretrained chemistry weights are useful. Tied propagation, simultaneous updates, masking, and optimizer/selection rules carry over. A finite-depth local model cannot use measurements beyond its directed receptive field; increasing Set2Set reads would not repair this node-output limitation.

### 8.3 An invalid direct transfer

A distance-only invariant scalar predictor cannot output a meaningful laboratory-frame force vector by attaching three independent scalar outputs and retaining the same invariance argument. Rotating coordinates leaves all pair distances unchanged but should rotate a force vector. Nor does predicting equilibrium property labels alone establish a usable force field away from equilibrium. A conservative-force construction instead needs a differentiable energy as a function of coordinates, compatible training data and losses, and controlled geometric changes. This is a different method contract; the present report does not claim its scalar tutorial implements molecular dynamics. [R3, §§1, 4; R4, §3]

## 9. Concrete limitations and implementable improvements

### 9.1 Matrix cost: use a factorized edge interaction

The edge network creates $d^2$ outputs for every directed pair and channel. A specific lower-cost alternative is

$$
M_c(h_w,e)=P_c\left(a_c(e)\odot(Q_ch_w)\right),\qquad
Q_c\in\mathbb R^{r\times d},\ P_c\in\mathbb R^{d\times r},\ a_c(e)\in\mathbb R^r.
$$

Choose $a_c(e)=V_{2,c}\operatorname{ReLU}(V_{1,c}e+b_{1,c})+b_{2,c}$ with hidden width $b$ and output width $r$. Compute $Q_ch_w$ once per node per round, multiply by the edge gates, sum in the $r$-wide space at each destination, then apply $P_c$. Use the analogous outgoing channel and the unchanged GRU and readout. Start with $r=d/2$ for even $d$ as a cost-oriented candidate, and compare $r=d$ if fitting degrades. Initialize all factors independently with the affine rule; do not zero both factors. New optimizer moments start at zero.

```text
for c in [in,out]:
    latent[v] = Q[c] @ old[v] for every packed node
    acc = zeros(number_of_nodes,r)
    for graph,sender,receiver,e in records:
        src,dst = (sender,receiver) if c==in else (receiver,sender)
        gate = V2[c] @ ReLU(V1[c] @ e + b1[c]) + b2[c]
        acc[dst] += gate * latent[src]
    channel[c,v] = P[c] @ acc[v] for every v
next = GRU(old,concat_features(channel[in],channel[out]))
```

The output projection is applied once per receiver to the accumulated rank-$r$ vector. A receiver with no edges obtains the zero vector under this bias-free projection.

This constrains the family of edge matrices to shared input/output subspaces; it is not an exact factorization of arbitrary independently generated matrices. A trained full matrix model therefore requires retraining or a declared recovery comparison. Retain its readout/GRU weights only as an unproven warm start, and reset the recovery optimizer. This candidate is motivated by featurewise continuous filtering in SchNet, but is a specified factorized MPNN rather than an exact SchNet reproduction. Its gain must include edge-generation and backward memory, not only matrix-vector multiplication. Reject it when the targeted memory or time reduction is absent, or required target quality cannot be recovered within the allowed budget.

### 9.2 Reach and compression: add a gated global route selectively

Use the master-node algorithm in Section 6.3 on a sparse graph, with zero gate for a pretrained conversion and at least two propagation steps. Select it when errors require interactions beyond the retained local radius, and compare with additional local steps and full virtual edges under the same input information. Record whether long-range errors improve and whether the master bottleneck or its accumulation scale becomes limiting. A single master is less expensive than every pair but does not retain arbitrary independent interactions. Later bottleneck work motivates this distinction; it does not validate the proposed gate or select a universal master width. Start with $d_g=d$ for interface simplicity, then compare a smaller width if the global route dominates cost.

### 9.3 Smooth geometric locality: replace hard distance bins and control a cutoff

For a distance-based scalar task on larger graphs, a complete candidate uses a radial expansion $\phi_j(r)=\exp(-\beta(r-c_j)^2)$ for $j=1,\ldots,J$, where centers are evenly spaced from zero to a chosen cutoff $r_c$, and $\beta=1/\Delta^2$ for their spacing $\Delta>0$. Use $J=16$ as a modest initial resolution for comparison, not a physical constant. Feed these features to the edge network and multiply each message by

$$
f_c(r)=\begin{cases}\tfrac12[1+\cos(\pi r/r_c)],&0\le r<r_c,\\0,&r\ge r_c.\end{cases}
$$

Choose $r_c$ from the interaction range needed by the target and the available geometric distribution, then compare a larger range at the same evaluation conditions. Neighbor construction and cutoff tests occur before any dependent message operation. A pair exactly at the cutoff contributes zero, consistently on either side. Remove bond indicators that would be recomputed discontinuously; use fixed element features and the continuous radial representation.

To obtain a continuously differentiable scalar predictor, also replace **every** ReLU on a geometry-dependent path with $\operatorname{softplus}(z)=\log(1+\exp z)$, evaluated with a numerically stable implementation. This includes both direction-specific edge networks, the prediction head, and any active tower mixer or factorized edge network. The GRU, LSTM, and Set2Set operations already use smooth functions. Keep sum aggregation: switching to a discrete neighbor-count mean can introduce a jump when a zero-contribution neighbor enters the cutoff. With finite parameters, nonempty graph readouts, fixed element identities, no coincident distinct atoms, and no other discrete geometry-dependent features, Gaussian radial inputs are smooth and the cosine envelope makes each message and its first derivative vanish at the cutoff. The complete scalar predictor then has continuous first derivatives, including across neighbor-list changes. The envelope generally lacks continuous second derivatives there. Keeping even one inherited ReLU path forfeits the first-derivative guarantee because an interior activation boundary can create a kink. This candidate is therefore not yet a complete force-learning or molecular-dynamics method. [R3, §§4.1–4.2](https://arxiv.org/abs/1706.08566)

Changing a complete graph to a cutoff graph removes interactions, and replacing ReLU changes activation values and scales even when weights can be copied. Preserve surviving parameters where shapes allow, initialize the changed edge-input layer, and retrain with a new optimizer and recorded schedule. Compare the inherited peak rate and one-third of it within the same recovery budget; inspect activation magnitudes, gradient norms, and validation error before extending tuning. Do not call the conversion function-preserving. Distant electrostatic or other global effects can remain relevant; compare the cutoff-only model with the master route rather than assume locality from computational convenience.

### 9.4 Lost structural distinctions: expose the missing relation

For a topology-only graph with identical node inputs and identical edge types, a six-cycle and two disconnected triangles both have six nodes of degree two. Every node has the same hidden state at each round by induction. Both their sum readouts and Set2Set outputs are identical. More hidden width, more rounds, or more tuning does not distinguish this pair under those assumptions. Geometric or additional node information can invalidate the example's premises; it is not a claim about every complete molecular graph. Later expressiveness results place related limits on neighborhood aggregation. [R6, §4](https://arxiv.org/abs/1810.00826v3)

For a task where local ring structure is relevant, a concrete bounded extension appends the number of triangles incident to each node. Enumerate unordered neighbor pairs $(u,w)$ once, test whether their edge exists, and increment the center's count; this is invariant to node relabeling. Use $\log(1+c_v)$ as an added node feature, supply it to initial states and readout, and increase $f$ if necessary. A fresh construction is fully defined by the existing initialization and training rules. For a trained model, adding this feature requires a declared input adapter or width conversion; it is not automatically preserving under the original zero-padding rule. This extension separates the stated counterexample but cannot distinguish every graph or recover arbitrary angular geometry. Its preprocessing cost is $O(\sum_v\deg(v)^2)$ with constant-time adjacency tests, and this cost belongs in the comparison. The construction is an example of exposing missing information, not a claim of novelty.

## 10. Complete cost and interpretation limits

Let $N$ be real nodes and $E$ directed records in a batch, $d$ hidden width, $b$ edge-network hidden width, $q$ readout width, $T$ propagation steps, and $M$ read iterations. Constants below include two direction channels.

- Edge-network generation costs $O(E(5b+bd^2))$ and can retain $O(Ed^2)$ matrices. Static edge features permit reuse within one differentiable forward pass, but edge-network backward work remains. Recomputing per round replaces some retained memory with additional generation work.
- Matrix messages and recurrent updates cost $O(T(Ed^2+Nd^2))$. Retained node/gate activations scale with $TNd$; transient message tensors, edge-network hidden activations, and generated matrices also matter. A complete graph has $E=\sum_G n_G(n_G-1)$, not the number of chemical bonds.
- Set2Set includes projection $O(N(d+f)q)$, attention and weighted reads $O(MNq)$, and LSTM work $O(MBq^2)$ for $B$ graphs. Training retains or recomputes its attention, queries, and cell states. The final head and target count add further work.
- For discrete-matrix towers at fixed total width, message and recurrent work reduce approximately to $O(T(Ed^2/k+Nd^2/k))$, but the declared dense mixing adds $O(TNd^2)$. Edge-network towers also retain their generation cost. A claimed factor-$k$ speedup for the complete model would ignore mixing, readout, preprocessing, and hardware behavior.
- The stated master construction adds projections $O(TNdd_g)$ and a per-graph recurrent cost $O(TBd_g^2)$; it does not create $N^2$ master edges. Master activations and gate gradients must also be retained or recomputed.
- Backpropagation includes derivatives with respect to messages, both recurrent operands, readout attention, and all generated matrix entries. Parameter storage, gradients, and two Adam moment arrays contribute separate memory. Tied weights save parameter and optimizer storage but do not remove unrolled activations or recurrent arithmetic.

Total development cost also includes featurization, coordinate acquisition, validation inference, selected trials, and ensemble inference. If geometry requires an upstream calculation, model inference time alone does not describe end-to-end use. The paper's explicit-hydrogen slowdown and example tower speedup apply to its reported setup, not to this tutorial's runtime. No latency, memory, or prediction gain was measured here.

## 11. Remaining gaps, sources, and review status

The original task must preserve label definitions. P1's main-text gap formula reverses the usual order relative to the appendix's “LUMO minus HOMO” account. Read the actual named target field and its documented units; do not silently derive a negated label from that sentence. The thirteen-target results also include heat capacity, although the main prose's property list does not cover it as fully as the tables. Original raw and atomization energies must not be interchanged merely because both carry an energy unit. The [QM9 source collection](https://quantum-machine.org/datasets/) describes computed geometries and labels; exact score reproduction still requires the particular processed targets and split used in the experiment.

The declared construction avoids claiming exact historical feature perception, winning initialization, target-standardization scope, and checkpoint identity. P1 does not fully specify these. They are explicit reproduction limits, not intrinsic objections to the method. The report's training choices and proposed adaptations remain untested.

| Source | Inspected contribution |
| --- | --- |
| [P1: Gilmer et al., supplied v2](https://arxiv.org/abs/1704.01212v2) | Complete paper and appendix; framework, variants, inputs, training, all result tables. |
| [R1: Li et al., Gated Graph Sequence Neural Networks](https://arxiv.org/abs/1511.05493) | Sections 2–3, finite recurrence, direction-specific parameter sharing, gates and output alternatives. |
| [R2: Vinyals et al., Order Matters](https://arxiv.org/abs/1511.06391) | Section 4.2, Eqs. 3–7; invariant repeated memory reads. |
| [R3: Schütt et al., SchNet](https://arxiv.org/abs/1706.08566) | Sections 3–4; continuous featurewise filters, smooth energy/force requirements. |
| [R4: Gasteiger et al., DimeNet](https://arxiv.org/abs/2003.03123) | Sections 3–5; geometry and directed-message interactions. No new DimeNet implementation is claimed. |
| [R5: Alon and Yahav, graph bottlenecks](https://arxiv.org/abs/2006.05205) | Section 1; distinguish missing reach from compression of incoming information. |
| [R6: Xu et al., graph expressiveness](https://arxiv.org/abs/1810.00826v3) | Neighborhood-aggregation expressiveness conditions in Section 4; the local example above is an analytical construction. |

The original review applies to its recorded fingerprint. Document acceptance does not imply an executed implementation or reproduced scientific results.
