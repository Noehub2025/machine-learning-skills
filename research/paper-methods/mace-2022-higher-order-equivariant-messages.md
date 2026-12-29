# MACE: Higher-Order Equivariant Messages for Conservative Force Fields

## Conclusion and scope

MACE makes a useful separation: increase the number of neighbors whose states interact within one message without automatically increasing the distance over which information travels. It first sums directional neighbor features, then multiplies and couples those sums on each receiving atom. This combines the Atomic Cluster Expansion (ACE) with learned equivariant message passing. The expensive enumeration of neighbor triplets or quadruplets is avoided, but angular channels, coupling paths and correlation order still have real computation and memory costs.

Use this mechanism when local geometry determines a smooth scalar energy and its derivatives, or when a geometric task benefits from higher-order local interactions. A force field also needs consistent reference energies and forces, chemical species, units, boundary conditions and a deployment regime covered by its training information. Equivariance alone supplies neither long-range physics nor reliable extrapolation.

This report reconstructs the NeurIPS 2022 method from the supplied eighteen-page January 26, 2023 revision, arXiv:2206.07697v2, denoted P1. The supplied filename's year is not the publication year. The accompanying implementation inspection pins ACEsuit/mace to January 25, 2023 commit 017b73199660becf7bf89b5a48ce351c8d2ca978, denoted C1. The pseudocode is an explicit teaching construction of P1's operations, with stated choices where historical implementation details differ. It is not a checkpoint-compatible port or a claim of reproduced accuracy.

No model was executed or trained.

## 1. Coverage and development

| Component | Decision explained |
| --- | --- |
| Species embedding, radial basis and spherical harmonics | What information enters a message, in which units and symmetry convention? |
| Pair aggregation and higher-order contraction | How are multi-neighbor interactions built without enumerating neighbor tuples? |
| Linear updates and energy readouts | Where are nonlinearities allowed, and what does “body order” mean? |
| Energy derivatives, loss and persistent state | How do forces train the parameters, and which model is returned? |
| Correlation order, angular degree, width, depth and cutoff | Which modifications preserve a function, which change information, and what training adjustments follow? |
| Periodic geometry, composition, other outputs and long-range augmentation | Which parts transfer, and which contracts must change? |

The [MPNN report](mpnn-2017-neural-message-passing.md) supplies the inherited node-message-update-readout framework. The [EGNN report](egnn-2021-equivariant-graph-networks.md) supplies a contrasting construction with scalar hidden states and equivariant coordinate updates. MACE keeps the physical input coordinates fixed during a forward pass and propagates geometric tensor features. Moving the coordinates with an EGNN layer would define a different energy function; it is not necessary to obtain conservative forces.

ACE already projected a neighbor density onto radial/angular functions and multiplied these projections. Such products include repeated neighbor indices and avoid the explicit combinatorial sum over distinct neighbor subsets. Symmetry-adapted bases and their completeness conditions also predate MACE. Finite truncation and learned compression do not inherit an unlimited-basis completeness guarantee. [R1, §§3–4, 8.2](https://arxiv.org/html/1911.03550v4)

Neural Equivariant Interatomic Potentials (NequIP) already used equivariant geometric features for energy/force learning. MACE's changed operation is the explicitly constructed higher-order message, combined with learned radial functions, species compression and a small number of message-passing layers. Residual connections, derivative forces and equivariance themselves are inherited ingredients. [R2](https://arxiv.org/abs/2101.03164v3); P1, §§3–4.

Allegro is a nearby alternative, first posted before MACE, rather than evidence that MACE invented all efficient many-body tensor models. Its strictly local pair-centered representation avoids propagating atom states between successive neighborhoods. This provides a different accuracy/locality tradeoff; replacing MACE with it changes the architecture and weight interpretation. [R3, §§II.1–II.3, II.8](https://arxiv.org/html/2204.05249v1)

The operational novelty to extract is therefore the combination and efficient contraction, not a generic instruction to “add equivariance.”

## 2. What the diagrams and results establish

P1 has no conventional architecture flowchart. Its computation is specified by Eqs. 7–13 and Algorithm 1; inventing an architecture figure and attributing it to P1 would misrepresent the source. All four result figures, Algorithm 1 and the consequential tables were inspected visually, alongside their text.

| Locator | Reading and consequence |
| --- | --- |
| Eqs. 7–11, pp. 4–5 | Sum neighbors before higher-order products; preserve angular components until coupling. Neighbor repetitions are intentional. |
| Figure 1, p. 6 | Logarithmic energy/force error axes, three temperatures, one to five layers. MACE largely saturates at two layers for 3BPA. The text notes a roughly nine-angstrom molecule and five-angstrom local cutoff. |
| Figure 2, p. 7 | Log–log aspirin force mean absolute error against training size. Increasing correlation order changes fitted slopes; increasing propagated angular degree at fixed order mainly shifts these particular curves. |
| Tables 1–2, p. 8 | Distinguish revised MD17 from original MD17, fifty-example from larger training sets, external NequIP from the authors' reimplementation, and reported standard deviations. |
| Figure 3 and Table 3, p. 9 | Dihedral energy curves are vertically aligned to the reference minimum. Acetylacetone energy and force errors do not rank every method identically. |
| Figure 4, p. 15 | Histograms show different distances from the training distribution for torsion and proton transfer. The latter is not evidence for unrestricted unseen reaction chemistry. |
| Algorithm 1, p. 16; shape table, p. 17 | Start at the highest correlation order, contract one feature axis, add the next coefficient tensor, and repeat. The output magnetic-component axis survives. |
| Appendix A.5, pp. 17–18 | Precision, optimization, losses, cutoffs and comparator implementations affect both accuracy and speed attribution. |

For 3BPA, P1 uses 450 training and fifty validation configurations from a 300 K trajectory. Table 2 reports force root mean square error of $8.8\pm0.3\,\mathrm{meV}/\mathrm{\mathring A}$ at 300 K and $62.0\pm0.7\,\mathrm{meV}/\mathrm{\mathring A}$ at 1200 K for MACE with propagated angular degree $L=2$. The authors' NequIP implementation gives $11.3\pm0.2$ and $86.4\pm1.5$ in the same units. Force-evaluation latency is $24.3$ versus $103.5$ milliseconds on an NVIDIA A100 in their implementations. These are reported measurements, not measurements made here. The external NequIP results differ; do not silently substitute one comparison for another. [P1, Table 2, §§5.2–5.3, A.5]

For aspirin, Figure 2's invariant-message slopes are approximately $-0.33$, $-0.51$ and $-0.64$ as correlation order increases from one to three. This supports higher-order local information as one explanation for data efficiency in that setting. It does not prove a universal scaling exponent or show that equivariance never changes sample efficiency. Angular basis size, number of paths, parameter count and optimization can change with the ablation. The two-layer bottleneck also limits what the low-order variant can express. [P1, §5.1]

A mechanism-based interpretation is that directional sums retain information which their coupled products expose to the readout earlier. Fewer layers can then reduce edge tensor products and spatial communication. Competing explanations include capacity, cutoff, implementation and tuning. P1's NequIP depth comparison uses a different local cutoff and channel configuration; matching names and layer counts is insufficient to isolate one cause. A discriminating comparison would cross correlation order and depth while separately matching receptive field, parameter budget and training effort, then compare both unchanged recipes and equal-budget retuning.

Later long-range augmentation work attaches learned atomic coefficients and a long-range energy to MACE and other local potentials. It supports locality as a real architectural restriction and demonstrates a route around it; it does not explain the original small-molecule gains or validate every proposed augmentation below. [R4, §§II–III](https://arxiv.org/html/2507.14302v1)

## 3. Inputs, geometry and symmetry

For each structure supply atom types $z_i$, Cartesian coordinates $\mathbf r_i\in\mathbb R^3$, graph membership, and, when applicable, a periodic cell and periodic-axis flags. Training additionally supplies total energy $E^\star$ and force components $\mathbf F_i^\star$ under one reference convention. The core report assumes both labels exist. Do not manufacture zero labels for missing forces or mix incompatible electronic-structure references.

Convert all coordinates to angstroms, energies to electronvolts and forces to electronvolts per angstrom before computing statistics or losses. Store the conversion and reference method with the model. A scalar rescaling of coordinates is not an orthogonal symmetry: it changes distances, radial features and force units.

For the base molecular construction, make a directed edge from sender $j$ to receiver $i$ whenever $i\ne j$ and $0<r_{ij}<r_c$, with
$\mathbf d_{ij}=\mathbf r_j-\mathbf r_i$ and $r_{ij}=\|\mathbf d_{ij}\|$. Include both directions once. Filter padding, cross-graph pairs and nonfinite inputs before any division. Reject coincident distinct atoms because the unit direction is undefined. A nonempty isolated-atom graph is permitted; an empty graph is not.

The displacement sign is a convention, but it must be consistent. C1 stores sender/receiver edges and computes receiver minus sender plus its corresponding image shift. The teaching convention reverses that orientation relative to C1's geometric carrier. Odd spherical harmonics change sign. Equivariance survives a consistent choice, but an unchanged checkpoint cannot be assumed compatible.

Spherical harmonics provide directional features $Y_{\ell m}(\widehat{\mathbf d})$. An irreducible representation, abbreviated irrep, is a group of $2\ell+1$ components that rotates together. Scalars have $\ell=0$; vectors have $\ell=1$. An orthogonal-group representation additionally needs parity $p\in\{-1,+1\}$ under inversion. Here the input harmonics and retained node blocks use natural parity $p=(-1)^\ell$. Label every block by degree and parity; an arbitrary linear mix of tensor components is not equivariant.

Use one real basis throughout. The teaching convention takes component-normalized harmonics, with squared norm $2\ell+1$ on a unit direction and $Y_{00}=1$, and matching real Clebsch–Gordan coefficients. These coefficients couple two rotating blocks into a specified output block. For an e3nn-compatible component convention, the coupling tensor is its real Wigner-three-j tensor with axes ordered as output, first input, second input, multiplied by $\sqrt{2L+1}$. This defines a standard mathematical primitive, not a learned layer. Basis orientation, component order and normalization must match between harmonics and couplings. [R5, spherical-harmonic and Wigner definitions](https://docs.e3nn.org/en/stable/api/o3/o3_sh.html); [R6](https://docs.e3nn.org/en/stable/api/o3/o3_wigner.html); C1, tools/cg.py.

Let $K$ denote channels per irrep, $\ell_{\max}$ the angular degree in the aggregated basis, $L$ the maximum degree retained in node states, $\nu$ the maximum correlation order and $T$ the number of message layers. These are different controls. In particular, $L=0$ does not require $\ell_{\max}=0$: directional inputs can be coupled into invariant angular correlations. Setting both to zero removes much more information.

## 4. Implement the core computation

### 4.1 Radial functions and initial states

Initialize scalar channels with a learned species lookup $h^{(0)}_{ik00}=e_{z_i k}$. All nonscalar initial channels are absent. Coordinates are never updated by the network.

For $0<r<r_c$, use $B$ radial functions with the polynomial envelope

$$
\begin{aligned}
x&=r/r_c,\\
f_p(x)&=1-\frac{(p+1)(p+2)}2x^p
+p(p+2)x^{p+1}-\frac{p(p+1)}2x^{p+2},\\
b_n(r)&=\sqrt{\frac{2}{r_c}}\,
\frac{\sin(n\pi r/r_c)}{r}\,f_p(x),
\qquad n=1,\ldots,B.
\end{aligned}
$$

Set the envelope to zero outside the cutoff. Its value and first two derivatives vanish at the cutoff. At tiny positive distances, evaluate the sine-over-distance expression using its analytic sinc form; this stabilizes the radial value but does not make coincident-atom directions meaningful.

A bias-free radial multilayer perceptron maps these $B$ values to one scalar coefficient per channel and allowed angular coupling path. Use the sigmoid linear unit $\operatorname{SiLU}(x)=x/(1+\exp(-x))$ between its linear maps, with no output activation. With no biases and this zero-preserving activation, a zero radial input produces zero edge coefficients. Adding output biases without an explicit outer cutoff can introduce discontinuous neighbor-entry effects.

P1 uses $B=8$, $p=5$, $r_c=5\,\mathrm{\mathring A}$, three hidden radial layers of width $64$, and reports output width $1024$ for its configuration. The required output width is determined by the actual path list and channels; it is not universally $1024$. C1's radial module and interaction classes make that dependence explicit.

### 4.2 Pair aggregation

For each layer, mix incoming channels only within identical irreps, using weights shared across magnetic components. Then couple a sender block with an edge harmonic and sum over neighbors:

$$
\widetilde A^{(t)}_{ik\ell m}
=
\frac{1}{c}
\sum_{j\in\mathcal N(i)}
\sum_{\ell_1m_1,\ell_2m_2}
C^{\ell m}_{\ell_1m_1,\ell_2m_2}
R^{(t)}_{k,\ell_1\ell_2\ell}(r_{ij})
Y_{\ell_1m_1}(\widehat{\mathbf d}_{ij})
\sum_{k'}V^{(t,\ell_2)}_{kk'}h^{(t-1)}_{jk'\ell_2m_2}.
$$

After this neighbor aggregation, apply an explicit bias-free channel map $A^{(t)}_{ik\ell m}=\sum_{k'}G^{(t,\ell)}_{kk'}\widetilde A^{(t)}_{ik'\ell m}$. This is the common pre-product mix: $V$ mixes sender states before radial weighting, while $G$ mixes aggregated features afterward. They are distinct maps and generally cannot be merged through channel-dependent radial coefficients. Initialize both by the channel fan-in rule in §5. The higher-order products below use this final $A$.

Retain only couplings satisfying the triangle rule
$|\ell_1-\ell_2|\le\ell\le\ell_1+\ell_2$
and parity multiplication $p_{\mathrm{out}}=p_1p_2$. Sum distinct permitted paths into the named output block. Do not normalize each atom by its own degree: that changes the density dependence and the polynomial being represented.

Here $c=\max(1,\text{training mean directed degree})$ is a frozen scalar computed over all training atoms, including isolated ones. It is a teaching normalization choice. P1's displayed equation omits it; C1 divides by a stored average and its estimator omits zero-degree atoms. Changing this constant in a loaded model changes every product scale.

At the first layer the sender is scalar, so this reduces to a radial coefficient times a harmonic times the species embedding, summed over neighbors. There is no expensive general tensor-to-tensor edge contraction at this layer. The aggregated array has shape $[N,K,P]$, where $P=(\ell_{\max}+1)^2$ under the stated natural-parity layout and $N$ is the total number of atoms in the packed batch.

### 4.3 Construct the higher-order basis explicitly

For each order $q=1,\ldots,\nu$, enumerate tuples of input degrees and coupling paths that reach a requested output $(L_o,p_o)$. Couple the first two factors, then each remaining factor, retaining every permitted intermediate degree/parity. Intermediate degrees need not be limited to the final $L_o$. Multiply the ordinary coupling tensors and sum their shared intermediate magnetic indices. This gives a fixed sparse tensor
$U^{(q,L_o)}_{\eta M,a_1\ldots a_q}$, where $a$ indexes the $P$ input angular components and $\eta$ identifies a path.

For $q=1$, use the identity selecting the requested irrep from the input layout. Use the same ordering and normalization for every subsequent order. Products use the same channel $k$ across all factors, rather than forming all channel tuples. The explicit pre-product map $G$ in §4.2 is shared across factors and orders within a layer; the update map $O$ mixes channels after the product. No different mix is created for every factor.

The explicit, mathematically transparent construction is

$$
m_{ikL_oM}
=
\sum_{q=1}^{\nu}\sum_{\eta}
W^{(t,q)}_{z_i kL_o\eta}
\sum_{a_1,\ldots,a_q}
U^{(q,L_o)}_{\eta M,a_1\ldots a_q}
\prod_{s=1}^{q}A_{ik a_s}.
$$

The species index belongs to the receiving atom. The same weights apply to all atoms of that species, and the same coefficient applies across output components $M$. Do not assign unrelated learned weights to different $M$ values.

Ordered coupling paths can be redundant or vanish when identical factors are multiplied. Keeping them is a valid, nonminimal parameterization; removing them requires a fixed basis transformation, not arbitrary deletion of learned paths. This teaching enumeration makes no claim of a minimal independent symmetric basis. C1 similarly constructs generalized coupling tensors and contracts them with species-dependent weights.

The innovation can be understood with two scalar neighbor contributions $a$ and $b$: the second-order product is $(a+b)^2=a^2+2ab+b^2$. It contains a cross-neighbor term and repeated-neighbor terms. Replacing it by $ab$ changes the method. “Four-body message” at $\nu=3$ means at most three neighbor states plus the receiver in that message expansion; propagated states and the final nonlinear readout can depend on many more atomic positions.

### 4.4 Evaluate all orders without materializing neighbor tuples

For each receiver, channel and output irrep, contract learned path weights with $U$ to obtain $H_q[M,a_1,\ldots,a_q]$. Evaluate the polynomial in descending order:

~~~text
function higher_order_message(A, species, output_irrep, maximum_order):
    # A has one angular vector per atom and channel.
    for atom i and channel k:
        Q = coefficient_tensor(maximum_order, species[i], k)
        Q = contract_last_angular_axis(Q, A[i,k])
        for q from maximum_order - 1 down to 1:
            H = coefficient_tensor(q, species[i], k)
            # Q and H now have the same output and remaining angular axes.
            Q = contract_last_angular_axis(Q + H, A[i,k])
        message[i,k,:] = Q
    return message

# Build once per angular basis; CG is the real component-normalized coupling,
# sqrt(2*out_degree+1) times the matching real Wigner 3-j in output,input,input order.
for each ordered tuple of q input irreps:
    paths = [(identity_on(first_irrep),first_irrep)]
    for next in remaining_input_irreps:
        expanded=[]
        for tensor,prev in paths:
            for l in abs(prev.l-next.l)..prev.l+next.l:
                out=(l,prev.parity*next.parity)
                Unew[M,previous_axes,m] = sum_t CG[out,prev,next][M,t,m]*tensor[t,previous_axes]
                expanded.append((Unew,out))
        paths=expanded
    store all tensors ending at requested output, embedding input axes into the common angular layout

function coefficient_tensor(q, species, channel):
    H = zeros(output_components, angular_width repeated q times)
    for allowed coupling path eta:
        H += learned_weight[q,species,channel,eta] * U[q,eta]
    return H
~~~

At $\nu=3$, the successive objects have shapes
$[2L_o+1,P^3]$ conceptually before contraction,
then $[2L_o+1,P^2]$, then $[2L_o+1,P]$, and finally $[2L_o+1]$; the notation $P^q$ denotes $q$ separate axes, not one unstructured feature axis. The expansion is precisely the sum of cubic, quadratic and linear terms. Omitting the additions discards lower orders.

Precompute only the constant coupling tensors and contraction plan. The weighted coefficients depend on trainable parameters and must remain in the differentiation graph. Do not cache detached weighted tensors across optimizer steps. An implementation should exploit sparsity, reuse identical species/channel contractions where useful and fuse operations rather than literally allocating every dense tensor above. Algorithm 1 provides this contraction order; the pseudocode explains its content without copying the released implementation. [P1, A.3; C1, symmetric_contraction.py, cg.py]

### 4.5 Update, read out and differentiate

Apply a linear map across channels in each output irrep. For layers after the first, add a species-conditioned linear residual from the incoming matching irrep:

$$
h^{(t)}_{ikLM}
=
\sum_{k'}O^{(t,L)}_{kk'}m^{(t)}_{ik'LM}
+\mathbf 1_{t>1}\sum_{k'}S^{(t,z_i,L)}_{kk'}h^{(t-1)}_{ik'LM}.
$$

This teaching first layer has no residual, consistent with C1's nonresidual first interaction option. Keep all nodes synchronous: compute every message from the previous layer before replacing states. Do not apply componentwise nonlinearities to nonscalar blocks.

Read a scalar site contribution after each layer. Intermediate readouts are bias-free linear maps of the even scalar channels. The last readout is a bias-free scalar network with one hidden layer and SiLU, of width $16$ in P1. The final layer only needs scalar outputs when energy is the sole target; its incoming features can still include higher degrees.

For a graph $g$, define

$$
\widehat E_g=\sum_{i\in g}
\left[e^0_{z_i}+\mu+s\sum_{t=1}^{T}\epsilon_i^{(t)}\right],
\qquad
\widehat{\mathbf F}_i=-\frac{\partial\sum_g\widehat E_g}{\partial\mathbf r_i}.
$$

The fixed species energies $e^0$ are supplied isolated-atom reference energies when available; otherwise fit species counts to training total energies by least squares and record its minimum-norm solution if the count matrix is rank deficient. Such a fit does not identify chemically meaningful atomic energies. Let $\mu$ be the training mean of residual energy per atom across structures. Let $s$ be the numerical root mean square of all training force components in the chosen units, used as the energy-output scale under this fixed unit convention. If that value is zero, use a recorded unit scale rather than divide by zero. Freeze these statistics; do not recompute them from validation or deployment batches.

Atomic site energies are a decomposition, not uniquely supervised physical observables. Sum them without dividing by the number of atoms or halving for the two edge directions. For disconnected structures, this local energy is additive. Differentiation must include the dependence of every site energy on a coordinate, including its use as a sender in other neighborhoods.

~~~text
function energy_and_forces(batch, parameters, need_force_training_graph):
    validate_and_filter_atoms_before_geometry(batch)
    edges = directed_neighbors(batch, cutoff, boundary_contract)
    for edge (receiver i,sender j,image_shift) in edges:
        delta=position[j]+image_shift-position[i]; r=norm(delta); require 0<r<cutoff
        x=r/cutoff; env=1-(p+1)*(p+2)*x^p/2+p*(p+2)*x^(p+1)-p*(p+1)*x^(p+2)/2
        radial[i,j,image_shift,n]=sqrt(2/cutoff)*(n*pi/cutoff)*sinc(n*pi*x)*env
        # sinc(t)=sin(t)/t. One component-normalized real harmonic vector per degree.
        Y[edge,l,:]=real_spherical_harmonics(l,delta/r,component_normalization)
    h = species_embedding(batch.species)
    site_sum = zeros(number_of_atoms)
    for t from 1 to T:
        raw_A=zeros(num_atoms,num_channels,angular_width) # last axis stored as (L,M)
        for edge (i,j,shift):
            coeff=radial_mlp_without_bias[t](radial[i,j,shift,:])
            for allowed angular coupling (a,b,L) and channel k:
                sender[m]=sum_jchannel V[t,b,k,jchannel]*h[j,jchannel,b,m]
                for M: raw_A[i,k,L,M] += coeff[k,a,b,L]*sum_(n,m)(
                    CG[L,a,b][M,n,m]*Y[edge,a,n]*sender[m])/frozen_mean_degree
        for every atom i, channel k, retained irrep L and component M:
            A[i,k,L,M]=sum_k2 G[t,L,k,k2]*raw_A[i,k2,L,M]
        m = higher_order_message_for_each_requested_irrep(A, batch.species)
        next_h = channel_linear(m)
        if t > 1:
            next_h += species_conditioned_linear(h)
        site_sum += scalar_readout(next_h, final=(t == T))
        h = next_h
    site_energy = species_reference + mean_shift + output_scale * site_sum
    energy = sum_by_graph(site_energy)
    forces = -coordinate_gradient(sum(energy),
                  create_derivative_graph=need_force_training_graph)
    # A truly coordinate-independent isolated component has zero force.
    return energy, forces, site_energy
~~~

For force training, retain the coordinate-gradient graph so that parameter gradients pass through the force calculation. This requires mixed second derivatives of energy with respect to parameters and coordinates. Detaching distances, harmonics, sender features or forces breaks that objective. At force inference, parameters can be frozen, but coordinate differentiation must remain enabled. Energy-only inference can omit it. No recurrent hidden state carries over between molecular-dynamics steps.

### 4.6 Boundary traces that expose implementation mistakes

With one isolated atom, neighbor sums are zero, the bias-free product/readout path stays zero, and the output is $e^0_z+\mu$ with zero force. With one actual neighbor, a second-order product is generally nonzero because repeated neighbor indices are retained. These two cases distinguish a legitimate isolated input from incorrectly deleting self-contractions.

For a packed batch with structures of two and five atoms, graph energies have length two and forces have shape $[7,3]$. The loss below averages two energy residuals and twenty-one force components. Averaging two per-structure force means instead would weight the two-atom structure more heavily per atom. A structure must never gain neighbors from the other graph.

When an edge approaches $r_c$, its enveloped radial coefficients and their first derivatives approach zero. This property depends on preserving the zero-input radial network behavior. A hard neighbor cap based on nearest-neighbor rank can still introduce discontinuities when two neighbors exchange rank; the radial cutoff does not repair that unrelated selection rule.

Under a common rotation or reflection, scalar energy stays fixed and forces transform as vectors. Under translation, energy remains fixed and the sum of its internal forces is zero analytically. These are derivations from the construction, not numerical tests performed here, and do not certify a finite-precision implementation or a stable time integrator.

## 5. Initialization, training, selection and resource accounting

Use independent parameter draws across channels and layers; identical newly added channels can remain redundant. A complete teaching initialization is: unit-variance Gaussian species embeddings; bias-free channel and scalar linear weights with standard deviation equal to inverse square root of their input-channel width; the same fan-in rule for radial networks; and product coefficients with standard deviation $1/n_q$ for $n_q$ retained coupling paths at that order/output. Fixed $U$ tensors are not optimized. This is a declared initialization convention, not a claim of exact e3nn internal variance normalization. C1 explicitly draws product weights divided by the number of paths. Do not apply fan-in scaling a second time when a library already supplies effective normalized weights.

For a batch of $G$ structures containing $N$ atoms, use the paper-style objective

$$
\mathcal L
=\frac{\lambda_E}{G}\sum_{g=1}^{G}(\widehat E_g-E_g^\star)^2
+\frac{\lambda_F}{3N}\sum_{i=1}^{N}\sum_{\alpha=1}^{3}
(\widehat F_{i\alpha}-F^\star_{i\alpha})^2.
$$

P1 uses numerical weights $\lambda_E=1$ and $\lambda_F=1000$ in its unit convention. They balance terms with different physical units and are not universal dimensionless priorities. C1 contains both this total-energy objective and a weighted per-atom-energy alternative. Switching to $(\widehat E_g-E_g^\star)/N_g$ changes the objective; it cannot be compensated by an unchanged weight when structure sizes vary.

P1's training reference is two layers, $K=256$, $\ell_{\max}=3$, correlation order three in its main models, propagated $L$ varied between zero and two, batch size five, initial learning rate $0.01$, AMSGrad Adam with $\beta_1=0.9$, $\beta_2=0.999$ and $\epsilon=10^{-8}$. It uses validation-plateau reductions by $0.8$ with patience fifty, exponential moving average (EMA) evaluation with weight $0.99$, and selected-weight decay $5\times10^{-7}$. It trains 3BPA/AcAc in float64 and rMD17 in float32. These are reference settings, not requirements for every adaptation. [P1, A.5]

For a concrete teaching optimizer, use coupled quadratic regularization on product coefficients and channel maps $V$, $G$ and $O$, excluding species embeddings, residual maps, radial networks and readouts. This selection makes explicit an otherwise ambiguous reading of P1's Eq. 10/11 description; C1's named parameter groups are related but not identical. Do not call this decoupled AdamW.

For each active parameter, add its selected decay term to the loss gradient, update first and second moments, retain the elementwise maximum second moment, and use that parameter's own update age $\tau$:

$$
\begin{aligned}
g_\theta&=\nabla_\theta\mathcal L+\rho_\theta\theta,\\
u_\theta^+&=\beta_1u_\theta+(1-\beta_1)g_\theta,\\
v_\theta^+&=\beta_2v_\theta+(1-\beta_2)g_\theta^2,\qquad
v_{\max,\theta}^+=\max(v_{\max,\theta},v_\theta^+),\\
\theta^+&=\theta-\eta_g
\frac{u_\theta^+/(1-\beta_1^\tau)}
{\sqrt{v_{\max,\theta}^+/(1-\beta_2^\tau)}+\epsilon}.
\end{aligned}
$$

Set all moments and ages to zero initially. For each attempted update, stage $\tau=\tau_{\mathrm{old}}+1$ before evaluating the displayed bias corrections; commit that age only with a successful parameter update. Absent gradients on frozen parameters cause no update, decay or age increment. A present zero gradient on an active parameter still participates in its optimizer update. An added or reset parameter starts its own age at zero; the global training step is not its bias-correction clock.

~~~text
initialize parameters, optimizer state and frozen data statistics
ema = copy(parameters)
best = none
for epoch in a predeclared finite training budget:
    shuffle training structures using checkpointed random state
    for batch, including the final smaller batch:
        clear all parameter gradients
        E, F, _ = energy_and_forces(batch, parameters, true)
        loss = lambda_E * graph_mean_energy_error(E)
        loss += lambda_F * atom_component_mean_force_error(F)
        differentiate loss with respect to active parameters
        require finite loss, forces and every active gradient
        stage optimizer parameter/moment/age changes
        stage ema_next = 0.99 * ema + 0.01 * parameters_next
        require all staged parameters, moments and ema values finite
        commit the complete optimizer step and ema together
    evaluate the ema model on all validation structures
    accumulate energy squared-error sum and graph count
    accumulate force squared-error sum and component count
    compute the same globally normalized validation objective
    require a finite validation score; otherwise stop with failure status
    if finite score strictly improves best:
        save this ema inference model and score; keep earlier model on ties
    advance the plateau schedule once using this epoch's score
return best inference model, or an explicit no-valid-model result
~~~

Use a declared maximum epoch count or update budget; P1 does not supply a uniquely recoverable stopping budget for every table entry. For this teaching plateau rule, count epochs without strict improvement, multiply learning rate by $0.8$ after fifty such epochs and reset the counter. No warmup, stochastic weight averaging or clipping is implicit. Library threshold/cooldown defaults and C1's optional second training stage are different choices.

On nonfinite input, loss, gradients or staged state, stop the run and report the last valid selected model, if any. Do not commit part of an update or advance EMA on an unsuccessful attempt. Validate nonnegativity of the staged second-moment and maximum-second-moment arrays, as well as their finiteness, before taking square roots. The first moment is signed and must not be rejected merely for being negative. Retain a recovery checkpoint with raw training parameters, optimizer moments and ages, EMA, scheduler counters, epoch/batch cursor, random states, species map, units and statistics. The selected EMA inference model is not a sufficient exact-resume checkpoint.

For multiple minibatches representing one intended objective, accumulate unnormalized energy/force sums and their separate denominators before applying the matching gradients. Equal averaging of unequal minibatch losses changes weights. Perform one optimizer and EMA update per intended logical batch, not per recomputed forward or microbatch. With distributed workers, reduce sums and counts consistently and account for the framework's gradient averaging.

The leading edge work scales with directed edges and allowed angular paths; the higher-order products are node work. At fixed truncation this avoids neighbor-count growth like explicit tuple enumeration. Dense coefficient storage can nevertheless scale as $P^q$ per output/path family, so increasing $\nu$ or $\ell_{\max}$ is not free. Species embedding and receiver-specific weights also grow with the species count; P1's favorable species scaling concerns avoiding a species-tuple expansion, not a literally constant total model size.

Training stores activations for energy and force differentiation, gradients, parameters, three AMSGrad moment arrays and EMA. Transactional staging adds temporary parameter/state storage; an implementation may instead use a recoverable checkpoint with equivalent all-or-fail semantics. Validation needs coordinate gradients but no parameter-gradient graph. Force inference costs more than energy-only inference, and periodic neighbor lists and domain halos can dominate memory. Report complete force-update and communication costs, not just the node contraction time.

## 6. Use and adapt the method

### 6.1 Choose valid transfers

| Scenario | Mapping and required replacement |
| --- | --- |
| New molecular conformations with known species | Atoms, positions and energy/force targets retain their meanings. Preserve units/reference conventions and test held-out conformational regimes. Weight reuse is possible only with matching layouts and species rows. |
| Periodic materials | Atoms remain nodes, but neighbors include periodic images; energy is per cell and forces act on base-cell coordinates. Cell geometry and stress conventions become part of the contract. |
| Geometric point-cloud classification | Points replace atoms; scalar attributes replace species. Use invariant node features and a graph classifier with classification labels. Conservative-force supervision and atomic energy baselines no longer apply. |
| A vector-valued property | Retain the appropriate vector irrep and use a shared linear vector readout. Its transformation and units must match the target. Energy derivatives are not automatically the desired vector. |
| Text tokens or arbitrary graph embeddings as “coordinates” | Euclidean distance and rotation generally have no justified physical meaning. MACE's invariance can discard useful information; this is an invalid transfer without a defensible geometric representation. |

An invariant isolated-molecule energy should agree on mirror images under a parity-symmetric reference. A label distinguishing handedness, or an energy in a fixed external field, requires a changed symmetry/input contract. Adding a parity-odd output or a jointly transformed field is an architectural change, not a learning-rate fix.

### 6.2 Increase or reduce correlation order

To extend a trained model from $\nu$ to $\nu+1$, retain all old basis tensors, coefficient ordering, normalization and weights. Generate the additional coupling tensors and append new coefficient arrays initialized to zero. Evaluate the old polynomial plus the new term. Do not renormalize the old terms merely because the path count increased.

The output energy and its coordinate derivatives are initially unchanged because the added coefficient is zero. The new coefficients can receive gradients immediately: their derivatives multiply the already nonzero product features and downstream sensitivity. There are no new learned features in this particular extension. If a separate new feature network is added, its parameters initially receive zero gradient through the zero coefficient and begin learning only after that coefficient changes.

Keep old optimizer/EMA entries by name and shape; initialize new moments/ages at zero and new EMA entries to their zero parameter values. Begin with the old peak rate as a candidate, alongside a smaller candidate for the enlarged product block. Compare product magnitudes, force-gradient norms and per-group update-to-weight ratios. If the new order creates large products or frequent numerical failures, first inspect normalization and feature scales, then lower its rate or regularize its coefficients. Warmup can ease the opening of a new term; it does not cure a singular basis.

Reducing order removes real terms and is not function preserving. Preserve retained weights and their basis convention, delete removed parameter/state entries, then fine-tune or distill energy and force outputs on relevant structures. Compare removal without training, recovery under the old recipe, and equal-budget retuning against the original model. A poor result after tuning does not alone identify lost expressivity rather than inadequate optimization.

### 6.3 Change angular degree or width

Increasing $L$ allows richer geometric information to travel to the next layer; increasing $\ell_{\max}$ enriches the local angular basis. Reducing $L$ while retaining higher-degree local basis functions can preserve angular correlations in scalar messages. Reducing $\ell_{\max}$ directly removes those basis functions. These modifications answer different bottlenecks.

For a clean comparison, rebuild the path lists and initialize the changed architecture from scratch using §5. Keep the same data/targets and evaluate a small declared learning-rate set under equal update and tuning budgets. Recompute radial output dimensions and coefficient tensors; do not reshape a checkpoint solely by element count.

For an optional width expansion with exact initial preservation, retain old channels as a block. Keep the old-to-old effective linear maps and all old readout paths unchanged, including their normalization. Initialize new channels independently, allow old-to-new maps, set every new-to-old map and every readout coefficient using a new channel to zero. Products remain channelwise, so new channels cannot reach the old computation through a hidden cross-channel product. Zero output couplings receive gradients from nonzero new features first; new internal parameters learn after those paths open. Copy old state by semantic channel identity and create new state at age zero. A library that rescales old weights when width changes requires compensation; otherwise the preservation claim fails.

For width reduction, select a declared channel subset consistently across embedding, radial paths, products, updates and readouts, or initialize a smaller student and distill. Neither guarantees preserved outputs. Diagnose whether the bottleneck lies in species compression, angular path coverage or optimization before treating every loss as insufficient width.

### 6.4 Add or remove layers

Additional layers extend the graph receptive field. They do not merely duplicate the effect of a higher local correlation order. To add a correction to a trained model, keep every original layer and readout, including its final nonlinear readout. Feed its final features into a new message layer and a new scalar readout, then add that site's correction to the energy sum. This is a residual energy extension of MACE, not the canonical rule that only the new last layer has a nonlinear readout.

Initialize the new message layer normally and the new readout's final linear map to zero, with its hidden map random. This preserves old energy and forces at insertion. The final readout weights can learn at the first update; hidden/new-message parameters receive zero gradient initially and become active as that readout opens. Do not also zero the hidden map, which can prevent the output weights from seeing useful features.

Initially freeze the old network or use a separately selected smaller rate for it. Initialize new optimizer/EMA state and use an explicit short transition schedule selected on validation stability. If unfreezing, start ages for previously absent optimizer states at zero; retain actual accumulated states for merely paused parameters. Monitor correction-energy and correction-force magnitudes, not just total loss. Account for the increased receptive field and force communication before adopting the layer.

Removing a layer also removes its energy contribution and changes all later states. Retrain a shorter model or retain a prefix with a newly trained final readout; compare its immediate, recovered and retuned outputs. P1's two-layer success is evidence for the tested molecules, not a guarantee for larger cells, connected networks or long-range interactions.

### 6.5 Change cutoff, density or periodic boundaries

Changing $r_c$ changes both the neighbor set and every radial basis value through $r/r_c$. Simply loading old radial weights is not function preserving. A conservative extension keeps the complete old energy model and adds a separate longer-cutoff correction branch. Give this branch no species-reference term, no mean shift and no intermediate energy readouts. Its sole final scalar readout has a random hidden map and a zero final linear map, as in §6.4. Thus every new energy output is zero at insertion, even when the branch contains multiple message layers; energy and forces initially match the old model. The final map learns first, followed by its hidden/message parameters. Distill or jointly train it using labels that contain the longer-range effects, with fresh branch optimizer/EMA state and the transition choices in §6.4. This branch increases cost and does not create truly infinite-range interactions.

For a direct cutoff change, retain compatible weights only as an initialization, recompute training-only neighbor statistics and force/energy scales if the data also change, and restart affected optimizer/scheduler state deliberately. Compare fixed versus recomputed normalization so a scale change is not mistaken for additional physical information. Increasing density raises neighbor counts and product magnitudes; inspect their distributions before changing the learning rate.

For periodic cells with row-vector convention, enumerate every image tuple $(i,j,\mathbf n)$ satisfying
$\mathbf d=\mathbf r_j+\mathbf n C-\mathbf r_i$ and $0<\|\mathbf d\|<r_c$, with integer shifts only along periodic axes. Exclude only the same-atom zero-shift edge; keep nonzero self-images. Include all qualifying images, not just a minimum image when the cutoff permits more. Reject singular periodic cells. Store integer shifts, then recompute Cartesian displacements from current coordinates/cell inside the derivative graph.

Periodic images share the base atom's features and parameters. Sum site energies over base-cell atoms once; differentiate through all image displacements to the base coordinates. Rebuild neighbors whenever the current graph is no longer covered. A buffered neighbor list may be used only with a conservative displacement/cell-change bound and the smooth physical cutoff still applied during evaluation.

For stress, introduce a differentiable symmetric strain, transform both row-vector coordinates and cell by the same linear map, recompute shifted displacements, and evaluate the total-energy derivative at zero strain. Use a full three-by-three strain variable, symmetrize it before transforming geometry, and evaluate at zero. Define the virial as the negative strain derivative and stress as the strain derivative divided by positive cell volume. Match dataset signs and tensor ordering before supervision; another convention requires conversion. A concrete supervised extension adds $\lambda_\sigma/(9G)\sum_g\sum_{\alpha,\beta=1}^3(\widehat\sigma_{g\alpha\beta}-\sigma^\star_{g\alpha\beta})^2$ to §5's objective, using full symmetric matrices and a predeclared positive weight in the converted stress units. Six-component storage must be expanded to this convention before averaging. Accumulate graph/component sums over validation and select by the same fixed weighted objective with earlier ties. Training on stress also needs mixed derivatives through the cell geometry. This periodic extension is implementable but was not established by P1's molecular benchmarks.

### 6.6 Change species, targets or training budget

Adding a species requires its embedding row, every receiver-species product/residual row and a reference-energy policy. Initialize new rows independently with the same scale as old rows; copying a chemically related row is a proposed warm start, not evidence of transfer. Copy all existing parameters, statistics and effective normalization unchanged to preserve outputs on structures containing only old species at insertion. State whether the comparison uses the raw or selected EMA model and preserve that same inference state. To preserve that behavior throughout adaptation, also freeze all shared radial networks, channel maps and readouts, as well as old species rows and statistics. A whole-tensor optimizer with masked gradients is insufficient if decay or stored momentum still changes frozen rows: exclude those rows from updates or restore them and their state exactly. Freeze the corresponding old EMA entries too: repeatedly averaging a distinct frozen raw state into an old EMA would still change the deployed model. Update only new-row EMA entries during exact-retention adaptation. New rows start with zero optimizer moments/ages and EMA equal to their initialized values. Allowing shared parameters to fine-tune relinquishes exact continuing preservation; use old-species validation and compare row-only versus joint adaptation. Train on configurations containing the new species; absent species receive no informative gradient. A new species reference energy must not be inferred from test labels.

For point-cloud classification, remove atomic baselines, energy summation and force loss. Mean-pool the final even scalar features over valid points, apply an affine class head and train cross-entropy against graph labels. Initialize the head with independent fan-in-scaled weights and zero bias. Use invariant scalar attributes as inputs, optionally through a scalar embedding network. Retain or fine-tune a compatible encoder only if coordinate units, feature meanings and neighborhood rules are justified. Select the checkpoint by validation classification loss with earlier ties; return class probabilities and the highest-probability class with a fixed lowest-index tie rule.

For a vector target, preserve final degree-one odd-parity channels and linearly mix channels with weights shared across the three components. Sum for an extensive vector or mean for a declared intensive target. Train component mean squared error in the target units; do not reinterpret this unconstrained head as a conservative force. Rebuild the final irrep and path layout and initialize its new maps and optimizer state under §5. Select the vector-only model by global validation component mean squared error with earlier ties and return the three-component vector in its original target units. The old energy readout may remain as a separately supervised branch; in that case declare a fixed positive weight for each target's loss before training and use their same weighted validation sum for selection.

When the number of optimizer updates changes, express warmup and plateau patience in the same update/validation units used by the new schedule. EMA weight $0.99$ refers to updates, so changing batch size changes its sample horizon. A proposed equal-sample-horizon adjustment is $\beta_{\mathrm{new}}=\beta_{\mathrm{old}}^{B_{\mathrm{new}}/B_{\mathrm{old}}}$ for constant batch sizes; it does not preserve the optimizer trajectory. Reset or carry scheduler history explicitly, and keep the validation objective comparable.

For every important modification, compare the converted model before training, the changed model under the old recipe, and its best model under a declared retuning budget. If selection effort differs, give the original model equal tuning opportunity. Inspect energy and force errors separately, per-species and geometric regimes, alongside gradient/activation scales. Training failure, information loss and inadequate labels can coexist.

## 7. Specific limitations and candidate improvements

### Locality excludes some physical interactions

Two separated fragments beyond the graph's receptive field cannot influence each other's predicted energy through the local model. Increasing correlation order does not repair this. A longer cutoff or more layers only enlarges a finite receptive field.

A concrete finite-system augmentation is to predict scalar atomic charge-like coefficients from the invariant features and add a softened pair energy. With known total charge $Q$, define
$q_i=\widetilde q_i+(Q-\sum_j\widetilde q_j)/N$ and
$E_{\mathrm{lr}}=\kappa\sum_{i<j}q_iq_j/\sqrt{r_{ij}^2+a^2}$,
where $a>0$ is a fixed smoothing length and $\kappa$ converts the chosen units. Differentiate the complete energy through both distances and predicted coefficients. This is a proposed model, not the exact Latent Ewald Summation (LES) formulation. R4's existing augmentation uses a different smoothed electrostatic construction and periodic reciprocal-space treatment; the broad idea is already established.

Apply the charge projection and pair sum separately inside each graph, using its own atom count and supplied total charge. Never project over a packed batch or include cross-graph pairs. Use a bias-free linear scalar head on invariant features for $\widetilde q_i$, with independently initialized weights; charges remain differentiable through the graph-local mean.

Do not initialize all charge coefficients to zero for a neutral system: the quadratic energy then has zero derivative with respect to every coefficient. One function-preserving insertion uses $E=E_{\mathrm{old}}+\gamma E_{\mathrm{lr}}$, random charge-head weights and $\gamma=0$. When the initial projected charges produce a nonzero energy sensitivity, the gate can learn first; the charge head starts receiving gradients after it opens. Initialize new gate/head optimizer state at zero age and EMA from their parameter values; use the branch transition and validation comparisons in §6.4.

Check the actual projected charges, not just random weights. If all invariant features yield identical coefficients in a neutral graph, projection makes every charge zero. A nonzero gate does not repair that zero derivative. Supply justified distinguishing invariant information, such as species or richer local geometric features, and rebuild/reinitialize the head if such information exists. If all atoms remain equivalent under the available symmetry-respecting representation, this charge-only extension cannot create a nonzero neutral charge pattern; use a different physical long-range term or obtain the missing information. A known nonzero charge model can be substituted only when independently justified. A small nonzero gate is an explicitly nonpreserving training alternative only after projected charges already supply a nonzero derivative path.

Fit the combined energy to consistent total-energy/force labels and compare with the old model, a fixed-charge correction and a larger local model under matched budgets. Learned charges need not be uniquely identifiable physical charges. The finite-system proposal has quadratic pair cost and does not specify a periodic Ewald solver; periodic use requires a defined reciprocal-space, self-term and boundary convention. That specific extension remains outside this finite-system construction.

### Truncated/compressed features can discard geometry or chemistry

Finite angular degree, order and width cannot be assumed complete. Product order also includes repeated-neighbor terms, so raising an order can alter lower-body content. R1 discusses both completeness assumptions and conditioning from these repeated contributions. More coefficients can worsen conditioning rather than supply independent information.

The implementable responses are the order/angular/width changes in §6, or removing redundant coupling paths. For a concrete preprocessing proposal, first symmetrize each fixed tensor over its input-factor axes, since all factors use the same angular vector. Within one order and output irrep, form the path Gram matrix by summing tensor inner products over every input and output component. Diagonalize this matrix and retain eigenvectors above a declared eigenvalue tolerance. Combine entire coupling tensors with these eigenvectors, using the same combination for every output component. Project old path weights with the transpose of the retained eigenvector matrix. Exact removal of zero directions preserves the polynomial; discarding small nonzero directions is approximate. Keep this basis fixed during training, initialize new reduced coefficients by the projection, and reset their optimizer moments/ages because elementwise Adam state does not transform as a scalar under a general basis rotation. Initialize their EMA from the similarly transformed old EMA. Compare energy, forces and derivative continuity against the unreduced construction before accepting the tolerance. R1 already discusses basis reduction and conditioning; this is an engineering proposal, not a novelty claim. Do not perform separate reductions for individual magnetic components, which can break equivariance.

### Smooth energies do not guarantee reliable dynamics

A smooth, conservative model can still have wrong barriers or unphysical short-distance behavior outside the training range. Numerical integration also introduces error. P1's extrapolation plots are valuable but do not establish long-time stability for arbitrary chemistry.

A concrete finite-system candidate is a fixed pair prior
$E_{\mathrm{rep}}=\sum_{i<j}a_{z_i z_j}(r^0_{z_i z_j}/r_{ij})^{12}f_5(r_{ij}/r^s_{z_i z_j})$,
using the zero-outside envelope in §4.1 and positive, symmetric pair constants $a$, $r^0$ and $r^s$. Here $a$ has energy units and the two radii have length units. Evaluate pairs within each graph, once each; coincident atoms remain invalid. The inverse-power prior is a proposed regularizing model, not an established description of every chemical pair.

Before fitting, declare a finite candidate set of radii covering the short-distance portion of the training geometry and positive energy scales in the reference units. For each candidate, compute its energy and force by differentiation, subtract both from the corresponding training labels, compute residual training statistics, and train the residual MACE. At validation/inference, add the same prior back before computing total errors or outputs. Select with the fixed total-energy/force criterion and earlier ties, while rejecting candidates inconsistent with any available trusted short-distance reference curves. If such reference information is absent, retain the physical validity of the prior as unverified rather than claiming an experimentally supported choice.

The prior constants are fixed, so only the residual parameters have optimizer state; coordinates must still differentiate through both terms. Old weights can initialize the residual model, but adding this prior does not preserve its old output. Reset changed output-statistic/optimizer/EMA state deliberately. Compare with the unmodified model, errors in the original regime and any eventual dynamics observables. A stronger chemically specified prior can replace this mathematical candidate when its required constants and applicable reference physics are available.

### Efficiency depends on the complete workload

Higher-order products shift work from edges to nodes but can exhaust coefficient memory. Fewer layers reduce communication range without making distributed force evaluation communication-free: derivatives of neighboring site energies must reach all contributing coordinates, potentially requiring a larger halo than one site's forward receptive field.

Use sparse contraction plans, species grouping and a fixed local partition with complete forward dependencies and reverse force accumulation. Allegro supplies a nearby strictly local alternative when its representation is adequate. Compare complete force evaluation, peak memory, training mixed derivatives and distributed communication on the target system. P1's small-molecule latency ratio alone is not a deployment forecast. [R3, §II.8; P1, §5.2]

## 8. Remaining gaps and sources

Historical dependency versions, exact per-experiment stopping criteria, exact historical library/path normalizations and every winning run configuration were not recovered. C1 is a contemporaneous inspected snapshot, not proof that it generated each number in P1. Important differences are explicit: displacement orientation, first-layer details, average-neighbor estimation, scaling branch, loss normalization, decay groups and optional training stages.

The report's concrete adaptations are analytical constructions and proposed training procedures. Their implementability does not establish accuracy, stability, throughput or novel scientific contribution. No training data, model checkpoint or simulation environment was needed for document reconstruction.

Sources were inspected on November 10, 2026:

- P1: supplied PDF, [arXiv revision v2](https://arxiv.org/abs/2206.07697v2), §§2–5 and Appendices A.1–A.5.
- C1: [pinned official repository](https://github.com/ACEsuit/mace/tree/017b73199660becf7bf89b5a48ce351c8d2ca978), especially modules/models.py, blocks.py, radial.py, symmetric_contraction.py, loss.py, utils.py; tools/cg.py, train.py; data/neighborhood.py; scripts/run_train.py.
- R1: [ACE completeness, efficiency and stability](https://arxiv.org/html/1911.03550v4), §§3–4 and 8.2.
- R2: [NequIP](https://arxiv.org/abs/2101.03164v3), method identity and historical equivariant-force-field context; detailed comparator settings come from P1.
- R3: [Allegro](https://arxiv.org/html/2204.05249v1), local architecture and scaling discussion.
- R4: [Long-range augmentation framework](https://arxiv.org/html/2507.14302v1), §II and Eq. 3; later evidence, not an original MACE ingredient.
- R5–R6: [e3nn spherical harmonics](https://docs.e3nn.org/en/stable/api/o3/o3_sh.html) and [Wigner tensors](https://docs.e3nn.org/en/stable/api/o3/o3_wigner.html), inspected documentation labeled version 0.5.1. These clarify mathematical conventions, not the historical dependency lock.

## 9. Review status

A document pass does not certify an executable implementation or measured model benefit.
