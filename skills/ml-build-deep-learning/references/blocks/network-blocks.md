# Design a network block

**Contents**

[1. Preserve choices designed to work together](#1-preserve-choices-designed-to-work-together) · [4. Design normalization placement, the shortcut, and the residual scale together](#4-design-normalization-placement-the-shortcut-and-the-residual-scale-together) · [5. Choose the activation and its position](#5-choose-the-activation-and-its-position) · [6. Design dropout and stochastic paths](#6-design-dropout-and-stochastic-paths) · [7. Conditional modulation](#7-conditional-modulation) · [8. Shared blocks](#8-shared-blocks) · [9. Initialize according to parameter role](#9-initialize-according-to-parameter-role) · [10. Assemble a block configuration that can be implemented](#10-assemble-a-block-configuration-that-can-be-implemented) · [11. Check actual behavior and hand the design to training and evaluation](#11-check-actual-behavior-and-hand-the-design-to-training-and-evaluation)

## Starting point

Choose the shortcut, residual scale, normalization placement and initialization together so the intended signal can traverse the block from the first update. Match the widths at addition. When adding a gate, condition or shared branch, state which features produce it, where it acts and which parameters receive gradients at initialization. Verify on a representative batch before changing global training settings.

## 1. Preserve choices designed to work together

| Situation | Starting point |
| --- | --- |
| Using pretrained weights | Retain their block structure, normalization positions, activation variants, numerical settings, and parameter state. |
| Reproducing an established model | Start with its complete block configuration, then change a component for a specific reason. |
| Designing a conventional block from scratch | Choose a combination whose behavior can be explained and checked. |
| Using a special normalization-free or residual initialization method | Adopt the associated settings together. |
| Changing one component of an existing block | Check affected statistics, residual scales, initialization, and behavior during training and prediction. |

An activation change can invalidate initialization assumptions. Moving normalization can change the direct residual path. Adding dropout alters the distribution seen by later normalization. Account for these dependencies together.

## 4. Design normalization placement, the shortcut, and the residual scale together

### 4.1 Locate normalization relative to addition

For a block with matching input and output shapes:

| Form | Computation | Behavior |
| --- | --- | --- |
| Pre-Norm | $y=x+F(\mathcal N(x))$ | The shortcut carries $x$ directly and the branch receives a normalized input. |
| Post-Norm | $y=\mathcal N(x+F(x))$ | Normalizes the sum. |
| Preactivation convolutional block | Normalization and activation precede individual convolutions. | Specify each location. A single “Pre-Norm” label is insufficient. |

One preactivation residual branch takes the form

$$
y=x+W_2\,\sigma\!\left(\mathcal N_2\!\left(W_1\,\sigma(\mathcal N_1(x))\right)\right),
$$

where $W_1,W_2$ are convolutional or linear maps, $\sigma$ the activation, and $\mathcal N_1,\mathcal N_2$ the two normalizations. Pre-Norm and Post-Norm change gradient propagation at initialization. Research supports Pre-Norm in the settings examined. Stability and the need for learning-rate warmup still depend on the network and training setup. [Xiong et al.][r7]

In a Pre-Norm stack the shortcut passes between blocks without normalization. Many designs add a final normalization after the last block and before the head. Record it and check, as in [Section 2.6](normalization.md#26-check-whether-normalization-removes-information-the-task-needs), whether it removes amplitude information the earlier shortcuts preserved.

| Situation | Starting choice |
| --- | --- |
| Pretrained model | Preserve placement. |
| Conventional Transformer from scratch without a specific recipe | Consider Pre-Norm. |
| Established Post-Norm recipe | Retain its initialization and training requirements. |
| Residual convolutional neural network (CNN) | Locate each convolution, normalization, activation, and stage transition. |
| Deep residual model without activation normalization | Adopt the corresponding residual scaling and initialization together. |

### 4.2 Match the shortcut in shape and meaning

| Situation | Decision |
| --- | --- |
| Input and output match in shape and meaning. | Can the shortcut be the identity? |
| Channel width changes. | Which projection should the shortcut use? |
| Spatial or sequence resolution changes. | How does the shortcut sample, and how do its positions align with the main branch? |
| The block has preactivation. | Does the projection receive the original or preactivated input? |
| Shapes agree but positions mean different things. | Is elementwise addition valid? |

An identity shortcut gives information and gradients a direct path. Specify any operation after addition as well. [He et al., *Identity Mappings in Deep Residual Networks*][r8]

With $F(x)=0$, the sum is $S(x)$. The whole block is the identity only when $S(x)=x$ and subsequent operations leave it intact. With an identity shortcut, Post-Norm still returns $\mathcal N(x)$ when the branch is zero. A projection shortcut returns projected inputs at the sum. Avoid in-place operations that mutate a tensor the shortcut needs to preserve.

### 4.3 Select the residual scale

| Form | Effect | Specify |
| --- | --- | --- |
| Fixed $\alpha=1$ | Adds the branch at its original magnitude. | A conventional starting configuration. |
| Smaller fixed scale | Limits the branch's contribution throughout training. | Relationship to depth, branch count, and initialization. |
| Learned scalar | Scales the whole branch together. | Initial value and any sharing across layers. |
| Learned per-channel scale | Scales each channel independently. | Parameter shape, broadcast axes, initial value. |
| Condition-generated scale | Changes contribution per sample or position. | Condition, granularity, effective initial value. |
| Bounded gate such as sigmoid | Restricts the multiplier to a range. | Actual gate value after transforming the raw parameter. |

ReZero initializes a residual gate to zero. LayerScale uses near-zero learned channel scales. Fixup combines a set of initialization and parameter choices. Each is a coordinated design. Combining individual settings from several recipes requires its own justification. Without a matching design, there is no general reason to assign $1/\sqrt L$ or another small constant to every model. [ReZero][r9] · [CaiT and LayerScale][r10] · [Fixup][r11]

## 5. Choose the activation and its position

For an ordinary hidden layer, start with an established choice for the architecture. Make activation a comparison when there is a specific change or evidence worth testing. Activation choice usually has a less direct link to the task than a choice such as convolution for local relationships. Small datasets, overfitting, or the presence of negative inputs alone do not reliably identify the better activation.

### 5.1 Choose a starting activation for an ordinary hidden transformation

| Situation | Starting choice | Reason and tradeoff |
| --- | --- | --- |
| Pretrained model or established architecture for a similar task | Keep its activation and feed-forward network (FFN) form. | Preserve the configuration unless there is a reason to change it. |
| Ordinary multilayer perceptron (MLP) or CNN from scratch | A rectified linear unit (ReLU), or a choice from a credible reference. | Establishes a clear baseline and leaves comparison resources for better-motivated structural or size changes. |
| Ordinary Transformer FFN from scratch | A Gaussian error linear unit (GELU), or the sigmoid linear unit (SiLU) in an established recipe. | An implementable starting point without trying every function. |
| Local improvement to an existing block | Consider SiLU, GELU, leaky ReLU, or parametric ReLU (PReLU) when similar tasks provide evidence. | Small modification. Task experience determines whether it merits a trial. |
| Willing to redesign the FFN and reallocate width and compute | A GELU-gated or Swish-gated linear unit (GEGLU or SwiGLU). | Compare a different way of transforming features, including its cost. |
| Platform restricts operators, latency, or deployment tooling | A well-supported operator with evidence on that platform. | Deployment can narrow the choices. Measure end-to-end speed. |

The smoothness of GELU and SiLU alone does not predict general gains. Swish improved particular models on particular tasks. Similar results or experience can motivate a trial. [Swish][r12]

GEGLU and SwiGLU change the FFN structure. They add a projection and a multiplicative interaction, so even at the same hidden width their parameter and compute budgets differ from an FFN with a simple activation replacement.

### 5.2 Let functional requirements narrow the choices

| Required computation | Candidate | What determines the choice |
| --- | --- | --- |
| A gate represents control between 0 and 1. | Sigmoid or another gate with the required range. | Meaning of the control. |
| An intermediate state must stay between $-1$ and $1$. | Hyperbolic tangent (tanh) or a suitable parameterization. | Required state range. |
| The task supervises or uses higher input derivatives. | A sufficiently smooth activation and computation path. | The network must supply meaningful derivatives as well as values. |
| Rotation equivariance or another structural law must hold. | A representation-compatible nonlinearity or scalar gate. | The feature transformation law. |
| A self-normalizing feed-forward network has been chosen. | Use the scaled exponential linear unit (SELU) recipe together. | Self-normalization depends on the whole design. |

For equivariant features, the representation determines which nonlinearities are allowed. SELU similarly relies on conditions outside the activation itself.

### 5.3 Choose activations at three separate locations

1. Inside a branch's hidden layers.
2. After the branch's last projection.
3. After the residual addition.

For example,

$$
y=x+F(x)
$$

and

$$
y=x+\operatorname{ReLU}(F(x))
$$

allow different local corrections. The latter can only add an elementwise nonnegative correction to $x$. Choosing ReLU inside a branch leaves the exit activation as a separate decision. An activation directly after a zero-initialized final map can also determine whether learning starts. See [Section 9.4](#94-check-local-gradients-under-zero-initialization).

### 5.4 A gated FFN changes structure and cost

An ordinary FFN takes the form

$$
F(x)=W_2\,a(W_1x).
$$

A gated FFN takes the form

$$
F_{\mathrm{gate}}(x)=W_o\left[a(W_gx)\odot(W_vx)\right].
$$

Here $x$ is one position's input vector and $a$ is the activation. The ordinary FFN has maps $W_1,W_2$. The gated FFN has two input maps $W_g,W_v$ and an output map $W_o$. Gated linear units (GLUs), GEGLU, and SwiGLU differ in their gate nonlinearities. GEGLU and SwiGLU gate values can fall outside $[0,1]$. [GLU Variants][r13]

With input and output width $d$, ordinary hidden width $m$, and biases omitted,

$$
P_{\mathrm{FFN}}\approx2dm.
$$

With gated hidden width $m_g$,

$$
P_{\mathrm{gate}}\approx3dm_g.
$$

Matching the main weight matrices therefore gives

$$
m_g\approx\frac23m.
$$

This estimate applies to the two feedforward designs above. When comparing network sizes, [choose which width to hold fixed](../backbone/network-size.md#43-distinguish-transformer-width-ffn-width-and-head-count) so the comparison answers the intended question.

### 5.5 Check the whole computation for special constraints

**Higher derivatives.** An MLP that takes coordinates directly and uses only affine maps and ReLUs is piecewise linear. Its second derivatives vanish almost everywhere. Nonlinear input transforms, such as Fourier features, require a new analysis of the composite function.

**Equivariant features.** Applying a componentwise nonlinearity to arbitrary vectors or tensors can violate their transformation law. Choose operations allowed by the representation, such as suitable scalar gates. Scalars can also have parity constraints. [e3nn Gate][r14]

**SELU.** Use the associated initialization, and consider AlphaDropout if random regularization is needed. Replacing the activation alone does not establish the conditions for self-normalization. [Self-Normalizing Neural Networks][r15]

### 5.6 Compare only candidates with a reason to try them

1. Start with the pretrained choice, a credible reference, or the starting configuration in [Section 5.1](#51-choose-a-starting-activation-for-an-ordinary-hidden-transformation).
2. Add a candidate when similar tasks benefited, the aim is to redesign the FFN, or deployment requires it.
3. Compare one clear change at a time. Separate ordinary activation substitution from a gated FFN redesign.
4. Use full-model results to decide. Activation curves or gradients for negative inputs may explain a difference without being prerequisites to selection.

## 6. Design dropout and stochastic paths

Random perturbations affect block computation, feature distributions, and residual paths. Specify what changes, where, the mask-sharing rule, and the starting probabilities. The training chapter handles schedules and the evaluation chapter judges benefit.

### 6.1 Decide whether dropout serves a purpose

Dropout should address a generalization need or come from an established recipe. An MLP, attention layer, or residual block can operate without it.

| Situation | Starting judgment | Reason |
| --- | --- | --- |
| Pretrained model or credible recipe for a similar model | Keep the existing settings initially. | Preserve the combination of block structure and training setup before adapting it. |
| New model with no reference or clear regularization need | Start without dropout. | Establish a baseline with fewer influences on fitting. |
| Limited data, high trainable capacity, similar tasks prone to overfitting | Plan a mild dropout candidate. | Experience or the data-to-capacity conditions can motivate regularization before training finishes. |
| Good training fit while validation quality stagnates or falls | Consider adding or adjusting dropout. | The observed generalization gap gives a direct motivation. |
| Poor training fit or unstable optimization | Usually address fitting or optimization first. | More perturbation can make learning harder. |
| Strong augmentation, weight decay, or other regularization | Judge incremental benefit. | Methods can work together, but their combined strength can restrict learning. |
| Stable validation with no clear dropout benefit | Keep the simpler configuration. | Additional regularizers need to earn their place. |

Judge fit and validation on comparable terms. The numerical gap between training and validation loss alone is insufficient.

### 6.2 Choose the type of perturbation

Use the block structure, the behavior to change, and the perturbation it can tolerate.

| Method | When to consider it | When to deprioritize it | Benefit and cost |
| --- | --- | --- | --- |
| Elementwise dropout | Hidden MLP or FFN features need regularization with a small change to the existing block. | Poor training fit, narrow features with little redundancy, or sufficient existing regularization. | Simple hidden-layer candidate. More noise can require additional training to recover the original fit. |
| Channel dropout | Complete convolutional feature maps should be perturbed and scattered deletions may be weak. | Few channels or essential functions concentrated in a handful of channels. | Directly perturbs whole features and can substantially reduce effective training capacity. |
| DropBlock | A vision model needs stronger spatial regularization and more distributed evidence. Removing individual elements leaves local substitutes. | Highly localized essential evidence, little spatial information, or sufficient occlusion augmentation. | Contiguous regions fit spatial structure. Large blocks or rates can make samples too difficult. |
| Attention-weight dropout | A comparable Transformer recipe supports it, or the intended regularization acts on position-to-position interactions. | The architecture alone is the rationale, or a few critical links cannot tolerate strong perturbation. | Changes aggregation directly. Its effect differs from FFN dropout. |
| DropPath or stochastic depth | A deep residual CNN or Transformer has many repeated blocks. Regularize branch use during training and retain the full prediction network. | Shallow networks, critical computation concentrated in few branches, or no residual bypass. | Perturbs a whole residual branch. Match its strength to depth and the recipe. |
| AlphaDropout | A SELU self-normalizing network requires random regularization. | Ordinary ReLU, GELU, or SiLU models, or no need for a random perturbation. | Designed to preserve the associated statistical properties. |

**1. Why consider channel dropout or DropBlock in convolutional feature maps?** Neighboring locations often contain similar evidence. A few scattered deletions can leave local substitutes intact. Channel dropout perturbs an entire map and DropBlock a contiguous region. Experience on similar tasks can justify listing either candidate. [PyTorch Dropout2d][r16] · [DropBlock][r19]

**2. Attention dropout needs its own reason.** It perturbs aggregation weights after softmax. FFN dropout acts inside a position's representation. Dropout after the residual branch projection acts elsewhere again. Inherit a credible recipe or start at one justified location. Giving attention, the FFN, and the output projection the same probability simultaneously makes their effects harder to interpret. [PyTorch scaled dot-product attention][r17]

**3. The residual path motivates DropPath.** A shortcut can bypass a perturbed branch. Depth alone does not require stochastic depth. The original algorithm actually bypassed layers. An implementation that first evaluates the branch and then masks it already incurred its main cost. [Stochastic Depth][r18]

**4. SELU leaves regularization optional.** First choose a self-normalizing architecture, then decide whether it needs random regularization. If it does, consider its companion AlphaDropout, designed to preserve the relevant statistics.

### 6.3 Specify what the mask removes

| Method | Perturbed unit | Specify |
| --- | --- | --- |
| Elementwise dropout | Individual feature element. | Independent and shared axes. |
| Channel dropout | A sample's entire feature channel. | Channel axis and mask shape. |
| DropBlock | Contiguous region of a feature map. | Region size, sampling, boundaries, and actual retention fraction. |
| Attention-weight dropout | Post-softmax weight. | Sharing across heads, queries, and keys. |
| DropPath or stochastic depth | Entire residual branch output. | Per-sample or shared-batch mask and per-layer probabilities. |
| AlphaDropout | Perturbation designed for self-normalization. | Compatibility with SELU, input statistics, and initialization. |

DropBlock perturbs a connected spatial area. Stochastic depth perturbs a branch. In torchvision, `"batch"` randomly zeroes the entire input while `"row"` zeroes selected samples. [DropBlock][r19] · [torchvision stochastic depth][r20]

Write the mask shape. Per-channel masking for $[B,C,H,W]$ can use $[B,C,1,1]$. Keeping or dropping a sequence feature across all positions in $[B,T,D]$ can use $[B,1,D]$. To drop a whole branch independently per sample, broadcast over every axis except the batch. Check the actual axes for `Dropout1d` and `Dropout2d`.

### 6.4 Specify training scaling and prediction behavior

Ordinary inverted dropout during training is

$$
D_p(z)=\frac{m}{1-p}\odot z,\qquad m_i\sim\operatorname{Bernoulli}(1-p),
$$

where $z$ is the representation, $0\le p<1$ the drop probability, and $m$ a binary mask shared along the specified axes. Ordinary dropout is the identity in evaluation mode. [PyTorch Dropout][r21]

For a fixed element $z_i$,

$$
\mathbb E[D_p(z_i)\mid z_i]=z_i,
$$

$$
\operatorname{Var}[D_p(z_i)\mid z_i]=\frac{p}{1-p}z_i^2.
$$

Scaling preserves the conditional mean of this operation and changes its variance. Sharing a mask also changes correlation between elements. The full nonlinear network need not give equivalent training and prediction behavior.

### 6.5 Place perturbations relative to residual addition and normalization

A common starting point is

$$
y=S(x)+\alpha\,D_p(F(x)),
$$

which preserves the shortcut and perturbs the branch. In

$$
y=D_p\!\left(S(x)+\alpha F(x)\right),
$$

dropout also perturbs the shortcut and its gradient path. An established architecture may do this deliberately. Specify its purpose.

| Combination | Check |
| --- | --- |
| Dropout and batch normalization (BN) | Do BN running statistics reflect a perturbed distribution that changes at prediction? |
| Dropout and layer normalization (LN) or group normalization (GN) | How does the mask change current-input statistics? |
| Dropout directly before mean-centering normalization | Elements set to zero can become nonzero. |
| DropPath and residual scaling | Is the kept-branch multiplier $\alpha/(1-p)$? |
| Several dropout sites | Does combined noise become excessive or redundant? |
| Perturbations of equivariant features | Is the mask shared over each whole representation unit? |

Follow the computation path. Placing dropout after one normalization can still change the distribution at a later BN layer. [Li et al., variance shift with dropout and BN][r22]

### 6.6 Specify what attention dropout changes

A common computation is

$$
A=\operatorname{softmax}(L),
$$

$$
O=D_p(A)V,
$$

where $L$ contains attention logits, $A$ the post-softmax weights, $V$ the value vectors, and $O$ the aggregate. Weight dropout perturbs interactions. Causal and padding masks are still needed for access restrictions. In one stochastic forward pass the rows of the perturbed weights need not sum to 1. Dropout after the output projection acts at a separate location.

Function calls may require an explicit mode. PyTorch's `scaled_dot_product_attention` uses the `dropout_p` it receives. For prediction, supply zero. Calling the enclosing module's `eval()` does not rewrite the argument. [PyTorch scaled dot-product attention][r17]

```python
dropout_p = self.p if self.training else 0.0
```

### 6.7 Check whether DropPath actually skips branch computation

Consider this order of operations:

```text
Evaluate F(x).
Apply DropPath to the result.
```

The branch work has already occurred. To save it, the execution path must bypass the branch. Functional calls also need the correct mode. The torchvision `stochastic_depth` function defaults `training` to `True`. Pass the module's `self.training`. Record per-layer probabilities or the exact depth-dependent formula. Schedules that vary with training progress belong in the training chapter. [torchvision stochastic depth][r20]

### 6.8 Select starting probabilities

| Situation | Starting point |
| --- | --- |
| Reproduce an established architecture. | Keep the type, position, mask, and probability. |
| Use a pretrained model. | Check the original and fine-tuning settings. |
| Start from scratch without a reference. | $p=0$ provides a clear baseline. |
| Compare mild elementwise perturbation. | Try $p=0.1$ against $p=0$. |
| Use DropPath or DropBlock. | Specify their own parameters separately from elementwise dropout. |
| Clear underfitting or ineffective optimization. | Check training and block behavior before deciding whether perturbation helps. |

A single “standard dropout” across all locations obscures what was chosen.

## 7. Conditional modulation

When the backbone uses a condition to modulate a block, specify how it works with normalization, residual connections, and initialization. Modulation lets a shared network process features differently under different conditions. An image restoration network operating at several noise levels may need to preserve different details, use different features, or apply corrections of different sizes. Modulation brings those choices into the intermediate blocks. If the existing condition input already meets the task requirement, additional modulation is optional.

### 7.1 Choose a starting design from the condition

| Task condition | Starting design | Reason and tradeoff |
| --- | --- | --- |
| One backbone should emphasize different features for different device states, tasks, or global noise levels. | Generate per-channel scales and offsets for hidden features ([Section 7.2](#72-decide-whether-to-change-feature-processing-or-branch-contribution) A). | Adds condition-dependent processing within a shared backbone, usually more compact than separate backbones. |
| The condition mainly controls how much correction one branch contributes. | Use a conditional gate or scale on the residual branch ([Section 7.2](#72-decide-whether-to-change-feature-processing-or-branch-contribution) B). | Controls its contribution directly. |
| A condition is global to a sample or varies by position. | Choose granularity to match its scope ([Section 7.3](#73-match-modulation-granularity-to-the-condition)). | Preserves the structure of the condition. |
| Several blocks use the same condition. | Share its encoding and give each block a small map to its own parameters ([Section 7.4](#74-reuse-the-condition-encoding-across-blocks-while-allowing-different-responses)). | Reuses condition processing while allowing different responses. |
| Add conditioning to an existing model while preserving its initial behavior. | Start new modulation at a neutral setting and any new residual correction at zero or a small contribution ([Section 7.5](#75-specify-the-modulation-parameterization)). | Limits initial interference with existing computation. |

A global noise level and a per-pixel noise map already suggest different controls.

### 7.2 Decide whether to change feature processing or branch contribution

#### A. Change how the condition affects feature processing

Use

$$
\tilde z=\gamma(c)\odot z+\beta(c),
$$

where $z$ is a hidden representation, possibly after existing normalization, $c$ an available condition representation, and $\gamma(c),\beta(c)$ its generated scale and offset. The modulated features $\tilde z$ feed the next computation. Feature-wise linear modulation (FiLM) lets the same downstream layers receive condition-dependent features. A restoration model can apply different channel gains at different noise levels before another convolution or FFN. [FiLM][r23]

The scale changes relative contributions and the shift changes the baseline. Their effects depend on subsequent mixing and nonlinearities, so the two terms need no fixed interpretation as feature selection and domain adaptation. Modulation after existing normalization can preserve a conditional change that a following normalization would attenuate, such as a common offset removed by centering. Per-channel modulation before normalization can still have an effect.

#### B. Change the contribution of an existing branch

For equal input and output shapes, use

$$
y=x+\alpha(c)\odot F(x),
$$

where $x$ is the input, $F(x)$ the existing branch's correction, $\alpha(c)$ the conditional branch scale, and $y$ the output. A scalar gate can strengthen or weaken the whole update. Consider a per-channel gate when output channels require different control.

| Intended change | First candidate |
| --- | --- |
| Feature processing within the branch | Feature modulation. |
| The contribution of the branch output | Residual gate. |
| Both vary with the condition | Combine them and state each one's purpose. |

### 7.3 Match modulation granularity to the condition

| Scope | Starting setting | Purpose |
| --- | --- | --- |
| One global condition per sample | Generate one set of per-channel parameters shared over positions. | Consistent control throughout the sample. |
| Different conditions at different positions | Generate channel parameters for each position. | Preserve local condition differences. |
| Only the strength of a whole branch varies | Generate one branch scale per sample. | Express overall update strength with few degrees of freedom. |

For a known image-wide noise level, start with global per-channel modulation. For a local noise map, per-position modulation has a direct use. When only a whole correction's strength matters, separate gates for every channel and position are unnecessary. Finer control increases generated tensor size and computation, though a shared generator's parameter count need not grow proportionally with position count. Use per-position control when local differences matter.

### 7.4 Reuse the condition encoding across blocks while allowing different responses

Encode a common condition once. Use a small map in each block to generate its scales, shifts, or gates. This avoids replicating a full condition encoder and lets layers respond differently. Channels at different depths can have different meanings. Sharing all modulation values imposes a stronger constraint than sharing the condition representation. Share some maps too if parameter budget or evidence of similar responses justifies it. Partial sharing is an option.

### 7.5 Specify the modulation parameterization

#### 1. Choose a direct scale or a scale increment

Two common forms are

$$
\gamma(c)\odot z
$$

and

$$
(1+s(c))\odot z,
$$

where $s(c)$ is a scale increment. With bias and no extra range constraints, the usual parameterizations can express the same scale values. With $1+s(c)$, initializing the new map to zero preserves the original amplitude. For example, the Diffusion Transformer (DiT) uses $z\odot(1+s)+b$ and initializes the map generating modulation parameters to zero in its adaptive layer normalization with zero initialization (adaLN-Zero). This is a choice of parameterization and starting behavior. [DiT implementation][r24]

#### 2. Decide whether to retain a normalization layer's static affine

| Situation | Starting setting |
| --- | --- |
| Add modulation to a pretrained model. | Preserve existing scales and offsets and add a neutral conditional correction. |
| Reproduce an adaptive layer normalization (AdaLN) design. | Inherit its static affine choice. |
| Design a fully conditional affine from scratch. | Let the condition map supply scale and offset directly for a simpler definition. |
| Distinguish shared base behavior from conditional corrections. | Keep a base affine and learn conditional increments. |

The DiT implementation disables static affine parameters in the base LN and supplies modulation through the condition map. Its choice belongs to that design. [DiT implementation][r24]

#### 3. Choose gate ranges from their meaning

| Meaning | Range choice |
| --- | --- |
| Retention fraction, or control between no update and a full update | Use a bounded gate, for example in $[0,1]$. |
| The condition can amplify or attenuate a branch. | Allow values above 1 when needed. |
| The correction direction may reverse. | Allow negative values when needed. |
| A general conditional scale without specific range semantics | Start with the reference parameterization. |

Each range restriction expresses an assumption about the task.

#### 4. Set the initial effect of a new path on existing behavior

- After existing features, initialize new modulation to `scale=1` and `shift=0` to preserve those features.
- For a new residual correction, zero initial contribution can preserve the existing model.
- Zeroing a gate on a residual branch already used by the pretrained model disables existing computation and will usually change its behavior.
- A new normalization can change the representation even if the new modulation is neutral.

## 8. Shared blocks

A backbone may call one block repeatedly through cross-layer sharing, recurrent unrolling, or a common encoder for several inputs. Decide which parts remain identical and which may differ. Sharing can enforce the same processing rule, or it can save parameters while different calls perform different roles. These purposes can lead to different designs.

### 8.1 Choose what to share

| Purpose or requirement | Starting point | Reason and tradeoff |
| --- | --- | --- |
| Different calls should apply the same rule, as for similar inputs to one encoder. | Share the full block if conditions match and statistics are suitable for sharing. | Preserves a common function without adding parameters merely for different call sites. |
| Save parameters while stages retain distinct adjustments. | Share the main transformation and keep separate normalization affine parameters. | A few scales and offsets can express stage differences. The complete block functions can then differ. |
| The transformation is reusable, but stages or input types need different prediction statistics. | Share the transformation and maintain separate BN running statistics for identified stages or types. | Uses the appropriate distribution estimate. Prediction must know which set to select. |
| Several blocks should respond differently to the same condition. | Share the condition encoder and retain small independent maps ([Section 7.4](#74-reuse-the-condition-encoding-across-blocks-while-allowing-different-responses)). | Reuses the encoding and preserves different responses. |
| Existing shared architecture with no special stochastic process | Resample ordinary dropout at each call. | Shared parameters need no cross-call mask state. |
| A recurrent or repeated-computation recipe requires consistent random features during one sequence. | Reuse the mask over the scope specified by that recipe. | Preserves the intended random process. |
| The block must support a variable number of calls. | Prefer rules independent of a fixed call index, or inherit a defined extension rule. | A few position-specific parameters alone may not extend to more calls. |

Choose sharing according to which behavior should match and which differences the task needs.

### 8.2 Share the main transformation and give stages their own affine parameters

Reuse a large linear map, convolution, or attention projection while allowing each stage to adjust its feature scales and offsets through normalization. This limits parameter duplication and retains a small amount of stage-specific capacity.

| Purpose | Starting choice for the normalization affine |
| --- | --- |
| Identical processing rule across calls | Share it with the block. |
| Save parameters while allowing small stage differences | Consider independent affine parameters. |
| No clear stage differences and full sharing works | Keep it shared. |
| Stages need different main computations | Revisit the scope of sharing in [Chapter 4](../backbone/backbone-selection.md#starting-point). A few affine parameters may be inadequate. |

Different task roles can justify testing separate affine parameters. Decide from complete-model results. LN, GN, and RMSNorm ordinarily lack BN-style running means and variances. Each call computes statistics from its own inputs, so different input statistics alone do not require copies of LN. The affine parameters are a separate choice.

### 8.3 Share the main transformation and keep separate BN statistics

Independent affine parameters let locations learn different scales and offsets. Independent running statistics let them use different estimates of mean and variance at prediction. When one transformation handles two known input types or stages with different distributions, a single running estimate is a mixture used at all those sites. Separate estimates can address this mismatch.

| Situation | Starting point |
| --- | --- |
| Calls serve similar roles with similar sources and statistics. | Share BN and its running statistics. |
| Identifiable stages or types have evidence for distinct prediction statistics. | Share the main map and maintain separate statistics. |
| Input type is unknown at prediction. | Avoid a scheme that requires its label to select statistics. |
| Call count varies. | Specify statistics that extend beyond the fixed positions seen in training. |

When a BN layer tracking running statistics is called several times in training, each call normalizes using its own input and updates the same running estimates in sequence. Prediction uses the common estimates. Those calls do not automatically concatenate their inputs into one batch for the training mean and variance. [PyTorch BatchNorm1d][r2]

### 8.4 Share masks only when the stochastic process calls for it

#### Default case. Resample at each call

Reusing an ordinary dropout module still samples a new training mask on each forward call. Shared weights define which learned parameters recur. The mask defines the perturbation on a particular training call. These are independent decisions. [PyTorch Dropout][r21]

#### Special case. Keep the same random subset during a sequence

Some recurrent dropout recipes reuse the mask throughout one sequence so all time steps see the same random feature subset. Reuse it only for the specified interval, such as a sequence, and resample according to the recipe across examples and training calls. [Gal and Ghahramani, variational recurrent dropout][r25]

A shared DropPath decision across repeated calls can bypass the whole branch for one sample throughout that segment. This differs from retaining a random feature subset and needs its own structural rationale.

### 8.5 Weigh the benefits and costs of sharing

Sharing reduces trainable parameters, weight storage, and associated optimizer state. ALBERT uses cross-layer sharing to control parameter growth with depth. [ALBERT][r26]

| Desired improvement | Direct effect of sharing |
| --- | --- |
| Parameter count, weight storage, optimizer state | Usually reduced. |
| Forward computation and runtime | Repeated calls still execute. Measure actual savings. |
| Peak training device memory | The parameter component may fall. Each call may still need saved activations, so the peak need not fall proportionally. |

Sharing restricts what different locations can learn independently. Its effect on generalization depends on the task. Separate normalization affines, running statistics, or small condition maps can retain meaningful differences while preserving most of the parameter savings.

## 9. Initialize according to parameter role

Initialization should give the actual computation a suitable starting function and gradient path. A rule applied to every linear or convolution layer can overwrite necessary exceptions.

### 9.1 Identify what the parameter does

| Role | Starting principle |
| --- | --- |
| Linear map or convolution before ReLU | He (Kaiming) initialization is a motivated starting point. |
| Map before leaky ReLU | Match initialization gain to the actual negative slope. |
| Ordinary linear projection | Xavier (Glorot) initialization or the reference implementation. |
| GELU, SiLU, or gated FFN | Use a comparable architecture's recipe. Check before adopting ReLU gain. |
| Ordinary normalization affine | Usually scale 1 and offset 0. |
| Final residual projection | Choose ordinary, small, or zero initialization jointly with the gate and final activation. |
| Gate, temperature, or scale | Initialize for its effective value after transformation. |
| Recurrent or specialized dynamics parameters | Preserve their specific initialization. |
| Pretrained parameters and state | Preserve loaded values. |
| Shared parameters | Initialize each actual parameter object once. |

Xavier and He initialization follow different analyses of signal propagation and nonlinearities. Match the assumptions to the map. [Glorot and Bengio][r27] · [He et al.][r28]

### 9.2 Account for fan, gain, and matrix orientation

For zero-mean weights, Xavier commonly uses

$$
\operatorname{Var}(W)=g^2\frac{2}{\operatorname{fan}_{\mathrm{in}}+\operatorname{fan}_{\mathrm{out}}}.
$$

The forward-preserving He form uses

$$
\operatorname{Var}(W)=\frac{2}{\operatorname{fan}_{\mathrm{in}}}.
$$

For leaky ReLU with negative slope $a$,

$$
\operatorname{Var}(W)=\frac{2}{(1+a^2)\operatorname{fan}_{\mathrm{in}}}.
$$

Fan-in counts connections entering one output unit, and fan-out the output connections from one input. The additional gain is $g$. Using fan-in or fan-out targets forward or backward magnitude, respectively, under the relevant assumptions. Use the actual matrix orientation. PyTorch's initialization convention assumes `x @ W.T` with weight shape $[\operatorname{fan}_{\mathrm{out}},\operatorname{fan}_{\mathrm{in}}]$. A custom `x @ W` needs the corresponding orientation during initialization. [PyTorch initialization][r29]

For packed parameters, specify which matrices are initialized as units. One orthogonal initialization on a $4H\times H$ matrix differs from separate orthogonal initializations on four $H\times H$ gate matrices.

### 9.3 Normalization leaves initialization important

Initialization still affects the distribution entering activations, the scale of attention logits, gate saturation, the relative magnitudes of the residual branch and shortcut, initial gradient sizes and directions, and the effect of $\epsilon$ at low variance. Include those effects in the design even if normalization follows.

### 9.4 Check local gradients under zero initialization

Consider

$$
y=x+\alpha F_\theta(x)
$$

with branch parameters $\theta$ and loss $\mathcal L$. Let

$$
g=\frac{\partial\mathcal L}{\partial y}.
$$

For a scalar gate,

$$
\frac{\partial\mathcal L}{\partial\alpha}=\langle g,F_\theta(x)\rangle,
$$

$$
\frac{\partial\mathcal L}{\partial\theta}=\alpha\left(\frac{\partial F_\theta(x)}{\partial\theta}\right)^{\!\top}g.
$$

| Initial state | Local gradient |
| --- | --- |
| $\alpha=0,\ F_\theta(x)\ne0$ | The branch parameters receive no gradient through this path at first. The gate can receive one. |
| $\alpha\ne0,\ F_\theta(x)=0$ | The cause of zero matters. With a zero final projection, nonzero incoming features and an effective upstream gradient can give that projection a gradient, while earlier branch parameters initially receive none through it. |
| $\alpha=0,\ F_\theta(x)=0$ | This path gives zero gradient to both gate and branch parameters. |

Check before combining a zero gate and a zero terminal projection. Does an activation after the zero output block gradients there? If the final normalization scale is zero, which parameters update first? Do other paths supply gradients? These statements concern the specified local computation.

### 9.5 Determine bias redundancy from the axes and state

A preceding bias can disappear under normalization if it adds a common offset within the statistical set.

| Combination | Judgment |
| --- | --- |
| Convolution immediately followed by BN using its corresponding training statistics | Channelwise constant bias cancels under mean subtraction and can usually be omitted. |
| Biased map followed by LN across features | Centering removes only the bias component common across features. Feature-specific differences remain. |
| Biased map followed by GN | Only a common offset within the statistical set is canceled. |
| Conditional modulation plus ordinary affine | Specify whether both parameter sets remain. |
| Frozen pretrained BN | Removing a preceding bias requires a corresponding adjustment to the running mean or equivalent parameters to preserve the function. |

Use the formula for the specific model. Removing an apparently redundant parameter can change pretrained predictions.

### 9.6 Distinguish effective weights from their underlying parameters

Weight normalization uses

$$
w=g\frac{v}{\lVert v\rVert},
$$

where the forward computation uses $w$, the parameter $v$ sets direction, and $g$ sets magnitude. For $g=0,\ v\ne0$, the effective weight is zero. Setting $v=0$ makes the denominator zero in the ideal formula. [PyTorch weight normalization][r30]

| Parameterization or constraint | Initialization decision |
| --- | --- |
| Weight normalization | How are direction and magnitude initialized? |
| Spectral normalization | Which matrix is constrained? Is there estimation state? |
| Orthogonal parameterization | Is orthogonality required only initially or throughout training? |
| Positive or bounded parameter | What effective value results from the raw initial value? |
| Low-rank or factored parameter | What initial map do the factors produce together? |

Spectral normalization can maintain and update estimates of singular vectors during training. Constraining a reshaped convolutional weight matrix does not by itself establish an exact operator norm bound for the entire network. [PyTorch spectral normalization][r31]

### 9.7 Protect special initialization, pretrained values, and state

Mamba's implementation initializes the time-step projection bias so that softplus gives a value in the desired range and marks it for protection from generic reinitialization. A blanket rule that zeros biases destroys this choice. [Mamba implementation][r32]

Distinguish new ordinary parameters, new parameters with a special meaning, loaded pretrained parameters, buffers such as running normalization statistics, and shared parameters referenced by multiple modules. With SELU, satisfy the variance condition for the intended self-normalizing network. PyTorch specifically cautions against selecting the `'selu'` gain solely from the activation name for that purpose. [PyTorch initialization][r29]

## 10. Assemble a block configuration that can be implemented

Use the following as starting comparisons. A reference architecture with a known complete recipe takes precedence.

| Computation and conditions | Normalization and residual | Activation and perturbation | Initialization focus |
| --- | --- | --- | --- |
| Small fixed-vector MLP with scaled input | Can start without normalization. Follow the chosen residual structure. | ReLU or an established activation. Start without dropout if no reference. | Match activation and initialization. |
| Conventional residual CNN with suitable BN conditions | Inherit BN, shortcut, and activation placement. | Keep its ReLU or other activation. | Separate ordinary convolutions from special branch endings. |
| CNN with small microbatches | Compare GN, or frozen or synchronized BN where suitable. | Keep activation and perturbation positions explicit. | Check the statistical set size per group. |
| Ordinary Transformer from scratch | Pre-Norm using LN is a candidate. Include a final normalization. | GELU FFN. Use an explicit perturbation baseline when no reference is available. | Configure query, key, and value projections, output projection, and normalization separately. |
| Existing RMSNorm and gated FFN recipe | Preserve its normalization, gate, and residual arrangement. | Preserve the gate variant. | Treat width changes and initialization together. |
| Conditionally modulated block | Specify base normalization, conditional affine, and residual gate. | Specify activation and perturbation per branch. | Select zero or small initial values according to their effective function. |
| Shared or recurrently called block | Specify shared parameters and statistical state. | Specify cross-call mask behavior. | Avoid reinitializing shared objects. |
| Deep residual block without normalization | Use an established coordinated recipe. | Use its companion choices. | Keep depth scaling, branch-end initialization, and extra parameters consistent. |

## 11. Check actual behavior and hand the design to training and evaluation

### 11.1 Check the risks that apply

| Check | Expected result |
| --- | --- |
| Tensors and broadcasting | Norms, gates, condition parameters, and masks act on the intended axes. |
| Scope of statistics | Samples, graphs, invalid positions, or inaccessible information are not inadvertently mixed. |
| Padding | Adding invalid padding preserves valid outputs where invariance is required. |
| Information boundary | Changing inaccessible information cannot affect the corresponding prediction. |
| Shortcut | Shapes and meanings align and in-place changes do not corrupt the shortcut. |
| Initial function | Zero gates, small scales, and terminal initialization produce the intended computation together. |
| Initial gradients | Parameters expected to start learning have appropriate gradients. Temporarily closed paths have an explanation. |
| Numerical range | Activations, normalization statistics, attention scores, and residual magnitudes are finite. |
| Switching between training and prediction | Module and functional dropout and DropPath switch correctly, and running statistics behave as specified. |
| Pretrained state | Generic initialization leaves existing parameters and buffers intact. |
| Special constraints | Higher derivatives, equivariance, or self-normalization still satisfy the stated requirements. |

Select checks for the remaining risks in this block. At low precision, check the arithmetic used for statistics and sensitive reductions, casts back to the feature type, whether fused implementations preserve the intended semantics, and whether $\epsilon$, score scaling, and residual scales together cause numerical anomalies.

### 11.2 Deliver a complete configuration for each block

| Item | Record |
| --- | --- |
| Forward computation | Actual operation order or formula. |
| Inputs and outputs | Shapes, layout, feature meaning. |
| Normalization | Type, statistics and affine axes, groups, $\epsilon$, precision, and final normalization for a Pre-Norm stack. |
| Statistics source | Current-input, running, or frozen statistics and their availability. |
| Residual | Shortcut, projection, addition point, and subsequent operations. |
| Residual scale | Fixed, learned, or conditional. Shape, sharing, and initial value. |
| Activation | Type, exact variant, and arrangement at the three positions. |
| Random perturbation | Object, position, probability, mask axes, cross-call sharing, and behavior at prediction. |
| Conditional modulation | Condition interface, generated parameters, broadcasting, static affine, and effective initial values. |
| Sharing | Weights, affine parameters, running state, condition maps, and randomness. |
| Initialization | Rules by parameter role, with special exceptions. |
| Pretrained protection | Which parameters and states are retained and which new parts are initialized. |
| Execution requirements | Mode switching, state updates, special precision, and training schedules. |

An engineer should be able to implement the block from this configuration and explain what it computes at initialization, during training, and at prediction. Training and evaluation can then assess its effect and refer a problem back to a particular statistics axis, residual path, activation position, perturbation, or initialization.

[r2]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm1d.html
[r7]: https://proceedings.mlr.press/v119/xiong20b.html
[r8]: https://arxiv.org/abs/1603.05027
[r9]: https://proceedings.mlr.press/v161/bachlechner21a.html
[r10]: https://arxiv.org/abs/2103.17239
[r11]: https://arxiv.org/abs/1901.09321
[r12]: https://arxiv.org/abs/1710.05941
[r13]: https://arxiv.org/abs/2002.05202
[r14]: https://docs.e3nn.org/en/stable/api/nn/nn_gate.html
[r15]: https://arxiv.org/abs/1706.02515
[r16]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout2d.html
[r17]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html
[r18]: https://arxiv.org/abs/1603.09382
[r19]: https://arxiv.org/abs/1810.12890
[r20]: https://pytorch.org/vision/main/generated/torchvision.ops.stochastic_depth.html
[r21]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html
[r22]: https://arxiv.org/abs/1801.05134
[r23]: https://arxiv.org/abs/1709.07871
[r24]: https://github.com/facebookresearch/DiT/blob/main/models.py
[r25]: https://arxiv.org/abs/1512.05287
[r26]: https://arxiv.org/abs/1909.11942
[r27]: https://proceedings.mlr.press/v9/glorot10a.html
[r28]: https://arxiv.org/abs/1502.01852
[r29]: https://docs.pytorch.org/docs/2.15/nn.init.html
[r30]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.parametrizations.weight_norm.html
[r31]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.parametrizations.spectral_norm.html
[r32]: https://github.com/state-spaces/mamba/blob/219f03c840d5a44e7d42e4e728134834fddccf45/mamba_ssm/modules/mamba_simple.py
