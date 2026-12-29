# Residual learning: method study for implementation and adaptation

Notation revision, 2026-11-09: mathematical expressions use LaTeX; executable-style pseudocode remains code. That notation revision changed only the presentation.

Revised on 2026-11-09. This study teaches the residual construction, the decisions needed to use it, and concrete ways to modify it. Published results, analytical deductions, and proposed improvements are distinguished throughout.

## Conclusion and scope

Residual learning gives a learned transformation a reference: retain an existing representation and learn a correction to it. A residual network (ResNet) combines an additive shortcut, a trainable residual branch, compatible feature coordinates, and a training procedure that can optimize the resulting network. The evidence supports easier optimization in the paper's matched comparisons. It does not establish that every deeper residual network generalizes better, that every shortcut is an identity, or that addition alone guarantees a useful gradient.

This study starts from He, Zhang, Ren, and Sun, *Deep Residual Learning for Image Recognition*, Conference on Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770-778. The supplied nine-page PDF is the primary source. All nine pages were visually inspected. Page numbers below refer to PDF pages, followed where useful by the proceedings page. The [public conference copy](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf) identifies the paper.

This is a research draft for skill authors. It provides original illustrative pseudocode and analytical examples; it does not provide an executed neural-network implementation or reproduce the paper's scores. Proposed transfers and improvements are labeled separately from published findings. No target project or trained weights were supplied.

## Method coverage and dependencies

| Method or consequential choice | Treatment and dependency |
| --- | --- |
| Learn a residual through an additive shortcut | The main method, explained from the plain network through the original block and its learning procedure. |
| Match shapes at stage transitions | An essential branch of the main method: identity, subsampling with padding, or learned projection. It changes both information preservation and cost. |
| Use a bottleneck residual branch | A distinct reusable construction within residual learning. Its implementation, cost, restriction, adaptation, and candidate improvement are developed below. |
| Assemble deeper networks from repeated stages | An application of these blocks. Stage counts, feature sizes, and the cost of additional depth are specified. The classification head and preprocessing are inherited components, not claimed as new inventions. |
| Transfer the backbone to detection | An application with changed output and feature-use requirements. The original detection results and the relevant supplemental implementation are separated from the classification tutorial. |
| Average predictions across crops, scales, or models | Evaluation and inference choices needed to interpret reported scores. They are not attributed to the residual connection. |
| Smaller residual responses and the 1202-layer result | Evidence used to assess explanations and limits, not separate algorithms. |

The shortcut, transition, branch, and update rules are taught together because a reader cannot implement a valid block by choosing them independently. The study does not treat every cited method as another required tutorial.

## What changed, and what already existed

The paper's immediate experimental predecessor is its own plain network, inspired by the small convolutions of [Simonyan and Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition*](https://arxiv.org/abs/1409.1556). The plain and residual 34-layer models share the main convolutional sequence. The experimental change is the addition of shortcuts around pairs of convolutions, with compatible treatment of stage boundaries. This is a more informative comparison for the residual mechanism than comparing a whole ResNet against a differently configured Visual Geometry Group (VGG) model.

Shortcuts predate this paper. In [Srivastava et al., *Highway Networks*, section 2](https://arxiv.org/html/1505.00387v2), learned gates combine a transformed input with a carried input. With $\odot$ denoting elementwise multiplication, a common highway formulation is $H(x)\odot T(x)+x\odot\bigl(1-T(x)\bigr)$. ResNet instead uses an ungated additive reference within a same-shape block. Setting the coupled highway gate to one removes its carry term; it does not directly produce $H(x) + x$. This distinction prevents an inaccurate derivation from the predecessor. The dates establish that highway work was publicly available earlier; they do not establish undocumented influence.

Batch normalization and rectifier-aware initialization are inherited enabling choices. The source paper explicitly uses both in plain and residual comparisons. Their inclusion therefore cannot by itself explain the difference between those matched models. Their interaction with residual parameterization can still matter. See [Ioffe and Szegedy](https://proceedings.mlr.press/v37/ioffe15.html) and [He et al., *Delving Deep into Rectifiers*](https://arxiv.org/abs/1502.01852).

The bottleneck also builds on an existing cost-control idea. [Szegedy et al., *Going Deeper with Convolutions*, section 4](https://arxiv.org/html/1409.4842v1) uses $1\times 1$ reductions before expensive spatial convolutions. ResNet's useful construction couples a reduce-transform-expand branch to a shortcut that carries the wider representation. The $1\times 1$ convolution itself is not its invention.

Several later studies change what should be taught:

- [He et al., *Identity Mappings in Deep Residual Networks*, sections 2-4](https://arxiv.org/html/1603.05027v3), separates the shortcut from the operation after addition. Its full preactivation unit changes the original block. An identity shortcut plus an identity post-addition function permits a direct additive propagation analysis; the original post-addition activation does not satisfy both conditions.
- [Veit et al., *Residual Networks Behave Like Ensembles of Relatively Shallow Networks*, sections 3-5](https://arxiv.org/html/1605.06431v2), studies paths and removal of blocks. This provides another account of how shortcuts help training. The paths share computation and parameters, so this interpretation must not be taught as a literal ensemble of independently trained models. The paper's observed path behavior is not a universal theorem about every residual architecture.
- [Zagoruyko and Komodakis, *Wide Residual Networks*, sections 2-4](https://arxiv.org/html/1605.07146v4), demonstrates useful depth-width alternatives. This argues against choosing extreme depth simply because shortcuts make it trainable. Its changed architectures and training choices do not isolate one cause of the original ResNet result.
- [Zhang et al., *Fixup Initialization*, sections 2-4](https://arxiv.org/html/1901.09321v2), makes initialization and update scale part of the explanation, and reports successful residual training without normalization under its own recipe. It does not justify deleting normalization from an otherwise unchanged original network.

## What the original diagrams establish

| Visible source | Interpretation used in this study |
| --- | --- |
| Figure 1, PDF p. 1 | The deeper plain network has worse training error as well as test error. A test-only overfitting explanation does not explain this observation. |
| Figure 2, PDF p. 2 | The shortcut leaves the block input and joins the residual output at addition. A rectified linear unit (ReLU), $\max(0,\mathrm{value})$, appears after that merge. The diagram does not show normalization; section 3.4 supplies it. |
| Figure 3, PDF p. 4 | The middle and right networks share the main sequence. Solid shortcuts connect matching representations; dotted shortcuts occur at dimension changes. The picture does not select padding versus projection by itself. |
| Table 1 and Figure 4, PDF p. 5 | Table 1 gives block repetitions and stage sizes. Figure 4 separates training and center-crop validation curves. Table 2 instead reports 10-crop validation scores; these are different evaluation procedures. |
| Figure 5, PDF p. 6 | The basic branch operates at width 64. The bottleneck example has a 256-channel external representation and widths 64, 64, 256 inside its three convolutions. The shortcut bypasses the reduction. The two pictured blocks do not have the same external width. |
| Figure 6, PDF p. 8 | On CIFAR-10, increasing residual depth can improve training while the 1202-layer case has worse test error than the 110-layer case. |
| Figure 7, PDF p. 8 | The plotted quantity is response standard deviation after normalization and before subsequent nonlinear operations. It is not a direct measurement of distance to an optimal identity mapping. |

The text and diagrams agree once their scope is respected: equation (1) names the sum $F(x) + x$, while the block includes the following activation. Calling the entire original block an unconditional identity when $F = 0$ loses that distinction.

## Evidence and possible causes

### What the matched comparison supports

Table 2 on PDF p. 5 reports these ImageNet validation top-1 errors, using 10 crops:

| Depth | Plain model | Residual model with parameter-free shortcuts |
| --- | ---: | ---: |
| 18 | 27.94% | 27.88% |
| 34 | 28.54% | 25.03% |

At 34 layers, the difference is 3.51 percentage points. Figure 4 also shows improved training behavior. Because the comparison retains depth, branch architecture, and parameter count, extra learned shortcut parameters are not required to explain this improvement. The conclusion is conditional on that training and evaluation setup. The small final difference at 18 layers also prevents a claim that the connection necessarily improves final accuracy by a similar amount at every depth.

The authors favor easier optimization of corrections around an identity reference. They also report healthy gradient norms in the plain batch-normalized network on PDF p. 5. Therefore, “ResNet solved this experiment by preventing vanishing gradients” is too specific as a settled attribution. Gradient norms, useful gradient directions, conditioning, and convergence under a finite schedule are different properties.

### Which explanations remain plausible

| Explanation | Support and limit | Decision it affects |
| --- | --- | --- |
| Learning a correction makes useful nearby functions easier to reach | The matched shortcut intervention and training curves support easier optimization. Small responses are consistent with the explanation, but do not identify the unknown optimal mapping. | Preserve a useful reference representation and inspect whether the branch is learning meaningful corrections. |
| Short routes improve signal or gradient propagation | The graph creates a bypass; later identity and path studies refine its interpretation. Activations and projections can alter the route. | Check the entire path, including the merge activation, instead of counting shortcut arrows. |
| Scale and normalization help control updates in a deep sum of branches | Normalization is shared in the original comparison; Fixup shows an alternative coupled recipe. | Treat branch scale, normalization, initialization, and learning rate as interacting choices. |
| More capacity or different inference improves headline scores | These factors change in larger-model and ensemble results. They do not explain the matched parameter-free 34-layer intervention alone. | Keep architecture comparisons separate from depth scaling, multiple crops, and ensembles. |

For a new project where attribution matters, retain the same data, augmentation, head, and prediction procedure while comparing a plain and residual branch sequence. A separate comparison can change post-addition activation or initialization. Matching parameter count answers a different question from matching training time; state which question the comparison addresses. No such experiment was run here.

The 3.57% top-5 test error in Table 5 belongs to an ensemble. Table 3's 10-crop results and Table 4's stronger single-model evaluation are also distinct. None should be presented as the result of a single $x + F(x)$ operation in isolation.

On CIFAR-10, the 1202-layer network has lower training error but 7.93% test error, compared with the 110-layer model's reported best 6.43% and mean 6.61% across five runs. These use the paper's $32\times 32$-input basic-block networks with depth $6n + 2$, rather than the ImageNet bottleneck architecture taught below (section 4.2 and Table 6, PDF p. 7). This supports a practical separation between trainability and generalization. The authors' overfitting interpretation remains an interpretation, not an identified exclusive cause.

### A later explanation changes the normalization decision

[De and Smith, v3, section 2.1 and Figure 1](https://arxiv.org/html/2002.10444v3#S2.SS1), analyze initialization in an additive network with identity propagation and simplified branches. Normalization controls branch variance relative to a growing shortcut signal, making deeper blocks closer to identity on average. This supports treating normalization, initialization, and residual scale jointly. It does not identify the exclusive cause of the original post-activation network's matched result.

Their [appendix F, Table 7](https://arxiv.org/pdf/2002.10444v3#page=20) changes a practical choice. SkipInit learns a branch multiplier initialized to zero. On ImageNet, for ResNet50-V1 trained for 90 epochs at batch size 256, its regularized version with drop probability 0.2 reports 70.0% top-1 accuracy, versus 75.2% with a scalar bias before the final ReLU; batch normalization reports 75.6%. These use a learning-rate search and one run per rate. The comparison supports checking merge activation and bias, not universal accuracy expectations. A scalar branch gate alone is an inadequate replacement specification for this tutorial's original block.

## Implement the original residual construction

### 1. Define the representation and primitives

For image blocks, use $x$ with shape $[B, C, H, W]$: batch, channel, height, and width. Tensor indices start at zero, and slices exclude their end index. $\operatorname{Conv}(x,W,\mathrm{stride},\mathrm{padding})$ applies a convolution with weight shape $[C_{\mathrm{out}},C_{\mathrm{in}},k_h,k_w]$. Here $k_h$ and $k_w$ are kernel height and width. It produces a feature grid whose positions must align with those on the shortcut. Use stride one and padding one for $3\times 3$ same-size convolutions. Use no padding for $1\times 1$ convolutions. Avoid an implicit broadcast at addition.

Each normalization layer has its own learned scale $\gamma$, learned offset $\beta$, and inference statistics. For a convolutional channel, training batch normalization (BN) uses mean and variance across the batch and spatial positions, then computes $\gamma\frac{\mathrm{value}-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta$. Here $\mu$ and $\sigma^2$ denote the channel mean and variance. Inference uses saved population estimates. $\epsilon$ prevents division by zero; it is a numerical setting, not part of the residual innovation. Preserve it when loading a checkpoint. [Batch Normalization, algorithms 1-2 and section 3.2](https://arxiv.org/html/1502.03167v3)

### 2. Change the plain block into a residual block

A comparable plain block applies a convolution, normalization, activation, another convolution, normalization, and activation. To obtain the original residual block, retain the input, add it after the second normalization, and then apply the final activation. Do not add an extra activation immediately before the sum.

The pseudocode below is illustrative. It defines the innovation using familiar operations; it is not a tested library implementation.

```text
function basic_block(x, W1, BN1, W2, BN2, shortcut, stride, mode):
    reference = shortcut(x, stride, mode)

    u = Conv(x, W1, stride=stride, padding=1)
    u = BN1(u, mode)
    u = ReLU(u)

    correction = Conv(u, W2, stride=1, padding=1)
    correction = BN2(correction, mode)

    require shape(reference) == shape(correction)
    return ReLU(reference + correction)
```

Here $W_1$ maps $C_{\mathrm{in}}$ to $C_{\mathrm{out}}$, and $W_2$ maps $C_{\mathrm{out}}$ to $C_{\mathrm{out}}$. The configured `shortcut` supplies its own output-channel setting and any projection parameters; its identity and padding forms ignore `mode`. Every block owns its parameters; repeating the block design does not imply tying those parameters across depth. Both branches remain in the differentiation graph. No stop-gradient operation belongs on the shortcut. Source: PDF pp. 2-4, Figures 2-3 and sections 3.2-3.4.

### 3. Choose the shortcut from the actual transition

For unchanged channels, spatial size, and feature meaning, use $\mathrm{reference}=x$. It has no learned weights. It still requires addition and can extend the lifetime of an activation; it is not literally free in every execution environment.

At a transition, decide between the paper's options:

- **Option A:** subsample the grid when necessary, retain existing channels, and add zero channels to reach the required output width. It adds no learned shortcut weights. New padded coordinates have no carried signal; subsampled positions are not retained.
- **Option B:** learn a $1\times 1$ projection when dimensions change and use identity elsewhere. Its output grid must align with the branch. The authors' released model applies normalization to the projection.
- **Option C:** project even at matching dimensions. This adds parameters and changes the reference path. The paper tests it but does not adopt it for its deeper bottleneck models.

For a clear option-A teaching example, define even-index sampling and append zero channels:

```text
function padded_shortcut(x, stride, C_out):
    retained = x[:, :, 0:H:stride, 0:W:stride]
    require C_out >= channel_count(retained)
    zeros = zeros_with_same_batch_and_grid(C_out - channel_count(retained))
    return concatenate_channels(retained, zeros)

function projected_shortcut(x, W_skip, BN_skip, stride, mode):
    return BN_skip(Conv(x, W_skip, stride=stride, padding=0), mode)
```

Appending rather than centering padded channels is an explicit tutorial convention, not a recovered detail of the original training implementation. Preserve a deployed model's actual convention when reproducing it. For odd image sizes, calculate both output shapes and grid origins from the convolution and sampling definitions before addition.

Example: $[2, 64, 56, 56]$ becomes $[2, 128, 28, 28]$. The first branch convolution uses stride two; the second uses stride one. The shortcut must change both resolution and channels. In option B, its $1\times 1$ weight contains $128\times64$ convolution weights. A shape-only check would miss a one-pixel alignment error. Source: PDF pp. 3-4 and Table 3; [released model, `res3a_branch1` and its normalization](https://github.com/KaimingHe/deep-residual-networks/blob/a7026cb6d478e131b765b898c312e25f9f6dc031/prototxt/ResNet-50-deploy.prototxt).

### 4. Build the bottleneck without compressing the shortcut

The branch first reduces channel width to $r$, applies a $3\times 3$ transform at that width, then expands to $C_{\mathrm{out}}$. The shortcut carries or projects the external representation. The original example uses $r = 64$ and $C_{\mathrm{out}} = 256$; this ratio is a published design choice, not a mathematical requirement of residual learning.

```text
function bottleneck(x, W_reduce, BN1, W_spatial, BN2,
                    W_expand, BN3, shortcut, stride, mode):
    reference = shortcut(x, stride, mode)
    u = ReLU(BN1(Conv(x, W_reduce, stride=stride, padding=0), mode))
    u = ReLU(BN2(Conv(u, W_spatial, stride=1, padding=1), mode))
    correction = BN3(Conv(u, W_expand, stride=1, padding=0), mode)
    require shape(reference) == shape(correction)
    return ReLU(reference + correction)
```

This tutorial selects the original released model's placement of transition stride in the first $1\times 1$ convolution. Its `res3a_branch2a` uses stride two; the following $3\times 3$ convolution uses stride one. Moving that stride to the $3\times 3$ convolution defines another variant, with different sampling and computation. The main paper's compact table does not fully resolve that internal choice. Source: PDF p. 6, Figure 5, and the [released model definition](https://github.com/KaimingHe/deep-residual-networks/blob/a7026cb6d478e131b765b898c312e25f9f6dc031/prototxt/ResNet-50-deploy.prototxt).

At the first bottleneck stage, the stem has 64 channels while the block outputs 256. A projection is required even though the grid stays $56\times 56$. Later blocks in that stage have matching 256-channel inputs and outputs and can use identity shortcuts. Failing to distinguish these cases is a common error that a layer-count summary would not expose.

### 5. Assemble the network and attach the actual objective

For the paper's $224\times 224$ ImageNet input, the stem produces a $112\times 112$, 64-channel map using a $7\times 7$ stride-two convolution, normalization, and activation. A $3\times 3$ stride-two max pool produces $56\times 56$. Pooling padding and rounding must match the selected implementation; the author's Caffe definition uses its pooling convention, so a port must check coordinates as well as the output count.

| Stage | Grid | ResNet-34: output channels, basic blocks | ResNet-50: branch width / output channels, bottleneck blocks |
| --- | --- | --- | --- |
| conv2 | $56\times 56$ | 64, 3 | 64 / 256, 3 |
| conv3 | $28\times 28$ | 128, 4 | 128 / 512, 4 |
| conv4 | $14\times 14$ | 256, 6 | 256 / 1024, 6 |
| conv5 | $7\times 7$ | 512, 3 | 512 / 2048, 3 |

Only the first block in conv3, conv4, and conv5 reduces the grid. A global spatial average then produces one feature vector per image. A learned linear head produces the class logits. The original task uses 1000 classes. Other class counts follow the new task, not the paper. Counts follow Table 1; shortcut projections are not counted in the conventional model-depth label.

The following uses the Table 1 stage sizes. Each block receives its own convolution and normalization parameters. The pooling origin and partial last window follow the released 50-layer definition. [Caffe model, `conv1`, `pool1`, `res2a_branch1`, `res3a_branch2a`, `pool5`, and `fc1000`](https://github.com/KaimingHe/deep-residual-networks/blob/a7026cb6d478e131b765b898c312e25f9f6dc031/prototxt/ResNet-50-deploy.prototxt)

```text
network(images, mode):                         # images: [B,3,224,224]
    x = ReLU(stem_BN(Conv(images, stem_kernel, stride=2, padding=3) + stem_bias, mode))
    for row, col in [0,56) × [0,56):
        pool[:,:,row,col] = spatial_max(x[:,:,2*row:min(2*row+3,112),
                                             2*col:min(2*col+3,112)])
    x = pool
    for stage in [0,1,2,3]:
        r = [64,128,256,512][stage]
        width = r if depth == 34 else 4*r    # depth is 34 or 50
        for j in [0, [3,4,6,3][stage]):
            stride = 2 if stage > 0 and j == 0 else 1
            changed = stride != 1 or channels(x) != width
            if option == C or (option == B and changed):
                skip = projected_shortcut bound to this block's weights and BN
            else if changed: skip = padded_shortcut bound to width
            else: skip = identity on x
            block = basic_block if depth == 34 else bottleneck
            x = block(x, this_block_parameters, skip, stride, mode)
    return spatial_mean(x, axes=[height,width]) @ classifier_weight + classifier_bias

classification_loss(images, labels):
    require count(labels) == count(images) > 0
    o = network(images, train)
    return mean_over_examples(logsumexp(o[i,:]) - o[i,labels[i]])
```

At the first ResNet-50 block, a 64-channel input triggers option B at stride one and both paths produce 256 channels. The second block keeps this width and uses identity. The first block of the next stage projects again, this time at stride two. For the two-class teaching case, logits $[0,0]$ give loss $\log 2$ for either label.

Train the whole network on the classification objective. The residual branch has no separately observed target $H(x) - x$: $H$ describes the desired internal mapping, not an available label. Let $\mathrm{logits}$ be the head output and $\mathrm{label}$ the true class. The per-example loss is $\operatorname{logsumexp}(\mathrm{logits})-\mathrm{logits}_{\mathrm{label}}$; average over the batch. Backpropagate through the head, every residual branch, and every differentiable shortcut.

For a momentum update, let $g$ be the gradient, $w$ a decayed weight, $v$ its velocity, $\lambda$ the decay coefficient, $\mu$ momentum, and $\eta$ the learning rate. Define the convention explicitly: $g=\nabla_w\mathcal{L}_{\mathrm{batch}}+\lambda w$ for the chosen decayed weights; $v\leftarrow\mu v+\eta g$; $w\leftarrow w-v$. Normalization scales, offsets, and bias decay policies need an explicit implementation choice. The original publication alone does not specify every parameter group's rule.

The source's ImageNet settings include batch size 256, initial learning rate 0.1, momentum 0.9, weight decay 0.0001, division of the learning rate by ten at plateaus, and up to 600,000 updates. It uses no dropout. These are a historical reproduction starting point for its stated recipe. A changed batch, normalization scheme, optimizer convention, or data regime requires reconsidering the update magnitude and schedule. The exact plateau trigger is not fully specified. The source also records different CIFAR-10 scheduling and a warm-up for its 110-layer model. Source: PDF pp. 4 and 7.

The cited rectifier initialization samples zero-mean weights with variance $\frac{2}{\mathrm{fan}_{\mathrm{in}}}$ for ReLU layers; $\mathrm{fan}_{\mathrm{in}}$ counts the input terms to an output unit. This describes a starting initialization, not a guarantee for arbitrary depth. Do not zero every branch weight as a shortcut to the conceptual $F = 0$ case. [He et al., initialization analysis](https://arxiv.org/html/1502.01852v1)

**Input contract.** For training, section 3.4 resizes an image with its shorter side randomly selected in $[256, 480]$, takes a random $224\times 224$ crop from the image or its horizontal flip, subtracts the per-pixel mean, and applies the inherited color augmentation from reference 21. This yields three-channel crops for the network. The paper does not recover every resizing, mean-array, pixel-scale, or channel-order detail needed to reproduce the released checkpoint. Record these as unresolved checkpoint requirements; do not silently substitute another library's preprocessing. For a new training implementation, document those choices and keep them consistent at inference. The inherited augmentation is separate from the shortcut intervention.

**Prediction contract.** For inference, retain learned parameters and the normalization estimates appropriate to the trained model. The [authors' release notes](https://github.com/KaimingHe/deep-residual-networks/blob/a7026cb6d478e131b765b898c312e25f9f6dc031/README.md) say their exported statistics were estimated after training rather than obtained through a moving average. The release is converted for testing and fine-tuning; it is not the exact original training program. A new implementation can choose another documented state-estimation procedure, but must name that difference.

The release's one-crop evaluation uses a central $224\times 224$ crop after resizing the shorter side to 256. Its ten-crop evaluation averages softmax probabilities from ten $224\times 224$ crops at that same resized scale. The inherited construction takes the four corners and center, plus their horizontal reflections ([Krizhevsky et al., section 4.1](https://proceedings.neurips.cc/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf)). For each crop, apply the trained input convention and run the network in inference mode:

```text
scores = zeros(1000)
for crop in selected_crops:                 # one or ten crops, as declared
    logits = network(prepare(crop), mode=inference)
    scores += softmax(logits, across=classes)
scores = scores / count(selected_crops)
predicted_class = argmax(scores)
```

Here `prepare` performs the recorded pixel transformation and channel arrangement, without random training augmentation. Top-$k$ error is the fraction of labeled images whose true class is absent from the $k$ highest averaged scores. Average probabilities, not logits. This recipe explains the ten-crop comparison in Tables 2-3. Table 4 instead uses fully convolutional evaluation and score averaging across shorter-side sizes $\{224,256,384,480,640\}$; its dense evaluation route is not reconstructed by this crop pseudocode. Table 5 adds model ensembling. Neither stronger procedure is implicit in the single-network tutorial.

### 6. Work through the addition and its gradient

For an analytical illustration, omit convolution and normalization and use a two-coordinate residual function $F(x)=ax$, with $a = 0.1$ and $x = [2, -1]$. This is a local arithmetic example, not a model of the trained network's distribution.

$$
\begin{aligned}
\mathrm{reference}&=[2,-1],\\
\mathrm{correction}&=[0.2,-0.1],\\
\mathrm{sum}&=[2.2,-1.1],\\
\mathrm{postactivation\ output}&=[2.2,0].
\end{aligned}
$$

With a derivative of one arriving at each output coordinate, the input derivative is $[1.1, 0]$. If $a = 0$, the output is $[2, 0]$, not the original signed input. The original block can preserve a nonnegative input at zero residual, as occurs for many internal features after ReLU; that does not make it an identity on arbitrary signed vectors.

More generally, away from ReLU's kink, a same-shape original block has Jacobian $D(I+J_F)$, where $D$ is the diagonal activation mask, $I$ the identity matrix, and $J_F$ the residual derivative. A transition replaces $I$ with the shortcut derivative. Even without the mask, choosing $F(x) = -x$ cancels the sum and its derivative. These are direct counterexamples to an unconditional gradient guarantee, derived from the original computation.

The analytical checks in this study cover the numeric example, stage-transition shapes, the first bottleneck projection, and the operation counts below. They were worked through from the definitions. No automatic differentiation program or training run was executed.

### 7. Account for the complete cost

At stride one and equal external width $C$, two $3\times 3$ branch convolutions require $18C^2$ weights. A bottleneck with internal width $r$ requires $2Cr+9r^2$. Multiplying by output positions and batch size gives the corresponding multiply-accumulate count under these assumptions. Normalization, activation, addition, and memory movement are additional costs.

For $C = 256$ and $r = 64$, the branch weight counts are 1,179,648 for two wide $3\times 3$ convolutions and 69,632 for the bottleneck. This is a comparison at equal external width, not the comparison pictured in Figure 5. The pictured 64-channel basic branch has 73,728 weights, explaining why it is comparable in branch arithmetic to the pictured bottleneck while carrying a narrower external representation.

A 256-to-256 projected shortcut adds 65,536 convolution weights and a full-grid transform. This helps explain why replacing every bottleneck identity with a projection is costly. At a transition, the stride placement changes the grid on which each operation is computed, so the equal-grid formula must be adjusted.

Training also retains activations for backward computation. The 256-channel external state is four times the size of a 64-channel state at the same grid and numerical type. The bottleneck reduces selected convolution costs; it does not reduce every activation by the same factor. Inference still evaluates the residual branch even when its eventual output is small. Resource decisions require complete wall-time and peak-memory measurements in the consuming project.

## Use and adaptation

### Decide whether the residual reference is meaningful

Use the construction when a sequence of learned transformations should preserve useful features while refining them. The key requirement is a compatible representation on both sides of addition. Matching shape is necessary, but coordinate correspondence and permitted information are equally important. A shortcut cannot restore information already removed before the block, create missing supervision, or make an inappropriate branch express the needed transformation.

If a shallow model already solves the task within its resource budget, deeper residual computation needs another reason, such as an unresolved dependency or a useful pretrained representation. If a deep model cannot fit training data, residual parameterization may be worth investigating, but data errors, incompatible targets, and numerical failures remain distinct possible causes.

### Cross-domain mapping: heterogeneous tabular records

For a record containing numerical and categorical fields, first encode its fields and project them into a learned vector $[B, D]$. Keep that representation width fixed within a residual stage. Replace the spatial branch by a multilayer perceptron that maps $D$ to a hidden width and back to $D$; add its correction to the input vector. A task head then predicts the target. Neither a $3\times 3$ convolution over arbitrarily ordered columns nor image downsampling follows from this mapping.

This has published precedent: [Gorishniy et al., *Revisiting Deep Learning Models for Tabular Data*, section 3.2](https://arxiv.org/html/2106.11959v5) defines a residual baseline with linear layers, normalization, and dropout. That work supports the mapping's plausibility under its comparisons; it does not establish that it beats tree methods on every table. The decision is whether deeper feature interactions help enough to justify learning and inference cost.

### Cross-domain mapping: sequences and attention

For token states $[B, T, D]$, a branch can mix allowed token information while returning $[B, T, D]$. The shortcut retains the state for each corresponding token. Positional meaning and any causal mask must be preserved; addition does not enforce either. [Vaswani et al., *Attention Is All You Need*, section 3.1](https://arxiv.org/html/1706.03762v7) supplies a published transfer using attention and feed-forward sublayers with residual connections and normalization. Its post-addition normalization is part of that model's procedure, not the original image block.

An invalid transfer is to add an unordered set of newly generated objects to an ordered input sequence merely because both tensors have the same dimensions. Establish correspondence or introduce a defined alignment before treating one as a correction to the other.

### More complex image tasks: dense outputs and small structures

For per-pixel outputs, a $7\times 7$ final map followed by global averaging discards the spatial distinctions the head needs. Retain suitable intermediate feature grids and connect a head that restores or preserves the required spatial correspondence. If the relevant objects disappear at an early stride, changing only the final head cannot recreate their original measurements. Revise the stem or transition, then recalculate the branch and shortcut grids, downstream context, and activation memory.

The original detection application offers a specific precedent, rather than proof for every dense task. [The arXiv supplement, appendix A](https://arxiv.org/html/1512.03385v1), shares features through conv4, pools proposed regions, and applies conv5 to those regions before classification and box prediction. It also fixes pretrained normalization for detection. Those are additions from the supplement, which is absent from the supplied conference PDF. The published gain compares whole feature extractors; it does not isolate the shortcut's contribution independently of depth and representation changes.

### A concrete normalization-free alternative

For training from scratch when BN is unsuitable, [Fixup, v2, Figure 1 and the rules on PDF p. 5](https://arxiv.org/pdf/1901.09321v2#page=5) specifies a coupled construction. Remove normalization. Let $L$ count residual branches and $m > 1$ count weight layers in each branch. The nonfinal branch weights use the scale

$$
s=L^{-1/(2m-2)}.
$$

The following is illustrative initialization pseudocode, not an executed training implementation:

```text
initialize non-branch weights with the selected standard initialization
for each residual branch with m weight layers:
    s = L ** (-1 / (2*m - 2))
    for each of its first m-1 weight layers:
        W = s * standard_initialization(shape(W))
    W_last = 0
    branch_multiplier = 1          # learned scalar
classification_weights = 0
add a separate learned scalar bias, initially 0,
    before each convolution, linear layer, and elementwise activation
use the branch multiplier on the branch output before addition
```

Ordinary per-channel convolution biases are replaced by these scalar biases. Shortcut projections are not residual-branch weights. Train the weights, biases, and multipliers through the task objective; keep the selected optimizer, schedule, and regularization explicit. This is a fresh-training alternative, not a checkpoint conversion or an instruction to combine Fixup with SkipInit. Matching generalization still needs an appropriate regularization recipe.

**Worked check, derived here.** With $L = 16$, a two-weight branch scales its nonfinal weight by $\frac{1}{4}$; a three-weight bottleneck scales each of its first two weights by $\frac{1}{2}$. In both cases their product is $\frac{1}{4}$. Counting convolution layers as $L$ or copying the basic-block exponent to a bottleneck gives a different update scale. The zero classification layer initially blocks loss gradients into the backbone; this initial zero gradient alone does not show that the network is permanently disconnected. These are analytical checks, not a training result.

### Choose what can change together

| Changed condition | Starting action and reason | What would justify another adjustment |
| --- | --- | --- |
| Small images or fine structures are lost early | Preserve a higher-resolution stem or postpone a transition. Carry the same grid through both paths. The paper's CIFAR model already uses a different stem from its ImageNet model. | Inspect errors on small structures and measure the extra activation memory and later spatial computation. |
| Convolution cost dominates and an external representation must stay wide | Consider the bottleneck branch. Treat the published internal-to-external width ratio as a reference configuration for comparable tasks. | Widen the branch if it cannot learn needed corrections; retain it only if quality gains justify measured cost. |
| Additional depth improves training but worsens held-out performance | Reconsider depth, width, regularization, and available training variation. | Change the explanation if training also deteriorates; that indicates a different optimization or numerical problem. |
| Batch statistics are unstable or mismatched at inference | For checkpoint reuse, inspect and preserve valid state. For fresh training, the Fixup procedure above supplies a concrete alternative. A SkipInit adaptation must also address the post-addition activation and bias. | Compare update magnitudes, training behavior, and held-out quality under explicit schedules and regularization. Do not transplant an identity-path argument into a post-activation block unchanged. |
| Existing checkpoint must be reused | Retain its exact branch, stride, activation, normalization, and input conventions before altering them. | A structural change that invalidates tensors or learned semantics requires retraining or a specific adaptation design. |
| Latency matters more than nominal operation count | Measure complete candidate execution, including transitions and retained activations. | Consider fewer wider blocks when sequential depth dominates, subject to memory and task-quality constraints. |

These are conditional choices. They do not establish fixed learning rates, a universal width ratio, or a compulsory architecture search.

## Specific limitations and candidate improvements

### Separate established fixes from open project questions

The original post-addition activation can remove negative values and their direct derivatives. Preactivation is an established later response, not a new invention proposed here. Similarly, alternatives to extreme depth and normalization-dependent training already have dedicated literature. A useful research direction must state which limitation remains in the intended setting after those known solutions are considered.

The two candidates below are concrete engineering research proposals. They combine known ideas and do not carry an originality or benefit claim. Both need a target project to set the budget and assess usefulness.

### Candidate 1 revised: an established spatial mixing operation

**Limiting operation.** In the original released bottleneck transition, both the shortcut and the residual branch start with stride-two $1\times 1$ convolutions. At that block's input, these operations sample only one position from each $2\times 2$ group. A perturbation confined to the unsampled positions has no route through this block. Earlier convolutions may already have encoded useful neighboring information, so this is a local structural limit, not a claim that all small objects necessarily disappear.

**Affected setting.** A task depends on thin structures or phase-sensitive local differences still present at the transition input. This can motivate preserving more of those differences before selecting what to compress.

**Closer existing construction.** [Sunkara and Luo, v1, sections 3.1-3.2, PDF Figure 3](https://arxiv.org/pdf/2208.03641v1#page=5), already combines space-to-depth rearrangement with convolution, named SPD-Conv. The convolution uses stride one. Its ResNet study also changes the stem and removes max pooling for small images (section 4.2); its scores do not isolate this transition change. The local proposal below belongs to an established design family.

**Proposed change.** Before either branch, rearrange the four phases of each $2\times 2$ region into channels. This maps $[B, C, H, W]$ to $[B,4C,H/2,W/2]$ without discarding entries for even $H$ and $W$. Then learn which information to compress on each path:

```text
for a in {0, 1}:
    for b in {0, 1}:
        phase[a, b] = x[:, :, a:H:2, b:W:2]
u = concatenate_channels(phase[0,0], phase[0,1], phase[1,0], phase[1,1])
reference = BN_skip(Conv1x1(u, output_channels=C_out), mode)
v = ReLU(BN1(Conv1x1(u, output_channels=r), mode))
v = ReLU(BN2(Conv3x3(v, output_channels=r, padding=1), mode))
correction = BN3(Conv1x1(v, output_channels=C_out), mode)
out = ReLU(reference + correction)
```

All new convolutions have stride one on the rearranged grid. The rearrangement is fixed and differentiable; the projections learn through the normal task loss. Both paths use the same phase order. Odd sizes require an explicit padding and valid-region policy.

**Expected change and cost.** The block can now respond to every incoming phase. Compression from $4C$ to $C_{\mathrm{out}}$ can still discard information, so this does not make the transition invertible. The first projection on each path is more expensive than a sampled $1\times 1$ operation; memory movement also changes. There is no free preservation claim.

**Exact equivalence, derived here.** In this proposal, rearrangement is followed immediately by an unrestricted $1\times 1$ convolution. With phase index $p=2a+b$, input channel $c$, and no intervening operation, define:

$$
\begin{aligned}
u_{n,pC+c,i,j}&=x_{n,c,2i+a,2j+b},\\
K_{o,c,a,b}&=W_{o,pC+c,0,0},\\
y_{n,o,i,j}&=\sum_{c,a,b}K_{o,c,a,b}\,x_{n,c,2i+a,2j+b}.
\end{aligned}
$$

This is precisely a $2\times 2$ convolution with stride two, using the deep-learning cross-correlation convention. Apply the mapping independently to both paths. Keep subsequent BN, activation, spatial convolution, and merge unchanged. For odd sizes, use the same explicit bottom/right padding and output grid. A channel permutation requires the corresponding weight permutation. A nonlinear operation inserted before the projection would invalidate this simple mapping.

For one channel and a $2\times 2$ patch $\begin{bmatrix}1&2\\3&4\end{bmatrix}$, projection weights $[1,10,100,1000]$ produce $4321$ by either representation. Increasing only the bottom-right value by one changes both outputs by $1000$; the original top-left stride-two $1\times 1$ sampler does not change. The shortcut projection now has $4CC_{\mathrm{out}}$ weights versus $CC_{\mathrm{out}}$; the branch reduction similarly changes from $Cr$ to $4Cr$. Rearrangement preserves entries before compression; the learned projection can still have a nontrivial null space or ignore phases.

**Changed implementation and comparison.** Use the equivalent $2\times 2$ kernel when the execution system favors it. Do not train two equivalent parameterizations as if they were competing information-preservation mechanisms. First check mapped outputs and gradients; compare their runtime only if the execution layout matters. The meaningful quality comparison is spatial mixing versus original phase sampling, or a different operation such as anti-aliasing, under explicit cost limits. To seek further innovation, change an actual restriction or dependency, not merely the indexing notation. The numerical equivalence checks are recorded in the comparison; no task-quality or runtime benchmark was run.

### Candidate 2: allow different correction subspaces within a narrow branch

**Limiting operation.** In a same-shape bottleneck, the final $1\times 1$ expansion maps an $r$-coordinate hidden vector to $C$ channels. At inference, its following BN is an affine channel transform. Therefore the pre-addition correction at a position lies in an affine subspace of dimension at most $r$. This is a deduction from the stated operations. It does not bound the rank of the entire network: the shortcut, post-addition activation, and later blocks change that conclusion.

**Affected setting.** Different kinds of local content require different channel corrections, while widening every branch is expensive. First verify that a narrow branch is actually the constraint; the algebra alone does not establish a task bottleneck.

**Nearest known work.** [Xie et al., *Aggregated Residual Transformations for Deep Neural Networks*](https://arxiv.org/abs/1611.05431), explores multiple residual transformations. [Yang et al., *CondConv*](https://arxiv.org/abs/1904.04971), learns input-dependent convolution parameters. Multiple branches and conditional specialization are already established ideas.

**Proposed change.** Keep a shared reduced spatial representation $z$ of width $r$. Provide several learned expansion matrices $E_k$, each mapping $r$ to $C$. Learn a location-dependent gate from $z$, normalize the gate weights with a softmax across branches, and combine their expansions:

```text
z = ReLU(BN1(Conv1x1(x, output_channels=r), mode))
z = ReLU(BN2(Conv3x3(z, output_channels=r, padding=1), mode))
gate_logits = Conv1x1(z, output_channels=K)
gate = softmax(gate_logits, across=K)
correction = zeros_with_shape(x)
for k in 0..K-1:
    candidate = Conv1x1(z, weights=E_k, output_channels=C)
    correction += gate[:, k:k+1, :, :] * candidate
correction = BN3(correction, mode)
out = ReLU(x + correction)
```

This is a same-shape research variant with $K \ge  1$. Expansions and gate channels are numbered from zero. Each selected gate has shape $[B, 1, H, W]$ and broadcasts over its candidate's $C$ channels. With $K = 1$, the only gate is one, so the construction reduces to one expansion followed by normalization. It retains normalization before the sum and activation after it; preserve those choices in its controls. The gates and expansions learn jointly through the task loss. Gates depend on the content, while the shortcut remains ungated. The zero-correction check still has the original block's postactivation condition.

**Expected change and cost.** The possible corrections can use the span of multiple expansion matrices, but they still depend on the same reduced representation $z$. The gates cannot recover distinctions already lost by that reduction. If selecting the needed correction requires those distinctions, a separate variant can derive gates from $x$, with an additional $C$-to-$K$ projection and its cost. All branches are evaluated by the soft-gated form; it provides no automatic inference saving. Extra expansion parameters, gate computation, branch collapse, and unstable correction magnitude are material risks. Hard selection would require another training and execution design. Choose $K$ and $r$ from the actual budget rather than declaring a universal expert count.

**First rejection test.** Compare against one expansion, uniform averaging of expansions, and a wider ordinary bottleneck. Match or report parameters, full runtime, and memory separately. Inspect whether gates select different corrections for the hypothesized content types and whether that distinction predicts held-out improvement. If widening alone provides the same benefit at lower cost, the conditional construction is unnecessary. No such result or originality assessment has been established here.

## Remaining evidence gaps and revisiting conditions

The paper does not fully specify every implementation detail needed for exact training reproduction. The official release clarifies several inference details but explicitly differs from the original training system. These are reproduction gaps, not intrinsic limitations of residual learning.

The strongest attribution remains conditional: shortcuts improve optimization in the reported matched settings, while several explanations and interactions can contribute. Later literature refines the mechanisms without providing a universal causal decomposition of the original gains.

The source search followed foundations, later propagation and scaling analyses, cross-domain uses, and the closest solutions needed by the two candidates. It is not an exhaustive survey through 2026 and cannot establish that either candidate is unpublished. A publication-oriented novelty claim would require a more focused search around the final proposed construction.

Revisit the study when a target task introduces a different representation, normalization population, prediction procedure, or resource budget; when a specific implementation contradicts the selected variant; or when new evidence changes a consequential explanation. Incorporation into a consuming deep learning skill remains a separate authoring decision.

## Revision provenance and review status

The research comparison records the earlier integration and numerical check; this review revision ran no method code or training. Earlier source inspection is reused where sufficient. Added input and prediction details were checked against section 3.4, the cited crop-method source, and the author's release at commit `a7026cb6d478e131b765b898c312e25f9f6dc031` on 2026-11-09.
