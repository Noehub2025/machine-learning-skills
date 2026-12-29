# Choose a readout and output head

**Contents**

[4. Specify the features the head needs](#4-specify-the-features-the-head-needs) · [5. Choose the readout](#5-choose-the-readout) · [6. Choose the head mapping, hidden width, and parameter sharing](#6-choose-the-head-mapping-hidden-width-and-parameter-sharing) · [7. Determine the final projection width and assemble the outputs](#7-determine-the-final-projection-width-and-assemble-the-outputs)

## Starting point

Work back from one prediction. Keep the sample, position or query axis it needs. Use the available summary or a simple projection when it exposes the required features. If different targets need different evidence, select or pool features for each target before considering a wider head. When useful features are already present, test a separate readout to distinguish a weak head from a weak representation.

## 4. Specify the features the head needs

Work back from each prediction to the information the upstream network must provide. Here $N$ denotes the number of positions and $d$ the width of one upstream feature vector.

| Information needed | Feature input to the head | What to establish |
| --- | --- | --- |
| One result depends on information across the full input | A summary `z` of shape `[B, d]` | Does the summary contain the necessary context? |
| Each position needs its own prediction | Aligned features `Z` of shape `[B, N, d]` | Which positions correspond, at what resolution, and which are valid? |
| Different forecast steps need different evidence | Features at sufficient resolution and a forecast-step condition or query $q$ | Which conditions are available at prediction time? |
| Tasks use information at different levels of detail | Features from one or more specified upstream levels | Which features does each head read, and do they need adaptation? |
| The target depends on magnitude, object identity, or count | Features that retain the relevant quantity, or an additional input to the head | Has upstream processing removed it? If per-sample standardization removed the level or scale needed to restore units, pass the statistics to $\phi$ in $c$. |
| Output length or object count varies | Variable-length features with a definition of valid positions | How will the head exclude invalid positions? |

For an $H$-step forecast, one possible interface supplies a summary of the relevant history. The head uses it to predict all $H$ steps at once. Another supplies a collection of features that each forecast step can read differently. If upstream processing has already discarded information required by either design, specify what the feature interface must supply.

## 5. Choose the readout

Choose how the head will read the upstream features based on the information each output needs.

| Information needed | Candidate readout | What to check |
| --- | --- | --- |
| An existing summary represents the whole input | Read the summary or aggregate state directly. | Verify that it carries the information needed for this prediction. |
| A final state can summarize the history | Read the last valid state of a causal or unidirectional encoder. | Check how much history reaches that state and how the last valid position is identified. For a bidirectional encoder, check which state the interface actually returns. [Bidirectional state and output semantics][lstm] |
| An overall average | Take the mean over valid positions. | Averaging may dilute rare events or peaks and hide the number of observations. |
| A total or the number of members | Sum the member features, adding the count as a feature if needed. | How does the scale of the result change with length? |
| Presence of a strong signal | Take the maximum of each feature across members. | Could a single outlier dominate the prediction? |
| Both average level and peaks | Concatenate mean-pooled and max-pooled features. | Check the resulting width and the relative scales of the two summaries. |
| The informative positions vary from sample to sample | Use attention pooling with one or more learned queries. [Pooling by attention][attention-pooling] | Does the readout need to select evidence according to its content? |
| Each of a fixed set of positions has a distinct meaning | Flatten the features in a fixed order and apply a learned mapping. | Check the fixed-length assumption and the number of projection weights. |
| Different outputs need different input evidence | Use output queries or condition the readout on the requested output. | Specify output identity, available conditions, and the detail each output must be able to read. |
| Each output corresponds to one input position | Retain the position axis and predict at each position. | Check alignment, available context, and which positions are valid. |

**Can the head aggregate over positions or objects?** If a prediction must distinguish particular positions, pooling too early can remove information the head needs.

**Do different tasks need different readouts?** Suppose one task depends on an average and another on a local peak. A linear projection commutes with averaging over a common set of positions:

$$
W\left(\operatorname{mean}_i z_i\right)
  =\operatorname{mean}_i\left(W z_i\right).
$$

If two sets of features have the same mean and different peaks, any linear heads attached to that mean give identical predictions for the two sets. Use a different pooling rule, an attention readout, or a nonlinear transformation before pooling when the peak would otherwise be lost.

Mean pooling treats the feature vectors it receives as a set. Those vectors may already encode position and context, so the full model can still use the order of the original observations. Check which distinctions survive pooling for the task at hand.

## 6. Choose the head mapping, hidden width, and parameter sharing

| Condition | Candidate head | What to establish |
| --- | --- | --- |
| The features already express what the target requires. | A linear projection | Can a linear readout recover the target? |
| The features need a nonlinear transformation. | An multilayer perceptron (MLP) with one or a few hidden layers | Which limitation of the current mapping would the nonlinearity address? |
| Several outputs need the same processing. | Shared hidden layers followed by separate projections | Could the shared representation become a bottleneck? |
| The main relationship is shared, with small differences. | Shared processing with small branches | How much freedom does each branch need to express the differences? |
| Different tasks need different mappings. | A head per task or group of tasks | What mapping is each branch responsible for? |
| A common relationship depends on the requested output. | A shared head conditioned on task, object, or forecast step | Does the condition sufficiently distinguish the outputs? |
| There is evidence of low-dimensional structure in how the outputs vary. | A bottleneck, low-rank mapping, or coefficients on a small set of basis functions | Would the restriction exclude important variation? |
| A suitable reference prediction exists. | Predict a correction to the reference. | Is the reference available, and what units and range should the correction have? |

### 6.1 Choose the hidden width and the final projection width separately

For a head with one hidden layer, the mapping has the form

$$
u\in\mathbb{R}^{d_{\mathrm{in}}}
  \ \longmapsto\ \operatorname{MLP}(d_{\mathrm{in}},w,d_{\mathrm{out}}).
$$

The hidden width $w$ determines how many hidden features the head can learn. The output width $d_{\mathrm{out}}$ counts the channels produced by one application of the final projection. It follows from how the predictions are organized.

Start with a linear head and consider a one-hidden-layer MLP as an alternative. Choose a few hidden widths based on the input feature width and the parameter budget. A deep head is unnecessary as an initial assumption. Two linear layers without an intervening activation compose to another linear map, or an affine map if biases are included. A narrow intermediate layer limits the rank of its linear part. With an intervening activation, a narrow layer gives a nonlinear bottleneck.

### 6.2 Specify exactly what the outputs share

Record whether the outputs share the readout, the hidden layers, the final projection, and the mechanism that produces output conditions or queries. Decide which differences the input features can express and which require distinct head parameters.

| Available features and required outputs | Candidate design | Assumption to check |
| --- | --- | --- |
| One shared feature vector $u$ must produce a fixed $H\times D$ set of values at once. | Use `Linear(d, H*D)`, optionally after a shared MLP. | Each forecast step can assign different weights to the same features. Does $u$ contain the evidence for all steps? |
| Each forecast step already has a feature vector $u_h$, and the features have the same meaning across steps. | Apply the same `Linear(d, D)` or the same MLP to each $u_h$. | Step-specific predictions can arise from different features under a common mapping. Does any step also need its own mapping? |
| There is one shared feature vector, and the steps differ mainly in their baseline levels. | Use a common linear map with a step-specific bias. | Feature effects remain constant across steps. Is an additive baseline difference sufficient? |
| There is one shared feature vector, but the effect of a feature varies with the forecast step. | Use step-specific projections, or allow the step condition to interact multiplicatively or nonlinearly with the features. | Concatenating a step encoding $e_h$ immediately before a linear layer gives $W[u;e_h]=W_1u+W_2e_h$. The second term supplies a step-dependent bias, while the coefficient on $u$ stays fixed. |
| Tasks can reuse some processing but return quantities with different meanings. | Share hidden layers, then use task-specific projections or slices of one projection and apply each task's output transformation. | Which computations can be shared, and which tasks need a different readout or a dedicated branch? A difference in units alone gives no reason to duplicate the hidden layers. |
| Many outputs follow a small number of common patterns. | Use a low-rank projection or predict coefficients for a small set of basis functions. | Check whether the common patterns capture the differences that matter for prediction. |

For a step condition that must change feature effects, feature-wise linear modulation (FiLM) uses the condition to scale and shift features. A hypernetwork can generate the weights applied to the features. Concatenating $u$ and $e_h$ before a nonlinear hidden layer also allows their effects to interact. [Perez et al., *FiLM*][film] · [Ha et al., *HyperNetworks*][hypernetworks]

When different outputs use features in similar ways, a shared hidden mapping or final projection reduces the number of parameters that need separate estimates. This makes sharing worth comparing when labels are scarce. If the relationships differ, retain output-specific projections or small branches. A low-rank head requires a further assumption that a few shared patterns can describe the outputs. Limited supervision alone does not establish that structure.

| Candidate | Hypothesis to test |
| --- | --- |
| Shared projection | The same feature-to-output mapping applies across the prediction targets. |
| Output-specific projections | The outputs require different feature weights. |
| Shared hidden layers with small branches | The shared layers capture reusable processing, and the branches can express the remaining differences. |
| Conditional MLP | Object or time conditions need to change how sample features affect the prediction. |
| Low-rank head | The outputs share enough structure to justify the capacity restriction. |

### 6.3 Configure the layers inside the head

Record the hidden activation, any normalization of hidden features, the widths of bottlenecks and branches, any initial output scale tied to the meaning of a prediction, and where the final output transformation takes place.

| Output | Possible initialization |
| --- | --- |
| Regression mean | Set the final bias to the target mean, usually zero in standardized units, and initialize the final weights at a small scale. |
| Logits for imbalanced classification | For binary probability $p$, set the bias to the prior log odds $\log\!\left(p/(1-p)\right)$. For multiclass softmax with priors $p_k$, use $\log p_k$. A foreground-prior bias is used in RetinaNet. [Lin et al., *Focal Loss for Dense Object Detection*, Section 3.3][prior-bias] |
| Variance or scale | Choose the bias so that the initial variance is close to the data variance. If the variance itself is parameterized as $\operatorname{softplus}(a)$, an initial variance $\sigma_0^2$ gives $b=\operatorname{softplus}^{-1}(\sigma_0^2)$. |
| Quantiles | Start the quantiles at the empirical quantiles. For a head parameterized by successive increments, use the observed spacing between neighboring quantiles to set the initial increments. |

Apply normalization to final regression outputs or distribution parameters only when it preserves their required meaning. Normalization couples values along the axes used to compute its statistics.

- After a single scalar output, `LayerNorm(1)` removes all dependence on that scalar. With a learned affine transformation, only its bias remains. [Layer normalization][layer-norm]
- Layer normalization across a sample's $D$ regression outputs subtracts their mean and rescales them by their within-sample spread. The resulting values no longer carry their original level and units. [Layer normalization][layer-norm]
- Batch normalization makes one sample's prediction depend on the other samples whenever it uses current-batch statistics. During evaluation, a layer configured to use stored running statistics uses those instead. [Batch normalization in training and evaluation][batch-norm]

## 7. Determine the final projection width and assemble the outputs

Design the width of one projection together with the layout of the final result. Suppose the required point forecasts have shape

$$
\widehat{Y}\in\mathbb{R}^{B\times H\times D}.
$$

One projection may produce the entire forecast, all variables for one step, or just one variable at one step. Distribution parameters, quantiles, and class logits add fields of their own. The width depends on the representation immediately before projection.

| Input to the projection | What one application produces | Final projection width |
| --- | --- | ---: |
| One global summary, `[B, d]` | All variables at all forecast steps | $HD$ |
| A representation per step, `[B, H, d]` | All variables at the current step | $D$ |
| A representation per step and variable, `[B, H, D, d]` | One value for the current variable at the current step | $1$ |
| A representation per step, `[B, H, d]`, for Gaussian means and input-dependent variances | Two parameters per variable at the current step | $2D$ |
| A global summary, `[B, d]`, for all Gaussian means and input-dependent variances | Two parameters per variable at every step | $2HD$ |
| A representation per step, `[B, H, d]`, for $Q$ quantiles | All quantiles of all variables at the current step | $DQ$ |
| A representation per position, `[B, N, d]`, for $K$-class classification | Class logits for the current position | $K$ |

Three choices determine the width.

1. Which prediction targets does one application of the projection cover?
2. How many raw parameters does each target require?
3. Which axes are already present in the input to the projection?

Include any extra class required by the supervision interface, such as a blank symbol or a "no object" class, in the class width. This defines what the head must emit. The learning procedure determines how alignment or matching uses it.

After projection, specify how to reshape the tensor and what every resulting axis means. Assign channels to means, scales, classes, or quantiles. For each field, specify the transformation that enforces its constraints, how $c$ is used to restore units, and what the loss receives. State whether the caller receives raw parameters, predictions, or quantities derived from the parameters.

The resulting **output head specification** should be detailed enough to implement.

| Part of the specification | Decision |
| --- | --- |
| Prediction meaning | What does each output value represent? |
| Training criterion | Which loss or scoring rule targets the intended quantity for each field? |
| Output structure | Which fields and axes are present, and what are their sizes? |
| Constraints | Which values or relationships must satisfy a constraint, and how will it be enforced? |
| Feature interface | What information must the upstream network supply? Which additional quantities $c$ does the head need? |
| Readout | How will the head extract the information for each prediction from those features? |
| Head configuration | Which operations and parameters are shared? Which outputs have their own branches? What are the hidden widths and initial settings? |
| Final projection | Which outputs does one application of the projection produce, and what width does that require? |
| Output assembly | How will the head split the channels, transform the fields, restore units, and return the results? |
| Training interface | Which raw or transformed outputs does the loss receive, and in what units or parameterization? |
| Supervision requirements that affect the head | Does supervision require an additional field, special class, projection, or auxiliary head? |

Include a training requirement here when it determines the meaning of an output or changes this specification. Examples include the loss associated with a field, the form that loss expects, and an extra class or head needed during training.

[lstm]: https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html
[attention-pooling]: https://proceedings.mlr.press/v97/lee19d/lee19d.pdf
[film]: https://arxiv.org/abs/1709.07871
[hypernetworks]: https://arxiv.org/abs/1609.09106
[prior-bias]: https://arxiv.org/pdf/1708.02002
[layer-norm]: https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
[batch-norm]: https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html
