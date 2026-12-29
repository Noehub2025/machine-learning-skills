# Specify the predictions

**Contents**

[1. Define what each prediction means](#1-define-what-each-prediction-means) · [2. Derive the required values and their constraints](#2-derive-the-required-values-and-their-constraints) · [3. Organize the output axes and multitask predictions](#3-organize-the-output-axes-and-multitask-predictions)

## Starting point

For each requested result, identify the prediction unit, its coordinates or identity, and the quantity returned. Derive its independent raw parameters and required constraints before fixing tensor axes. Preserve one output per required time or member. For multiple targets, establish their label coverage before deciding what they can share. Specify separately what the training objective consumes and what the caller receives.

## Scope and notation

An output head reads the features it needs from the upstream network, maps them to raw outputs, and converts those outputs into predictions with the meaning and constraints the task requires.

$$
Z \xrightarrow{\text{readout } R} u
  \xrightarrow{\text{learned mapping } G} a
  \xrightarrow{\text{output transformation } \phi} \widehat{y}.
$$

In full, $u=R(Z;q)$, $a=G(u)$, and $\widehat{y}=\phi(a;c)$. Both $q$ and $c$ are optional. A readout that needs no query takes the form $R(Z)$. An output transformation that needs no additional information takes the form $\phi(a)$.

| Symbol | Meaning | What to decide |
| --- | --- | --- |
| $Z$ | Features supplied by the upstream network. There may be one vector per sample, time step, spatial location, or object. | Which features must reach the head? Which axes must remain available, and what feature width does the head receive? |
| $R$ | The **readout** selects, combines, or arranges upstream features for a prediction. | Can the head use an existing summary, select one position, or pool several? Do different outputs need to read different features? |
| $q$ | An optional query or condition that identifies the requested forecast step, object, or task. | Should the readout depend on which output is requested? Is the query learned or constructed from known information? |
| $u$ | The features returned by the readout and passed to the learned mapping. | Do all outputs use one feature vector, or does each have its own? |
| $G$ | The learned mapping in the head, including any hidden layers and the final projection. | Is a linear layer sufficient? If using a multilayer perceptron (MLP), how wide should its hidden layers be? Which parameters are shared, which outputs need branches, and how wide is the final projection? |
| $a$ | Raw outputs, before probability conversion, constraints, or assembly into the returned result. | Which channels contain class logits, means, raw variance parameters, or other fields? |
| $\phi$ | The transformation that gives the raw outputs their required meaning, structure, and constraints. | How will the head produce probabilities, ensure positive variances, construct a covariance matrix, split task fields, and restore shapes and units? |
| $c$ | Optional quantities used in the transformation and supplied independently of the head's learned parameters, such as a reference forecast, standardization statistics, or a validity mask. | Which quantities are available during training and deployment, and how will they reach the transformation? |
| $\widehat{y}$ | The returned prediction, such as a point forecast, class probabilities, or distribution parameters. Use $\widehat{\theta}$ when the distinction between parameters and a predicted value matters. | What will the caller receive, and how should it interpret each value? |

Training and deployment often use different parts of $\phi$. A cross-entropy loss can take logits directly. A Gaussian negative log-likelihood can be written in terms of a mean and log variance, while a loss defined in terms of a mean and variance requires the variance conversion before the call. At deployment, the caller may instead need probabilities, variances, or values in the original units. [Cross-entropy input][cross-entropy] · [Gaussian loss with a variance argument][gaussian-nll]

- **Training interface.** Specify which outputs the loss receives and how each is expressed.
- **Prediction interface.** Specify which quantities the caller receives and what each means.

## 1. Define what each prediction means

Define each prediction before assigning output channels.

| Property | Question | Consequence for the head |
| --- | --- | --- |
| Prediction target | Which sample, object, location, future time, or task does this prediction describe? | Establishes output identity and indexing. |
| Meaning of the value | Is it a mean, median, quantile, probability, score, or distribution parameter? | Determines the fields and their interpretation. |
| Training criterion | Which loss or scoring rule targets that quantity? | Establishes the correspondence between each field and its loss. |
| Units and scale | Is the value in the original units, standardized, on a log scale, or expressed as a change from a reference? | Determines parameterization and conversion. |
| Intended use | Will the caller use the value directly, choose a class, rank items, construct an interval, or draw joint samples? | Determines which quantities the head must return. |
| Relationships among outputs | Must outputs satisfy a sum, an ordering, a geometric constraint, or a joint probability model? | Determines which outputs must be constructed together. |

The same scalar head can estimate different quantities. For a given input, the conditional mean minimizes expected squared error, a conditional median minimizes expected absolute error, and a conditional quantile at a specified level minimizes expected pinball loss at that level. For a distributional prediction, the chosen distribution defines its parameters, and a scoring rule such as negative log-likelihood fits them to observations. Record the criterion associated with each field. This is the part of the learning procedure needed to interpret the output. [Gneiting, *Making and Evaluating Point Forecasts*][point-forecasts]

## 2. Derive the required values and their constraints

Distinguish the result the caller needs, the raw parameters the head must produce, and the form the loss accepts. For example, the head can produce a log variance and the caller can receive a variance. The loss interface determines which form to supply during training.

| Prediction requirement | Typical head output before conversion | Number of raw scalars | Constraint or conversion |
| --- | --- | ---: | --- |
| One continuous point prediction | One real value | $1$ | Specify units, range, and inverse transformation. The loss determines whether the value targets a mean or a median. |
| Binary probability | One logit | Usually $1$ | Convert the logit to a probability. A two-logit representation is also possible. |
| One of $K$ mutually exclusive classes | One logit per class | Usually $K$ | Specify the class axis and convert logits to probabilities along that axis. |
| One of $K$ ordered levels, such as a rating or severity grade | A score and $K-1$ thresholds in a cumulative link model | $1+(K-1)$ across score and thresholds | Keep the thresholds strictly increasing. Global thresholds can be learned once, leaving one score per sample. This models the ordering of discrete levels. [McCullagh, *Regression Models for Ordinal Data*][ordinal] |
| $K$ labels that can coexist | One logit per label | $K$ | Interpret each label probability separately. Their sum is unrestricted. |
| One leaf class in a hierarchy | A logit for each leaf, followed by a softmax over leaves | Number of leaves | For mutually exclusive, exhaustive leaves, sum the descendant leaf probabilities to obtain the probability of a parent. |
| One leaf class, with an explicit choice among each parent's children | A group of child logits per parent, with softmax within each group | Sum of the child counts when every group uses a full softmax | Each group gives probabilities conditional on reaching that parent. In a tree, multiply along the path to obtain a node's probability. |
| Labels from multiple branches of a hierarchy | A score per predicted node, with a consistency transformation or constrained decoding | Usually the number of predicted nodes | A positive child label implies positive ancestor labels. Returned probabilities must satisfy $p(\text{child})\leq p(\text{parent})$. |
| $Q$ quantiles of one variable | One value per quantile | $Q$ | Specify the levels and enforce or check nondecreasing values in level order. The levels are usually fixed. Supplying a level as an input gives a conditioned head, as in [Section 6](output-readout-and-head.md#6-choose-the-head-mapping-hidden-width-and-parameter-sharing). |
| An input-dependent Gaussian mean and variance | A mean and an unconstrained variance parameter | $2$ | Convert the variance parameter to a positive variance. |
| A univariate mixture of $M$ components, each with a mean and scale | Mixture-weight logits, component means, and raw scale parameters | $3M$ | Apply softmax to the weights and a positive transformation to the scales. [Bishop, *Mixture Density Networks*][mixture] |
| A count | A Poisson rate, or a negative binomial mean and dispersion | $1$ or $2$ | Use positive parameters. The resulting distribution has support on the nonnegative integers. |
| An input-dependent joint Gaussian in $m$ dimensions | A mean vector and a covariance parameterization | Full triangular factor: $m+m(m+1)/2$. Diagonal plus rank $r$: $m+m+mr$. | For a Cholesky factor, require positive diagonal entries and allow unrestricted entries below the diagonal. For a low-rank factor plus a diagonal covariance term, keep the diagonal term positive. |
| A set with a variable number of objects | $S$ fixed slots, each with class logits including a "no object" class, plus object attributes | $S(K+1+A)$ for $K$ object classes and $A$ scalar attribute outputs per slot | Matching assigns targets to slots. Count "no object" in the class width. [Carion et al., *End-to-End Object Detection with Transformers*][set-prediction] |

When a classification loss accepts logits, pass the logits directly and apply the probability conversion once, where the interface requires it. For distributional outputs, distinguish the mean, variance, standard deviation, and covariance factor. An input-dependent variance needs an output that can vary across samples. A fixed or globally learned variance can be supplied without a per-sample variance head.

A full covariance requires a quadratic number of values in $m$. For $H$ forecast steps and $D$ variables modeled jointly, $m=HD$, so the covariance requires $O(H^2D^2)$ values per sample. When that is too large, consider a diagonal, diagonal-plus-low-rank, or other structured covariance.

For hierarchical multilabel predictions, independent sigmoids can assign a child a higher probability than its parent. A constraint layer can enforce the probability ordering. Adding the ancestors of each predicted label during decoding makes the returned label set consistent, while leaving the original probabilities unchanged. [Giunchiglia and Lukasiewicz, *Coherent Hierarchical Multi-Label Classification Networks*][hierarchy]

| Constraint | Output design |
| --- | --- |
| Unbounded real value | Start with a linear output. |
| Positive scale or variance | Use a positive transformation such as softplus and specify any numerical floor. With an exponential transformation, account for overflow. |
| Known lower and upper bounds | Choose a transformation for the interval. Check whether the output must attain either endpoint exactly. |
| Components must sum to a known total | Construct the components to satisfy the sum. Multiplying a softmax by a nonnegative total also makes each component nonnegative. If signed components are valid, center the values and add their required mean, or project onto the sum constraint. |
| Ordered outputs | Choose an ordered parameterization and specify whether ties are allowed. |
| Change relative to a reference | Predict a correction and combine it with the reference supplied in $c$. |

Apply each constraint in the units and scale where it holds. For example, a positive target can have negative standardized values. Enforce positivity on the quantity in its original units when that is where the requirement applies.

## 3. Organize the output axes and multitask predictions

### 3.1 Give each axis a defined meaning

Distinguish the batch axis, any time, spatial, object, or forecast-step axes, the target-variable axis, the class axis, and any quantile or distribution-parameter axis. Let $B$ be the batch size, $H$ the number of forecast steps, $D$ the number of target variables, $K$ the number of classes, and $Q$ the number of quantile levels.

| Output | Example shape | Axis meanings |
| --- | --- | --- |
| Multistep point forecast | `[B, H, D]` | Sample, forecast step, variable |
| Multistep classification | `[B, H, K]` | Sample, forecast step, class |
| Multistep quantile forecast | `[B, H, D, Q]` | Sample, forecast step, variable, quantile level |
| Multistep Gaussian parameters | `[B, H, D, 2]` | The last axis contains the mean and the raw variance parameter for each sample, step, and variable. |

These shapes describe the output layout. [Section 7](output-readout-and-head.md#7-determine-the-final-projection-width-and-assemble-the-outputs) determines the width of the final linear layer from the features it receives.

The examples use **direct multistep prediction**. One forward pass produces all forecast steps. An autoregressive or iterative design that repeatedly calls a one-step head and feeds an earlier prediction back as input needs a separate choice of readout and sharing. Errors can also propagate through the feedback path.

### 3.2 Define each task's outputs before choosing what to share

For a model that performs classification and continuous prediction together, define each interface separately.

| Task | Output | What can be shared | What to specify for the task |
| --- | --- | --- | --- |
| Classification | Logits of shape `[B, K]` | Upstream features, part of the readout, or hidden layers | Class meanings, final projection, and probability transformation |
| Multistep regression | Values of shape `[B, H, D]` | Upstream features or hidden layers | Forecast-step identity, units, and range constraints |
| Auxiliary prediction during training | The structure the auxiliary task requires | Relevant intermediate features | Where the head reads features, what its outputs mean, and whether to retain it at deployment |

Tasks with different outputs can share earlier processing. A single large projection can also produce channels that are later split by task. In either arrangement, define the meaning and conversion of each field separately.

[cross-entropy]: https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
[gaussian-nll]: https://docs.pytorch.org/docs/stable/generated/torch.nn.GaussianNLLLoss.html
[point-forecasts]: https://arxiv.org/abs/0912.0902
[ordinal]: https://doi.org/10.1111/j.2517-6161.1980.tb01109.x
[mixture]: https://research.aston.ac.uk/en/publications/mixture-density-networks/
[set-prediction]: https://arxiv.org/abs/2005.12872
[hierarchy]: https://proceedings.neurips.cc/paper_files/paper/2020/file/6dd4e10e3296fa63738371ec0d5df818-Paper.pdf
