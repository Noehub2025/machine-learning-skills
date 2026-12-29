# Choose and Evaluate Quantiles

Use quantile predictions when a decision needs an upper or lower estimate, a tolerable exceedance rate, or different penalties for underprediction and overprediction. These choices apply to numerical outcomes, not only forecasts. [Decision-based scoring][quantile-targets]

## Choose the quantile level

When the prediction sets a quantity such as stock or capacity, first determine whether the requirement specifies a tolerable shortage rate or costs for shortages and surplus. An expected value alone does not specify how often that quantity will be insufficient. A quantile specifies a value at or below which a given proportion of outcomes should fall.

Distinguish choosing a quantity from assessing a fixed quantity. Given a permitted shortage rate, predict the corresponding demand quantile to set stock. Given a stock quantity, predict the probability that demand exceeds it and use [Probability values](probability-scores.md#probability-values).

In inventory planning, stock below demand leaves orders unfilled; stock above demand incurs storage or waste costs. Higher shortage costs call for a higher demand quantile. Pinball loss gives different penalties to underprediction and overprediction, so it can reflect this tradeoff. The cost-based choice below applies when those costs are constant per unit. [Inventory forecasting practice][inventory-forecasting]

The level \(0<\tau<1\) sets that proportion. Choose it from the required rate or constant unit error costs before comparing models:

| Required prediction | Quantile level |
| --- | --- |
| The median, with equal penalties per unit of underprediction and overprediction. | \(\tau=0.5\). |
| Set an upper estimate intended to be exceeded in only 10% of cases, such as planned capacity for uncertain demand. | \(\tau=0.9\). For a continuous outcome, the target is its 90th percentile given the inputs. |
| Set a lower estimate that actual outcomes should fall below in only 10% of cases, such as supply that planning can rely on. | \(\tau=0.1\): the 10th percentile for a continuous outcome. |

For an upper estimate that should be exceeded in only 5% of cases, use \(\tau=0.95\). [Quantile targets][quantile-targets]

When each unit of underprediction costs \(C_u>0\) and each unit of overprediction costs \(C_o>0\), with both unit costs constant, choose

\[
\tau=\frac{C_u}{C_u+C_o}.
\]

For a simplified inventory decision, suppose each unit of shortage costs nine times as much as each leftover unit. If the predicted amount sets the stock level and these unit costs are constant, use \(\tau=0.9\). Use the actual cost function for fixed fees or varying unit costs. [Constant unit costs and the target quantile][quantile-costs]

For predicted quantile \(q\) at the chosen level and observed value \(y\), calculate pinball loss and average it over evaluation cases:

\[
\rho_\tau(y-q)=\tau\max(y-q,0)+(1-\tau)\max(q-y,0).
\]

Lower is better. When \(y>q\), the loss is \(\tau\) times the underprediction; when \(q>y\), it is \(1-\tau\) times the overprediction. At \(\tau=0.5\), mean pinball loss is half the mean absolute error and gives the same model ordering. Higher levels penalize underprediction more; lower levels penalize overprediction more. [Quantile scoring][quantiles]

In the inventory example with \(\tau=0.9\), predicting ten units too few gives loss \(0.9\times10=9\); predicting ten too many gives \(0.1\times10=1\). Average this loss over the same products and periods to compare models. The unequal penalties reflect the chosen cost ratio, while the penalty for surplus prevents a model from avoiding shortages simply by predicting excessive stock.

Score each output at its intended level. Keep levels and weights fixed across candidates; changing \(\tau\) to obtain a lower score changes the required prediction. For several quantiles, predictions must not decrease as their levels increase. When use requires an upper or lower bound, also report how often observations violate it, including required subgroups. A lower pinball loss does not establish that the permitted violation rate was met.

[inventory-forecasting]: https://www.amazon.science/latest-news/the-history-of-amazons-forecasting-algorithm
[quantiles]: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_pinball_loss.html
[quantile-targets]: https://scikit-learn.org/stable/modules/model_evaluation.html#which-scoring-function-should-i-use
[quantile-costs]: https://ocw.mit.edu/courses/15-772j-d-lab-supply-chains-fall-2014/6952be57b43aa185119c6f114908bcc5_MIT15_772JF14_Newsboy.pdf
