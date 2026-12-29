# Evaluate Time-to-Event Predictions

Choose the score from the required answer: an event probability by a deadline, an estimated event time, the order of events, or probabilities across time. Define the target event, the starting point for measuring time, and the time unit. For predictions updated after an event-free period, distinguish remaining time from total time since the original starting point. Set deadlines from the decisions the predictions support. [Prediction outputs][outputs]

Check which outcomes are known before scoring. Right censoring gives a last event-free time; left or interval censoring gives an upper bound or an interval containing the event. These observations do not supply exact event times. Keep their bounds. For interval methods, check whether inspection times may depend on event risk; a method assuming independent inspections is unsuitable when that dependence is present. Unknown outcomes are neither negative labels nor reasons to discard records. A competing event prevents the target event from occurring afterward. [Observation assumptions][interval-ranking]

Some scores below use inverse probability of censoring weighting: observed outcomes receive more weight to represent cases whose outcomes could no longer be observed. Choose the information used to estimate observation probabilities so that, among cases sharing that information, the chance of remaining observed does not depend further on the event time or the prediction being scored. Independence of event and censoring times alone is insufficient: censoring can retain more cases on which one candidate predicts well and make its score too favorable. [Censoring and prediction errors][prediction-error]

Estimate these conditional observation probabilities accurately and use the same estimates across candidates. They must be positive throughout the times needed by the score. Small probabilities produce large weights; inspect their influence and the event counts before interpreting a difference. An unsupported time range cannot supply a reliable comparison. [Censoring-weight assumptions][weights]

## Probability by a deadline

Use a deadline probability when an action depends on whether the event will occur within a specified period. For each case, the model must supply the probability of that event by the deadline, not just a risk score or a predicted event time.

Construct the deadline outcome from the observations. It is one if the target event occurred by then and zero if observation confirms that it had not occurred by then. Observation ending earlier, or an event interval spanning the deadline, leaves the outcome unknown. If all deadline outcomes are known, use [Probability values](probability-scores.md#probability-values). If probabilities become class decisions, add [Binary decisions](classification-decisions.md#binary-decisions); preserve its tuning and independent-evaluation boundaries.

For the actual probability of the target event, a known competing event first gives outcome zero. The model must predict cumulative incidence: the probability of the target event by the deadline before a competing event. Treating competing events as ordinary loss to follow-up evaluates a different probability. If event intervals leave their order unknown, do not assign zero solely because a competing event was observed. [Competing-event targets][competing]

When some outcomes are unknown, use a probability-score estimator that accounts for the censoring and any competing events. A time-dependent Brier score evaluates squared probability errors. For the single-event, right-censored case, let \(U_i\) be the event or censoring time, \(\delta_i=1\) for an observed event and zero otherwise, and \(p_i(t)\) the predicted event probability by deadline \(t\). Let \(\hat G_i(u)\) estimate the probability of remaining uncensored past \(u\), given the censoring-model variables. Then

\[
\widehat B(t)=\frac{1}{n}\sum_{i=1}^{n}\left[
\frac{I(U_i\le t)\delta_i(1-p_i(t))^2}{\hat G_i(U_i^-)}
+\frac{I(U_i>t)p_i(t)^2}{\hat G_i(t)}\right].
\]

Here \(n\) counts all evaluated cases, \(I\) is a zero-or-one indicator, and \(U_i^-\) means just before \(U_i\). The first term scores observed events by the deadline; the second scores cases observed event-free through it. Earlier censoring contributes zero to the sum but remains in \(n\). Calculate only applicable terms; a required zero denominator makes the estimate unavailable. Lower is better. Preserve the evaluator's time-tie rules and check whether it expects event probabilities or their complements, survival probabilities. [Time-dependent Brier score][brier]

For interval-censored outcomes or competing events, use an estimator supporting those observations; the formula above is for neither of these extensions. Keep interval bounds and event types as inputs. If a method estimates missing outcomes, use a common estimation procedure across candidates rather than treating each candidate's predictions as its own evaluation labels. [Interval-censored probability evaluation][interval]

Use [Check calibration](probability-scores.md#check-calibration) to form probability groups and assess their predictions at the required deadline. With unknown outcomes, replace raw positive fractions with estimates that account for censoring. Without competing events, one minus a Kaplan-Meier survival estimate is a starting choice when censoring and event time are independent within each group. With competing events and exact or right-censored times, use cumulative incidence estimates, such as Aalen-Johansen under independent censoring within each group. Interval observations need an interval-compatible estimator. The purpose remains comparing predicted probabilities with event frequencies. [Calibration][calibration], [Competing-event calibration][competing]

## Event-time estimates

Use time-error metrics when predictions determine a date or duration and mistakes matter in units of time. Specify whether the required point prediction is a mean, median, or another quantile. The median is suitable for equal penalties per unit of early and late prediction; other error costs can require another target. Use [Choose the error scale](numeric-errors.md#choose-the-error-scale) for means and medians, or [Choose the quantile level](quantile-scores.md#choose-the-quantile-level) for other quantiles and their error penalties.

For inputs \(x\), let \(F(t\mid x)\) be the predicted probability of the target event by time \(t\). A predicted quantile at level \(0<\tau<1\) is

\[
\hat q_\tau(x)=\inf\{t:F(t\mid x)\ge\tau\}.
\]

This is the earliest time at which the predicted event probability reaches \(\tau\). Use \(\tau=0.5\) for the median. A median or another quantile is a prediction, not a performance score. If the curve does not reach the required probability within the supported time range, report that the quantile cannot be obtained there. Do not substitute the last observation time; extending the curve requires additional assumptions. [Point predictions and their errors][time-errors]

When all event times are known, apply the corresponding numerical or quantile score directly. With censored event times, estimate that same error while accounting for the missing outcomes. One option for right censoring is inverse probability of censoring weighting. For a chosen per-case error \(\ell\), predicted time \(\hat t_i\), observed time \(U_i\), and indicator \(\delta_i\) equal to one for an observed event and zero otherwise, estimate

\[
\widehat L=\frac{1}{n}\sum_{i:\delta_i=1}
\frac{\ell(U_i,\hat t_i)}{\hat G_i(U_i^-)}.
\]

Here \(n\) includes censored cases. The denominator \(\hat G_i(U_i^-)\) estimates the probability of remaining observed just before the event, conditional on the censoring-model variables. Use the error selected for the target: absolute error for a median, squared error for a mean, or pinball loss for another quantile. Their definitions remain in the existing guidance. Simply averaging observed-event errors omits the correction for incomplete observation. Do not report unrestricted event-time accuracy when follow-up cannot support the late-event contributions. Interval-censored errors need an estimator using the bounds, not their midpoints. [Censored time-error evaluation][time-errors]

With competing events, first-event time and time to a particular event are different targets. Do not score the competing event's time as if it were the target event's time, or apply the single-event weighting formula by silently censoring it. A target event that may never occur also need not have a finite median. Retain a deadline probability when that is the required answer. [Competing-event targets][competing]

## Event order

Use concordance to evaluate whether the model places earlier events ahead of later ones. This supports prioritization by event timing, but does not establish accurate event dates or probabilities. Keep those evaluations when the decisions need them. [Concordance][concordance]

For exact or right-censored times without competing events, two different observed times give a comparable pair when the earlier time is an observed event. If the earlier time is only the end of observation, their event order is unknown. Let \(\mathcal P\) contain comparable pairs \((i,j)\), with case \(i\) having the earlier event. Let larger risk scores \(r_i\) predict earlier events. Harrell's concordance estimate is

\[
\widehat C=\frac{\sum_{(i,j)\in\mathcal P}[I(r_i>r_j)+\frac{1}{2}I(r_i=r_j)]}{|\mathcal P|}.
\]

The indicator \(I\) is one for a true condition and zero otherwise. Higher is better; no comparable pairs means no score. Preserve the evaluator's event-time and score-tie rules. Harrell's estimate can become optimistic with censoring; use an inverse-probability-weighted estimator, such as Uno's concordance, when its observation assumptions and time-range requirements hold. Interval censoring requires a ranking estimator that uses the observed bounds. [Weighted concordance][weighted], [Interval-censored discrimination][interval-ranking]

If the decision concerns events by one deadline, compare discrimination at that deadline rather than ordering all event times. With known deadline outcomes, use [Classification discrimination](classification-discrimination.md#classification-discrimination). With unknown outcomes, use a time-dependent area under the receiver operating characteristic curve estimator that supports the censoring. For cumulative/dynamic evaluation without competing events, positives experience the event by the deadline and negatives remain event-free through it. With competing events, specify whether negatives include those events or only cases still event-free; these comparisons answer different questions. [Time-dependent discrimination][time-auc], [Competing-event discrimination][competing]

## Probabilities across time

Evaluate a curve when decisions need probabilities over a time range. The model must provide a probability at each evaluated time, not one risk score. If use needs only a few fixed deadlines, evaluate those probabilities separately; a curve-wide score is unnecessary.

The integrated Brier score (IBS) summarizes squared probability errors across a specified time interval. Apply [Probability by a deadline](#probability-by-a-deadline) to calculate each time's Brier score \(\widehat B(t)\), including the appropriate censoring and competing-event treatment. For uniform weighting over \([a,b]\), with \(0\le a<b\),

\[
\mathrm{IBS}_{[a,b]}=\frac{1}{b-a}\int_a^b\widehat B(t)\,dt.
\]

Lower is better. The integral combines probability errors over time; division by the interval length makes it an average. This is the interval-normalized calculation used by scikit-survival. Preserve any required evaluator's different time weighting or normalization. [Integrated Brier calculation][integrated]

Choose \(a\) and \(b\) from the period in which predictions will be used, then check that follow-up supports scoring throughout it. Do not shorten the interval to favor a candidate. For numerical integration, use a common time grid and trapezoidal integration, including the widths between times. Refine the grid until numerical changes are smaller than differences needed for model selection. Retain separate probability and calibration results at important deadlines: a better average can hide worse predictions at one of them.

Use the same event definition throughout the curve. For competing events, evaluate the target event's cumulative incidence rather than substituting an ordinary single-event survival curve. Check that event probabilities stay within zero and one and do not decrease over time. With fully observed event times, [Score full predictive distributions](distribution-scores.md#score-full-predictive-distributions) also applies when the entire distribution is required; its integral over the outcome range differs from this average over a selected interval.

[outputs]: https://jmlr.org/papers/v21/18-772.html
[weights]: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0318349
[prediction-error]: https://jmlr.org/papers/volume24/19-1030/19-1030.pdf
[competing]: https://www.bmj.com/content/377/bmj-2021-069249
[brier]: https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.brier_score.html
[interval]: https://arxiv.org/html/2501.01280v2
[calibration]: https://pmc.ncbi.nlm.nih.gov/articles/PMC7497089/
[time-errors]: https://proceedings.mlr.press/v202/qi23b.html
[concordance]: https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.concordance_index_censored.html
[weighted]: https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.concordance_index_ipcw.html
[interval-ranking]: https://arxiv.org/abs/1806.01760
[time-auc]: https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.cumulative_dynamic_auc.html
[integrated]: https://github.com/sebp/scikit-survival/blob/v0.28.0/sksurv/metrics.py
