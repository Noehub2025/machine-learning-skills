# Evaluate Predictive Distributions

Use this guidance when the required prediction describes probabilities across the numerical outcome range. If decisions use only specified quantiles, intervals, or event probabilities, evaluate those outputs directly.

## Score full predictive distributions

Use the continuous ranked probability score (CRPS) when the forecast must describe probabilities across the numerical outcome range. For example, a demand forecast supplied to several planners may need to support different stock quantities and capacity limits. A predictive distribution lets each planner obtain probabilities or quantiles for their decision. CRPS compares these distributions by combining probability errors across numerical thresholds into one score in the outcome's units. It evaluates both where probability is placed and how widely it is spread. [Distribution evaluation][distribution-evaluation]

Several fixed limits alone do not require CRPS: event-probability scores at those limits can evaluate that requirement directly. When the full distribution is needed, retain separate checks for any required quantile, interval, or important extreme outcome. A better overall CRPS can coexist with worse predictions in that part of the distribution.

Let \(F(z)\) be the predicted probability that the outcome is at most \(z\), and \(y\) the observed outcome:

\[
\mathrm{CRPS}(F,y)=\int_{-\infty}^{\infty}[F(z)-I(y\le z)]^2\,dz.
\]

Here \(I(y\le z)\) is zero below the observed outcome and one at or above it. At each \(z\), square the difference between that indicator and the predicted cumulative probability, then integrate over \(z\). Average the resulting scores over cases; lower is better. [Gneiting and Raftery, 2007][proper-scores]

Use an established calculation for the predicted distribution when available. If approximating the integral on a grid, include the widths between grid points; an unweighted average is not the integral. Cover the outcome range and account for predicted tails outside it. Widen the range and refine the grid until numerical changes are smaller than the score differences needed for selection, then use the same integration settings across candidates.

Validate the distribution before scoring: probabilities must be valid, and cumulative probabilities must not decrease. Preserve the same outcome definition and units across candidates. Do not use point accuracy alone to compare uncertainty estimates.

[distribution-evaluation]: https://otexts.com/fpp3/toolbox.html#distributional-forecast-accuracy
[proper-scores]: https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf
