# 1. Make the result interpretable

**Once a request arises, what must the recipient receive and what must that result enable them to do?**

Describe the recipient's first step after delivery. **Could two situations present the same result yet call for different next steps?** Check whether the recipient's existing information distinguishes them. If it does not, add the information that would change the decision. An order of priority may suffice to sequence work. The same ordering can imply very different actions when absolute risk matters.

Requirements engineering describes requirements in terms of observable facts in the environment of use and distinguishes the actions each party controls. Human–computer interaction research also emphasizes understanding system limits, clarifying ambiguity and correcting errors. [1, 2] Work back from what the recipient needs to do. Solution and model design determine internal representations, scores and training objectives. Preserve the prescribed meaning, scale and scope of any score that must be delivered externally.

Use the benefit hypothesis in [Chapter I §5](../value/hypothesis.md#5-state-a-testable-hypothesis-about-the-benefit) and the use specification in [Chapter II §5.1](../use/terms.md#51-specify-six-conditions-for-each-use), or an equivalent specification. A **request** is a delivery obligation that must be fulfilled separately. Consult [Chapter VII §1](../tasks/boundaries.md#1-distinguish-shared-task-definitions-from-separate-obligations) if several uses may share requirements. Resolve disagreements about assumed actions or authority to decide or execute in [Chapter IV](../actions/reference.md#1-state-the-course-of-action-the-prediction-assumes) first. Otherwise start with the open issue.

| Recipient's work | What to specify first |
|---|---|
| Interpret a value or judgment | Object, quantity, period and conditions for interpretation |
| Select, compare or jointly use results | Acceptable answers, number due and meaning of order and combinations |
| Use content or check a finding | What is ready for use, what needs review and where to find evidence |
| Continue after an update | Which conclusions still hold and what people who already acted need to receive |
| Confirm an operation or handle an exception | Which step is documented, what remains open and who takes over |

## 1.1 Identify the object and the time the result describes

For a state description or a forecast, check its meaning in one sentence.

> Given [information available by the cutoff] under [conditions or assumed practice], the system reports [state, event or quantity] for [object or set] at [instant or period] so [recipient] can perform [work].

**Define the unit of each result.** A request may require one answer per object, one per object and period, or one for a whole set. Explain how the recipient can match each answer to its object. Row numbers are inadequate if positions can change. With repeated occurrences, distinguish object, event and version of the same event. A stable correspondence need not be transmitted twice.

**Define the fact being reported.** At least one occurrence, a count and the state at period end are distinct. For aggregates specify membership, duplicates and endpoints. For a proportion define numerator and denominator. A zero denominator leaves it undefined. Distinguish any fallback convention from an observed proportion of zero.

For a forecast origin $t_0$, gap $\tau\geq 0$ and duration $h>0$, use the half-open period $[t_0+\tau,\ t_0+\tau+h)$ of [Chapter II §3.2](../use/timing.md#32-distinguish-fixed-and-rolling-targets). If the original period has begun, give its endpoints and state whether the update describes the entire period, the elapsed portion or the remainder. When the recipient needs a total and the system supplies only a forecast for the remainder, specify who supplies the elapsed amount and whether both parts are additive on the same basis.

**For software recipients, agree on a schema and version.** Specify field hierarchy, required fields, types, units and allowed values. In JavaScript Object Notation (JSON), an absent field, an explicit null (`null`), an empty string (`""`) and zero (`0`) differ. A schema can constrain presence, type and enumerated values. Document what these mean in use. [3]

“None detected” presupposes a completed check over the agreed scope with no match. “Unknown” indicates insufficient information. Encode them separately if they lead to different handling. Never assume missing means zero. For parsing failures, missing required fields or unknown states, specify who repairs the result and which independently verified parts remain usable. Prevent default values for ambiguous fields from triggering action.

## 1.2 Choose the quantity and precision the next step requires

State the quantity, units and scale. For a conversion, specify the reference and direction. Name the reference for relative change. Distinguish a difference in proportions from a relative increase. If computation uses a transformed scale, check whether the recipient needs the quantity on its original scale. Follow measurement conventions for units and quantities and determine precision from use. [4]

**Different point forecasts describe different properties of the same future quantity.** For an average under specified conditions, check that the conditional mean exists and is finite. Skewness can place it far from the bulk of the values. Under heavy tails, a few observations can strongly influence its estimate. Substituting the median changes the question if the use requires the mean. [5, 6]

Request a median for a threshold with at least half the probability on each side including the threshold. For the smallest threshold with at least a specified probability of nonexceedance, request the corresponding lower quantile. [5]

Let $Y$ be the quantity under these conditions and $F$ its conditional distribution function. For $0<\alpha<1$, an $\alpha$ quantile $q$ satisfies

$$
\Pr(Y<q)=F(q^-)\leq\alpha\leq F(q)=\Pr(Y\leq q).
$$

All probabilities share the same conditioning. $F(q^-)$ is the left limit. For a unique reporting convention choose $q_\alpha=\inf\{y:F(y)\geq\alpha\}$. With discrete values, mass at the threshold can be substantial. Distinguish “below” from “at most.” The probability of nonexceedance can exceed $\alpha$. Recheck the requirement over permissible thresholds if units constrain the increments.

**Determine precision on the scale used by the recipient.** If $x$ is rounded once to the nearest mark on a uniform scale of step $\delta>0$, yielding $\tilde{x}$ without truncation or saturation, then $x$ lies in

$$
\left[\tilde{x}-\frac{\delta}{2},\ \tilde{x}+\frac{\delta}{2}\right].
$$

The rounding convention determines which endpoints are possible. For a threshold applied to the original value, test whether every possible original yields the same decision. If decisions differ, transmit more precision and recheck, or have an authorized party supply a verifiable comparison computed before rounding. A recipient who must recalculate the margin or change the threshold independently may still need the original value. If a formal rule uses rounded values, specify where rounding occurs. Additional digits reduce rounding loss without establishing better predictive accuracy.

**Distinguish computed, transmitted and displayed values.** Retain sufficient precision for downstream calculations and round at final presentation where possible. [7] With successive rounding in serialization and display, half the last step may understate total error. For nearest rounding on an unchanged scale with no intervening operations, truncation or saturation, the sum of the half-steps bounds absolute error. For significant digits use the step implied by the magnitude at each stage.

## 1.3 Decide when to require probabilities, intervals or a joint distribution

**An ordering suffices if only precedence matters.** Absolute risk and differences require quantities on the appropriate scale. Replacing a score $s$ in $[0,1]$ with $s^2$ preserves order and ties while changing every interior value. A value initially above a fixed probability threshold can fall below it after squaring. Even on the unit interval, ranking performance cannot establish a probability interpretation. [8]

For a probability, define an event with a determinate truth value, object, period, conditioning information and assumed action. Specify whether categories overlap and exhaust the possibilities. Mutually exclusive and exhaustive categories under common conditions have probabilities summing to one before rounding. Simultaneous events generally impose no such constraint. For the probability of at least one event, request that quantity directly or enough joint information to derive it.

**Specify computational precision and treatment of residuals when software checks a probability vector.** Independent rounding can disturb the sum. [9] Let $K$ original probabilities sum to one. If the last value equals one minus the sum of the first $K-1$ rounded probabilities, its error is the negative of their combined signed error. It becomes negative if those rounded values already sum to more than one.

Prefer validation at computational precision with stated numerical tolerances. If reported values must sum to one at fixed precision, agree how to distribute the rounding discrepancy. Check the range $[0,1]$, threshold decisions and ties. For larger discrepancies than rounding and computation can explain, investigate missing or duplicated entries and category definitions before normalization conceals the problem.

| Recipient's question | Result to request | Boundaries to specify |
|---|---|---|
| How likely is an exceedance? | Probability of the specified event | Inclusion of the threshold, single versus sustained exceedance |
| Where might one future observation fall? | Prediction interval or one-sided prediction limit | Population, nominal level, endpoints and any distinct requirements for the two tails |
| How precise is a population parameter estimate? | Uncertainty for that parameter, such as a confidence interval for the mean | Parameter, population and confidence level. A confidence interval for a mean cannot serve as a prediction interval for one future observation. [10] |
| Can recipients change thresholds or compare consequences? | Distributional information over the relevant range | A finite set of probabilities or quantiles may suffice for fixed queries. Other queries can require a predictive distribution over the range. A few quantiles rarely determine a distribution. |

**Whom must the interval cover?** Average population coverage does not imply equal coverage for every subgroup or condition. **What must it cover?** Pointwise coverage concerns each time separately. Simultaneous coverage concerns a whole trajectory at all specified times. Distinguish probability assigned by a predictive distribution, coverage of the construction procedure under repeated use and observed coverage. [11, 12]

**Which dependencies must survive delivery?** With common conditioning and finitely many finite expectations, the expectation of a sum equals the sum of expectations without independence. Quantiles generally do not add. If the recipient only needs a quantile of a total, request it directly. When recipients must combine periods themselves and joint variation affects risk, request a joint distribution or samples preserving dependence. Identify the values from each joint draw. Sorting columns independently and reassembling rows generally destroys the pairing. [12, 13]

## Sources

[1] Zave P, Jackson M (1997). [Four Dark Corners of Requirements Engineering](https://www.pamelazave.com/4dc.pdf). *ACM Transactions on Software Engineering and Methodology*, 6(1), 1–30, §§2, 3.2 and 4.

[2] Amershi S, Weld D, Vorvoreanu M, et al. (2019). [Guidelines for Human-AI Interaction](https://www.microsoft.com/en-us/research/publication/guidelines-for-human-ai-interaction/). *CHI ’19*, Table 1, Guidelines 1, 9 and 10.

[3] Wright A, Andrews H, Hutton B (eds., 2022). [JSON Schema Validation: A Vocabulary for Structural Validation of JSON](https://json-schema.org/draft/2020-12/json-schema-validation). JSON Schema Draft 2020-12, §§6.1.1, 6.1.2 and 6.5.3.

[4] Bureau International des Poids et Mesures (2026). [The International System of Units (SI)](https://www.bipm.org/en/si-brochure-9). 9th edition (v4.01), §§5.4.3 and 5.4.7.

[5] Gneiting T (2011). [Making and Evaluating Point Forecasts](https://doi.org/10.1198/jasa.2011.r10138). *Journal of the American Statistical Association*, 106(494), 746–762, §§3.1 and 3.3.

[6] NIST/SEMATECH. [Measures of Location](https://www.itl.nist.gov/div898/handbook/eda/section3/eda351.htm). *e-Handbook of Statistical Methods*, §1.3.5.1.

[7] National Institute of Standards and Technology (2019). [Rounding Expanded Uncertainties and Calibration Values](https://www.nist.gov/system/files/documents/2019/05/14/glp-9-rounding-20190506.pdf). GLP 9, p. 1, rounding in intermediate calculations.

[8] Niculescu-Mizil A, Caruana R (2005). [Predicting Good Probabilities With Supervised Learning](https://doi.org/10.1145/1102351.1102430). *ICML*, 625–632, §1.

[9] Happacher M, Pukelsheim F (1996). [Rounding Probabilities: Unbiased Multipliers](https://www.math.uni-augsburg.de/htdocs/emeriti/pukelsheim/1996c.pdf). *Statistics & Decisions*, 14, 373–382, introduction.

[10] NIST/SEMATECH. [Prediction](https://www.itl.nist.gov/div898/handbook/pmd/section1/pmd132.htm). *e-Handbook of Statistical Methods*, §4.1.3.2.

[11] Barber RF, Candès EJ, Ramdas A, Tibshirani RJ (2021). [The limits of distribution-free conditional predictive inference](https://doi.org/10.1093/imaiai/iaaa017). *Information and Inference: A Journal of the IMA*, 10, 455–482, §1.

[12] Schefzik R, Thorarinsdottir TL, Gneiting T (2013). [Uncertainty Quantification in Complex Simulation Models Using Ensemble Copula Coupling](https://doi.org/10.1214/13-STS443). *Statistical Science*, 28(4), 616–640, §§1 and 4.1.

[13] Hubverse. [Sample output type](https://docs.hubverse.io/en/latest/user-guide/sample-output-type.html). Scope of sample identifiers and cross-target dependence.
