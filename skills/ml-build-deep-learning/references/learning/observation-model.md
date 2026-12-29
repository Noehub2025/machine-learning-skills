# Use a known process to supervise predictions through observations

## Starting point

Use a known forward process when it maps a proposed latent answer to an observable training target. Check which distinct answers the observations cannot distinguish and how the training signal reaches the unknown quantity.

## 3.9 Use a known process to supervise predictions through observations

Consider indirect supervision when the quantity of interest is difficult to label but its relationship to a measurement is known. With known image blur, for example, predict a sharp image, blur that estimate, and compare it with the observed image. If the blur kernel has zero response at certain frequencies, content at those frequencies never appears in the observation. Matching the observation cannot determine it.

Let $y$ be the observation, $f_\theta(y)$ the network's estimate of the unknown quantity, $\theta$ its parameters, $A$ the known measurement process, and $\ell_{\mathrm{obs}}$ a loss in observation space. One possible objective is

$$
L_{\mathrm{obs}}(\theta) = \ell_{\mathrm{obs}}\!\left(A(f_\theta(y)),y\right).
$$

This trains the network to produce estimates that explain the observation. A reliable measurement relationship can rule out some implausible results even when direct ground truth is unavailable.

| Condition | Starting point or adjustment | Purpose |
| --- | --- | --- |
| The measurement process is reliable and differentiable. | Keep the process fixed and train the predictor through the observation loss. | Use the known relationship as supervision. |
| Complementary observations or multiple views are available. | Combine their constraints. | Narrow the set of consistent solutions. |
| Several predictions produce the same observation. | Add other justified observations, supervision, or priors. | Address the ambiguity left by measurement consistency. |
| The measurement process is approximate. | Allow for noise and approximation error in the objective. | Avoid enforcing an inaccurate relationship exactly. |
| Measurement-process parameters must also be learned. | Constrain the respective meanings of the process and the predictor. | Keep them from changing together in ways that trivially reduce the error. |
| The objective involves input derivatives, an inner solve, or a nondifferentiable operation. | Choose a complete method with an appropriate differentiation procedure. | Give parameters the intended learning signal. |

**Training and use.** The observation loss reaches the predictor through the specified computations. Even when the measurement operator is fixed, preserve its derivative with respect to the predicted input, as described in [Section 5.2](training-objectives-and-stages.md#52-write-each-loss-as-a-calculation-and-an-update-rule). Use the network estimate or the prescribed restoration procedure at inference. When the measurement map is many-to-one, a small observation loss cannot identify a unique correct unknown.
