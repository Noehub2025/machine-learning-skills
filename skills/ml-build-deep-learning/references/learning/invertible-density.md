# Invertible density models

## Starting point

Use an invertible transform when the model must support inversion and density evaluation. Choose a tractable Jacobian determinant and base density. Verify invertibility and the likelihood calculation under the actual input transformation.

## 4.4 Invertible density models

Consider a **normalizing flow** when the task needs a computable density, an invertible map, and the ability to generate samples. For a standard flow on continuous variables, design a sufficiently differentiable, dimension-preserving inverse pair. Let $z=g_\theta(x)$ map the data to the base distribution. The change of variables gives

$$
\log p_X(x) = \log p_Z\!\left(g_\theta(x)\right) + \log\left|\det \frac{\partial g_\theta(x)}{\partial x}\right|.
$$

An invertible transformation must also permit efficient computation of its Jacobian determinant for this training procedure. Map data to the base distribution and update the transformation parameters to maximize the data log density. At inference, compute densities or draw from the base distribution and apply the inverse map to generate samples. Real NVP, a real-valued non-volume-preserving flow, uses coupling layers with triangular Jacobians. Weigh density evaluation, the transformation structure, and the costs in both directions. [Dinh et al., 2017][dinh-et-al-2017]

Flow matching can train a continuous normalizing flow. Distinguish the model's transformation, its training objective, and how it computes a density or draws samples. [Lipman et al., 2023][lipman-et-al-2023]

[lipman-et-al-2023]: https://arxiv.org/abs/2210.02747
[dinh-et-al-2017]: https://arxiv.org/abs/1605.08803
