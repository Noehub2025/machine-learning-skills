# Training objectives that depend on an inner solve

## Starting point

When prediction calls a solver, specify its inputs, solution and returned loss. Establish how gradients through that solution are obtained, which assumptions support them, and how solver accuracy affects training and prediction.

## 4.8 Training objectives that depend on an inner solve

An outer training objective may first need the solution to an optimization problem, equilibrium equation, or other inner problem. Use a complete reference for the selected method. Specify:

- What the inner solution represents.
- Which parameters or behaviors the outer objective should change.
- Whether to differentiate through a fixed number of unrolled steps or to use applicable implicit differentiation at a solution.
- Whether prediction must still run the inner solve.

Solver accuracy, termination criteria, and derivative approximations affect both the result and the update direction. OptNet makes a quadratic program a differentiable layer by implicitly differentiating its optimality conditions. Deep equilibrium models output the solution to an equilibrium equation and also train by implicit differentiation, without storing the forward iteration history. [Amos and Kolter, 2017][amos-and-kolter-2017] · [Bai et al., 2019][bai-et-al-2019]

[amos-and-kolter-2017]: https://arxiv.org/abs/1703.00443
[bai-et-al-2019]: https://arxiv.org/abs/1909.01377
