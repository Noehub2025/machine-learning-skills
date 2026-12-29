# Diffusion and flow matching

## Starting point

Specify what noisy or interpolated state the model sees, what it predicts there and how the generation procedure uses that prediction. A change of prediction target can require changing the training weights or the solver.

## 4.2 Diffusion and flow matching

Diffusion and flow matching organize generation as a computation conditioned on a stage or time. Define each network output according to how the final generation procedure will use it.

- **Diffusion** uses a chosen perturbation process to construct noisy observations and their stage conditions. Train on noise, clean content, or another parameterized target, then use predictions in the corresponding sampler. [Ho et al., 2020][ho-et-al-2020]
- **Flow matching** specifies a probability path between distributions. A corresponding vector field supplies the training target for a time-conditioned field that generates samples by evolving along the learned dynamics. [Lipman et al., 2023][lipman-et-al-2023]

Specify the quantity the sampler needs, the perturbation process or probability path used in training, how stages or times are sampled, how target parameterization and loss weights fit together, and how the sampler interprets outputs. Recheck the whole arrangement when one component changes. Ordinary restoration and generative denoising can use similar local errors while exposing the model to different conditioning distributions and different final procedures.

**Final use.** Keep the stage- or time-conditioned network. Generate iteratively with the agreed parameterization and sampling procedure, including its step count, solver, and noise schedule.

[ho-et-al-2020]: https://arxiv.org/abs/2006.11239
[lipman-et-al-2023]: https://arxiv.org/abs/2210.02747
