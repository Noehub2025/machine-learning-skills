# Reconstruction, denoising, and masked prediction

## Starting point

Choose what to hide or corrupt so that predicting the target requires the desired information. Specify what the encoder sees, what the decoder can access and where the reconstruction loss is evaluated. Keep the encoder or predictor needed for delivery.

## 3.3 Reconstruction, denoising, and masked prediction

Use existing content as a target when the goal is restoration itself or learning structure useful for another task. The network predicts content from corrupted observations, partial observations, or information passed through a restricted representation. Artificial masking or corruption lets the original data provide targets. A real restoration task can use paired degraded observations and restoration targets.

| Purpose | What should drive training | Final use |
| --- | --- | --- |
| Denoise, repair, or complete an input. | The content to recover and the degradation encountered in practice. | Keep the network needed for restoration. |
| Learn a representation for another task. | The information and structure the encoder should acquire. | Pass on the encoder and specified features, then train on the task. |
| Reuse local predictions repeatedly during generation. | The prediction required at each stage of generation. | Use the full method paired with its sampler in [Section 4.2](diffusion-and-flow.md#42-diffusion-and-flow-matching). |

Choose the content to predict and the information to withhold according to the purpose.

| Condition | Starting point | Reason |
| --- | --- | --- |
| Exact values or local detail matter. | Predict the corresponding original content. | Directly train the required restoration accuracy. |
| Raw content includes much irrelevant variation for downstream representation learning. | Consider suitable features, symbols, or other targets. | Identify what the target preserves and discards. |
| Copying the input solves the task, but another relationship should be learned. | Change what is hidden, the restricted representation, or the information path. | Make the intended relationship necessary for success. |
| Local interpolation suffices, but a wider context matters downstream. | Change which content is missing and how missing regions are arranged. | Increase the need for wider context. |
| The input reveals almost nothing about the target, but the goal is conditional prediction. | Supply informative context, change corruption strength, or change the target. | Align training with the dependency to be learned. |
| Easy visible positions supply most of the supervision. | Allocate the contributions of visible and predicted positions according to use. | Keep easy positions from dominating. |

For uncertain content, learn a distribution or statistic where appropriate. Whether to change the task depends on the goal. Learning a prior can be useful, although it may not provide the desired conditional prediction ability.

Choose masking rate with the target, context, and final use. In the masked autoencoder (MAE), only visible image patches enter the encoder. A lightweight decoder reconstructs missing pixels, and the loss covers only masked patches. The image experiments masked about 75% of patches. The input arrangement, decoder, and masking rate belong to the same recipe. [He et al., 2022][he-et-al-2022]

**Training and use.** Feed the constructed observation to the network, obtain targets from original content or specified features, and compute the loss at the chosen positions. Update the encoder and prediction modules. If another network produces targets, specify how it produces and updates them. Retain the restoration path for a restoration task or transfer the required features for representation pretraining. Lower reconstruction error shows better performance on this prediction problem. The connection established in [Section 2](choose-learning-procedure.md#2-design-a-learning-procedure-for-the-task-and-conditions) determines what it might teach downstream.

[he-et-al-2022]: https://arxiv.org/abs/2111.06377
