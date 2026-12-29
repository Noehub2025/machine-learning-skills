# Compare Results When Prediction Samples Answers

Use this guidance when deliberate random sampling during prediction affects a candidate or checkpoint comparison. It holds the fitted models fixed and investigates variation in the answers they generate.

## Check variation from random sampling during prediction

Repeat prediction only when score variation from random sampling affects candidate or checkpoint comparison. The saved model and evaluation inputs stay fixed, but new random draws can change the answers and scores. Examples include [Stable Diffusion][diffusion-sampling] with random initial noise and [Llama][token-sampling] with token sampling.

Use the records assigned to the comparison. For a fixed holdout, compare checkpoints on selection records and selected candidates on comparison records. For cross-validation, preserve each fold's model and evaluation records.

If repeated prediction is affordable, start with five complete evaluation passes per model or checkpoint. Use fewer passes if five would exceed the available evaluation budget. [AI Agents That Matter, Figure 1 and Table A1][prediction-repeats]

Choose the prediction seeds before starting and use the same list for the models being compared. Each pass generates new sampled outputs for the same evaluation cases, then scores them with the established evaluator. Keep weights, sampling settings, outputs per input, and any combination rule fixed; change only the prediction seed. Previously completed passes can supply their matching seeds' results when the model, inputs, prediction settings, and scoring are unchanged. Reuse one result across all passes only for a model whose prediction and scoring are deterministic. This repeats prediction without retraining; the evaluation-sample bootstrap instead resamples cases with their saved predictions.

Report each pass's score, each model's mean, and the score difference for each matched prediction seed. Use these results to judge whether the original advantage persists. If the mean advantage disappears or reverses, revise the original comparison accordingly. If it remains, report how often the reference performs better, the size of those losses, and whether a few unusually good passes supply most of the mean gain. Check required classes or conditions for regressions as well. [NeMo RL checkpoint evaluation][checkpoint-evaluation]

For checkpoint selection, use the repeated mean under the established selection rule. For candidate retention, take the mean gain, regressions, and observed prediction variation to the [development decision](assess-improvements.md#combine-the-evidence-into-a-development-decision). A mean gain driven by a few favorable passes provides weaker support for substantial added cost than an advantage present across the passes. Add passes only when that uncertainty could change the choice and their cost is justified.

Generating more outputs for voting or best-answer selection changes the prediction procedure and its use cost; evaluate that change separately from repeating the existing evaluation.

[diffusion-sampling]: https://huggingface.co/docs/diffusers/using-diffusers/reusing_seeds
[token-sampling]: https://huggingface.co/docs/transformers/main/generation_strategies#sampling
[prediction-repeats]: https://arxiv.org/html/2407.01502v1
[checkpoint-evaluation]: https://docs.nvidia.com/nemo/rl/0.6.0/guides/grpo-deepscaler.html#evaluate-the-model
