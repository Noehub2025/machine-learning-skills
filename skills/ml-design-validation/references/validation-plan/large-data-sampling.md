# Sample Training and Validation Data Within Resource Limits

Choose sample sizes that fit available memory and time while keeping the required prediction boundaries. On a very large dataset, percentage-based evaluation sets can cost more to score than model selection needs. For evaluation-only work with established data roles and scoring, change the sample within the assigned evaluation data and reuse the existing fitting and selection plan.

## Measure costs before choosing sample sizes

Run a small trial on development data to measure peak memory, preprocessing time, training time, and validation time. Use the intended features, image dimensions, or text sequence lengths so the trial reflects the planned workload. [Resource measurement][playbook]

Size training and validation samples separately using these measurements. If repeated training would exceed the tuning budget, use a smaller training sample for initial parameter trials. If evaluating complete validation is too costly, select a subset for initial model and parameter comparisons. Reuse the same records across those comparisons. Follow the sampling conditions below.

## Keep representative evaluation samples fixed

For a fixed holdout from a very large pool of unrelated examples, start with 10,000 validation examples for candidate comparison and 10,000 separate test examples. Reserve them before assigning training data. If validation controls early stopping or selects the training round or checkpoint, also reserve 10,000 selection examples. Keep all 10,000 comparison examples. Fixed-budget training still needs selection data when validation chooses which checkpoint to use. Adjust these counts for evaluation cost and rare-class coverage.

For an important rare class, size the evaluation sample from its count. At 0.1% prevalence, 10,000 examples contain about ten positives. If data and resources permit, increase to 30,000 examples for about 30 positives. Use more examples when smaller differences matter.

If validation is expensive, start by sampling 10% of validation for initial model and parameter comparisons. If this leaves fewer than 30 examples of an important class, increase the share, up to complete validation. Reuse the selected records across comparisons so that sample changes do not affect the results. Compare finalists on complete validation.

Do not apply this rule to individual records that the metric must evaluate together:

- For ranks within a candidate set, retain all intended candidates for each sampled query. Removing competitors changes the ranks and can change model comparisons. [Krichene and Rendle, KDD 2020][retrieval-sampling]
- For event detection over time, retain complete scoring periods, including normal intervals. Dropping timestamps can hide missed events or false alarms and change event overlap. [Tatbul et al., NeurIPS 2018][event-metrics]

Sample whole queries or periods that can be scored separately. Keep their candidate sets and event intervals intact. If scoring requires records across the proposed sample boundaries, use complete validation.

For an evaluation-only request, return the fixed sample, the full-data finalist comparisons, and their estimated time. That completes the resource plan; candidate assessment starts after the predictions have been scored.

## Tune on a sample, then compare models with more training data

Use a training sample to explore one model's hyperparameters at lower cost. Start with 10% of training data. For non-neural tabular models, use five to ten examples per feature supplied to the model as an initial tuning target. For deep learning, aim above 10,000 examples. If the 10% sample falls below these counts, increase the share. Count original training examples only. If the available training set has fewer examples than these targets, use it all.

Keep the sample fixed across parameter trials. Keep class and source proportions, and follow applicable group and time rules. Enlarge the sample if important classes or sources are missing. If 10% is too costly, reduce it while retaining those cases. Use the results to narrow parameter choices. [Sample-based tuning][sample-tuning]

After changing training samples, recheck any required known/unseen cases using [known and unseen objects](../groups-time-and-unseen-entities/seen-unseen-entities.md). Removing an object's last training record makes it unseen despite fixed validation records. Adding records can reverse this. Report the required cases separately.

After initial tuning, choose the largest common training sample that time and hardware permit, including all training data when feasible. If memory limits the sample size for XGBoost, external-memory training can allow more training examples. Measure training time with this method, including data transfers, to check whether the larger sample fits the time budget. [External-memory training][external-memory]

Train candidates on identical examples, including the earlier training examples, and refit preprocessing. Treat the earlier hyperparameters as starting values. Review regularization and the training budget on the larger sample. Reapply any early-stopping rule and select the model state again from the new run; do not transfer the smaller sample's best epoch or round unchanged. For deep learning, more examples mean more training steps per epoch. Review the learning-rate schedule against the new step count and check that the batch size still fits memory and training time. [Training-budget interactions][playbook]

Compare the resulting models on fixed validation data. Performance gaps can shrink or widen, and model rankings can reverse as training data increase. Choose between models using their performance at the intended training size. [Training size and model ranking][training-size]

[playbook]: https://github.com/google-research/tuning_playbook
[external-memory]: https://xgboost.readthedocs.io/en/stable/tutorials/external_memory.html
[training-size]: https://jmlr.org/papers/volume4/perlich03a/perlich03a.pdf
[retrieval-sampling]: https://research.google/pubs/on-sampled-metrics-for-item-recommendation/
[event-metrics]: https://people.csail.mit.edu/tatbul/publications/NeurIPS18.pdf
[sample-tuning]: https://proceedings.mlr.press/v54/klein17a.html
