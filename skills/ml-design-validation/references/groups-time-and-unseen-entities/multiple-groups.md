# Handle Sample Relationships Together

Use this guidance when several relationships affect the split, their required separation is unclear, or grouping changes coverage. A group is a set of records assigned together to one set or fold.

## Identify shared information and required separation

Map records to their objects, original content, collection batches, and sources. Check whether related records share clues that help predict their labels, such as patterns specific to an object or a collection batch. If training and evaluation share these clues, the model may use them to score well. That score may overestimate performance when the model must predict new objects or work under conditions where those clues no longer apply.

If the model must predict objects not seen during training, put all records of each evaluation object in validation or test. Keep copies and samples derived from those records in the same set. [Roberts et al., 2017][structured-validation]

If the model must predict additional records of objects already seen during training, other records of those objects can remain in training. Use them only if those records and their labels would be available when the model is trained. [Rabinowicz and Rosset][correlated-validation]

Also inspect label proportions across sources and batches. If one source contains mostly positive examples and another mostly negative examples, the model may predict labels by recognizing where the data came from. It can then score well even when training and evaluation contain different objects. Where a source contains different labels, check whether the model can distinguish them. If every source has only one label, these data cannot support that check. [Zech et al., 2018][source-association]

If actual use will involve different populations or collection methods, include evaluation data that represents those populations or methods. Different class proportions do not by themselves require removing a source from training. Excluding that entire source would test whether the model can handle a source absent from training, which may not be what the task requires.

If the model must predict in a distant region, holding out individual locations beside training locations does not test that task. Use the expected prediction locations to define regions or a minimum distance from training locations, then reserve evaluation records that meet this requirement. For objects that share an origin or structure, reserve a whole family only if the task requires predictions for new families. Otherwise, similarity alone does not require separation. [Joeres et al., DataSAIL, 2025][datasail]

## Keep overlapping groups together

When combining data from several sources without consistent object identifiers, establish which records belong to the same object before grouping them.

Suppose the task requires that no customer or product appears in more than one set, and every record must be retained. One record links customer A to product X, another links customer A to product Y, and a third links customer B to product Y. The first two records must stay together because they share customer A. The second and third must stay together because they share product Y. Therefore, all three must stay together.

To keep every record while meeting the task's separation requirements, group records that share an object that must not cross sets. Merge groups whenever they still share another object that must not cross sets. Continue until no such object appears in different groups. Assign each whole group to one set or fold, then check for overlap in every required object type. Shared class labels alone do not require grouping. [Grouping connected records][components]

If the merged groups are too large for a useful split, check for incorrect identifiers or unnecessary separation requirements. If the requirements are necessary, keeping every record may be impractical. One alternative is to assign each object type to sets separately, then exclude records whose objects belong to different sets. Check all required objects for overlap again and check whether the remaining evaluation records still represent the intended predictions. [Joeres et al., DataSAIL, 2025][datasail]

If evaluation requires both new groups and later predictions, exclude all records of the evaluation groups from training, including their earlier records. Also exclude records from after the training cutoff, even if they belong to a training group.

## Check what each set contains

Compare group counts, record counts, sources, class proportions, and important input ranges across sets. Check whether grouping removed classes, sources, or input ranges that training needs or evaluation must cover.

If required examples are missing, reassign whole groups where the task permits it. For classification, grouped stratification tries to preserve class proportions. Because each group must stay intact, a large group containing many examples of one class can make it difficult to achieve the intended class proportions in each set. Never divide a required group or break time order just to match proportions. Choose assignments from the required populations and sample counts, not candidate scores. [Grouped stratification][group-stratification]

If an important class occurs in only one group, keeping that group intact leaves the class absent from either training or evaluation.

The number of cross-validation folds cannot exceed the number of available groups. Reduce the fold count if necessary. A holdout also needs separate groups for training and evaluation; one group cannot support this split.

Being able to form a split does not mean it covers the differences the model must handle. With two groups used for a holdout, only one group is evaluated. To assess performance on new groups, include additional relevant groups in evaluation. Adding more records from the same few groups does not test further differences between groups.

If reassignment or exclusions cannot provide the required groups, classes, or prediction cases, obtain additional data. If those data are unavailable, state which cases remain untested and which groups the results cover.

[components]: https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.components.connected_components.html
[group-stratification]: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html
[datasail]: https://www.nature.com/articles/s41467-025-58606-8
[correlated-validation]: https://arxiv.org/abs/1904.02438
[structured-validation]: https://doi.org/10.1111/ecog.02881
[source-association]: https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002683
