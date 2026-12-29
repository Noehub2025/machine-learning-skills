# Determine What Must Be Unseen

Use this guidance when evaluation includes both known and new entities, records connect two entities, or sampling and model updates change which entities have appeared in training. An entity is an identifiable person or object. Also use it when the task specifically concerns entities appearing for the first time.

## Distinguish new records from new entities

Known entities have records in the data actually used for training; new entities do not. An evaluation record can describe an entity that already has other records in training.

An entity absent from training can still have earlier observations available as prediction inputs. Check training membership and available input history separately.

## Build evaluation for known and new entities

For predictions in later periods, check which entities occur in the training data used by the model making each prediction. Select the required known or new cases, or retain both when use includes both.

If the target specifically concerns first arrivals, select entities that first appear in the later period. Deleting an established entity's earlier records can simulate absence from fitting, but does not turn it into a first arrival.

Without a required time order, construct the required parts directly. For new entities, reserve whole entities. For known entities, reserve evaluation records while keeping other records of each entity in training. For a mixture, use separate entities for these two parts. Apply any additional group separation required by the task. [Rabinowicz and Rosset][correlated-validation]

## Specify both identities when a record connects two entities

Some records describe interactions between two entities, such as a customer buying a product. Suppose training contains customer A buying product X and customer B buying product Y. An evaluation record contains customer A buying product Y. Both the customer and the product have appeared in training, but this customer-product pair has not. This case tests a new interaction between known entities, not a new customer or product.

Choose the allocation that matches which entities must be new. Apply it within any required time windows: a known entity must occur in the permitted training data, not merely somewhere in the dataset.

| Target | Allocation |
| --- | --- |
| New customers, known products | Withhold whole customers. Evaluate their records only for products represented in training. |
| Known customers, new products | Withhold whole products. Evaluate their records only for customers represented in training. |
| Both entities new | Reserve customer and product sets. Train on records containing neither reserved identity. Evaluate records containing both. |
| New combinations of known entities | Withhold the pair's records. Verify that each entity occurs in training with other partners. |

For the both-new target, records with exactly one reserved identity cannot enter this training/evaluation comparison. Training on them exposes a reserved entity; scoring them evaluates a different condition. Count exclusions and check what remains. [Joeres et al., DataSAIL, 2025][datasail]

## Check that evaluation still tests the intended cases

After allocation, check that each evaluation record matches the intended known/new case. An entity meant to be known must have records in that model's training data; one meant to be new must have none. For paired records, check both entities and their combination against the chosen case in the table above.

Repeat this check after training-data sampling or model updates. Sampling can remove an entity's last training record, and an update can introduce a previously unseen entity. Reclassify affected evaluation records according to the model's actual training data.

Count records, distinct entities, and important classes separately for each required case. If a required case is missing, revise sampling or allocation while preserving the required group and time separation. If the available data cannot provide that case, obtain relevant data or state what remains untested.

Keep results for the required known and new cases separate because an overall gain can conceal a loss in one part. An overall result needs an evaluation population with their expected proportions in use. If those proportions are unknown, report separate results.

[datasail]: https://www.nature.com/articles/s41467-025-58606-8
[correlated-validation]: https://arxiv.org/abs/1904.02438
