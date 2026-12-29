# Trace a design choice to a report

Suppose padded tokens affect an attention layer. You want to inspect where the mask acts and how to handle a row with no valid keys.

From a prepared bundle, search for the operation, inspect a specific record and read the cited section.

```sh
python skills/paper-methods/query_literature.py search "mask before softmax" --limit 3
python skills/paper-methods/query_literature.py get 'design-records/transformer.yaml#choices/scaled-dot-product'
python skills/paper-methods/query_literature.py read 'design-records/transformer.yaml#choices/scaled-dot-product' --lines 15
```

The example uses a known key so you can follow it even when search rankings change. For a new question, pick a key from your own search results. Inspect the operation, condition and evidence. Use `--start-line` with the returned `next_line` to continue within the section.

The [record](../research/paper-methods/design-records/transformer.yaml) requires at least one valid key per query. Ask your agent to identify whether your input pipeline guarantees that condition. If it cannot, define the behavior of an empty row before relying on the implementation. Read the [report](../research/paper-methods/transformer-2017-attention.md) for the example and the link to the original study.

Searching `--collection report_notes` includes exploratory notes. Check the evidence and the assumptions of any proposed transfer before starting a trial.
