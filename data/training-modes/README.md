# Paired training modes

This CC0 synthetic pack adds 16,200 records across three configurations. Each configuration has 3,600 train, 900 validation and 900 test rows. A pair differs in one task-relevant field and always has a different target.

| Configuration | Objective | Intervention | Test-only harder slice (450 rows) |
| --- | --- | --- | --- |
| plan_preference | Pairwise preference ranking with chosen and rejected plans | Switch priority between time and cost | Wider time and cost ranges |
| grounded_lookup | Supervised answer, evidence ID, or abstention | Edit one record so its zone matches the query exactly | 11 records instead of 5 |
| state_execution | Supervised prediction of final integer registers | Change one add instruction to subtract | 10 to 16 instructions instead of 3 to 8 |

## Start training

Load a configuration and split from Hugging Face, then convert its JSON fields. Use `train` for fitting, `validation` to choose settings and `test` for the final check. Inference must not receive targets, IDs or metadata. The toy instruction set is interpreted as data; never execute arbitrary model output.

```python
import json
from datasets import load_dataset

repo = "Kai9987kai/supermix-dataproject"

def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False)

def preference(row):
    x = json.loads(row["input_json"])
    y = json.loads(row["target_json"])
    return {"prompt": encode(x), "chosen": encode(y["chosen"]),
            "rejected": encode(y["rejected"])}

def supervised(row):
    x = json.loads(row["input_json"])
    y = json.loads(row["target_json"])
    return {"prompt": encode(x), "completion": encode(y)}

def load_training(config):
    ds = load_dataset(repo, config, split="train")
    formatter = preference if config == "plan_preference" else supervised
    return ds.map(formatter, remove_columns=ds.column_names)

preferences = load_training("plan_preference")
grounded_qa = load_training("grounded_lookup")
execution = load_training("state_execution")
```

For preference evaluation, score the selected candidate, not JSON formatting. For grounded QA, report exact answer plus evidence, answerable accuracy, and correct abstention separately. For execution, compare the full register vector. In all three modes, also report the fraction of pairs where both rows are correct (group by the exported `group` column) and score the `extended` cohort separately.

The generator checks exact-input uniqueness and disjoint scenario signatures, including order-normalised plan pairs. Every split is balanced on answerable versus unanswerable or first versus second candidate, where applicable. Withholding the priority, evidence records, or instruction list gives a 50% best possible row-level exact-match score and prevents getting both members of any pair correct. See `baseline.json`. This is a dataset control, not a learned baseline or evidence of general reasoning. Holdout examples still come from the same synthetic task designs.
