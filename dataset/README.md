---
license: cc-by-4.0
language:
- en
task_categories:
- text-classification
size_categories:
- 10K<n<100K
pretty_name: Banking77 Triage Clean
tags:
- banking
- intent-classification
- customer-support
- financial-nlp
configs:
- config_name: default
  data_files:
  - split: train
    path: train.parquet
  - split: validation
    path: validation.parquet
  - split: test
    path: test.parquet
---

# Banking77 Triage Clean

A lightly cleaned, explicitly re-split version of [PolyAI's Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) for support-ticket routing experiments.

The text and labels come from Banking77. I did not rewrite, translate, relabel or synthesise any examples. My changes are about packaging and reproducibility: whitespace cleanup, removal of exact duplicates, a documented validation split, readable label names and a label count table.

## Why this release exists

Banking77 ships as `train.csv` and `test.csv` with no separate validation split. That makes it easy to tune on test by accident. This release locks the test pool and carves out a validation set from the training pool so model selection and threshold choices have somewhere honest to happen.

If you want to compare with published Banking77 numbers, note that cleaning removes 5 rows, so scores are not strictly comparable to runs on the untouched files.

## Changes from the source

| Step | Train pool | Test pool |
|---|---:|---:|
| Original CSV rows | 10,003 | 3,080 |
| Collapse repeated whitespace and trim | unchanged | unchanged |
| Empty texts removed | 0 | 0 |
| Texts with conflicting labels removed | 0 | 0 |
| Exact duplicate `(text, label)` rows removed | 4 | 1 |
| Remaining | 9,999 | 3,079 |

Then the 9,999 cleaned training rows were split with `train_test_split(test_size=0.10, random_state=42, stratify=label)`:

- `train`: 8,999 rows
- `validation`: 1,000 rows
- `test`: 3,079 rows (the cleaned original test pool)

All 77 labels appear in all three splits. Training labels have 32 to 168 examples. Each test label has 39 or 40 examples.

## Files

| File | Rows | Purpose |
|---|---:|---|
| `train.parquet` | 8,999 | fit final models |
| `validation.parquet` | 1,000 | tune hyper-parameters and review threshold |
| `test.parquet` | 3,079 | locked evaluation split |
| `banking77_clean.parquet` | 13,078 | all splits with a `split` column |
| `label_taxonomy.csv` | 77 | label, readable name, split counts, total |
| `README.md` | - | this card |

The same split files are also available as CSV in the GitHub repository (`data/processed/`).

## Columns

| Column | Type | Notes |
|---|---|---|
| `id` | integer | row number inside its split; not a global ID |
| `text` | string | customer message after whitespace cleanup |
| `label` | string | one of 77 snake_case intent names, e.g. `card_arrival` |
| `label_name` | string | readable form, e.g. `Card Arrival` |
| `split` | string | only in `banking77_clean.parquet`: `train`, `validation` or `test` |

`label` is stored as a string so the files load without a custom dataset script. The label order is alphabetical; a JSON copy is in the model release.

## Loading

```python
from datasets import load_dataset

ds = load_dataset("ItsMayuri26/banking77-triage-clean")
print(ds)
print(ds["train"][0])
```

With pandas:

```python
import pandas as pd

train = pd.read_parquet("train.parquet")
val = pd.read_parquet("validation.parquet")
test = pd.read_parquet("test.parquet")
```

## Intended use

- intent classification for English banking support messages;
- benchmarking low-cost classifiers and selective routing / human-in-the-loop policies;
- teaching and portfolio projects.

Out of scope: production decisions without local validation, languages other than English, multi-intent messages, detecting fraud or urgency, and any medical, legal or financial advice.

## Limitations and biases

- **Research phrasing.** Banking77 was collected as online banking queries and annotated with a fixed taxonomy. It does not represent one real bank's ticket distribution, customers or products.
- **Fine-grained, overlapping labels.** Some pairs are hard to separate from a single message, such as `card_arrival` vs `card_delivery_estimate`, or `pending_transfer` vs `transfer_not_received_by_recipient`.
- **Short texts.** Messages are one turn only. There is no conversation context, account data or transaction data.
- **Label balance.** The training split is imbalanced (32-168 per label), while the test split is close to balanced. Report macro F1, not just accuracy.
- **No demographic metadata.** There are no author attributes in the source, so fairness across customer groups cannot be measured from this data.
- **Possible annotation noise.** Some messages have more than one reasonable intent. Single-label evaluation treats those as errors.

## Licensing and attribution

The source dataset is released by PolyAI under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This derivative stays under CC BY 4.0. Please keep the attribution below when redistributing.

Source: <https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data>

> Casanueva, I., Temcinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). Efficient Intent Detection with Dual Sentence Encoders. Proceedings of the 2nd Workshop on NLP for ConvAI, ACL 2020.

## Reproducing the files

The cleaning and splitting code is in `src/prepare_data.py` in the project repository. Run:

```bash
python src/prepare_data.py
```
