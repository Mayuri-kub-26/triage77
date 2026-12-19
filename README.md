# Triage77

A banking support ticket router built for the Adaptive Intelligence Challenge (HackCulture x Adaption, 2026).

The task is easy to describe: take a customer message, assign one of 77 banking intents, and decide whether it is safe to route automatically. If the model isn't confident, it should say so and hand the ticket to a person. I spent most of my time on that last part.

## Results

I kept the cleaned Banking77 test pool locked and scored it once, after choosing hyperparameters and the review threshold on a validation split. These numbers are from those 3,079 test tickets.

| Model | Test accuracy | Macro F1 | Top-3 accuracy | Errors |
|---|---:|---:|---:|---:|
| TF-IDF (word 1-2 grams) + LinearSVC | 89.02% | 0.8901 | - | 338 |
| **Triage77 (MiniLM encoder + logistic head)** | **92.95%** | **0.9294** | **98.34%** | **217** |

That is a 3.93 point gain over the baseline, or 35.8% fewer errors. The baseline did surprisingly well, which made it a useful check: any gain had to come from somewhere real. Log loss is 0.2639 and 15-bin ECE is 0.0276, so the probabilities are usable for thresholding. They are not perfectly calibrated, and I would not treat them as literal odds.

![Baseline vs Triage77](reports/figures/model_comparison.png)

### Sending uncertain tickets to review

Tickets with a top probability below 0.68 are labelled `human_review`. On test that worked out to:

| Decision | Tickets | Share | Outcome |
|---|---:|---:|---|
| Auto-routed (confidence >= 0.68) | 2,752 | 89.38% | 97.13% accurate |
| Sent to review | 327 | 10.62% | contained 138 of the 217 errors (63.6%) |

I chose 0.68 on validation, asking for at least 97.5% accuracy among auto-routed tickets. Test came in at 97.13%, a small miss. With only 1,000 validation rows the threshold is noisy, so on real bank traffic I would re-tune it from a recent labelled sample and keep an eye on the review rate.

![Coverage vs accuracy](reports/figures/coverage_accuracy.png)

I also looked at the worst intents and the common confusions. The hardest classes were `transfer_not_received_by_recipient` and `balance_not_updated_after_bank_transfer`, both at 0.78 F1. A few frequent mistakes were `card_arrival` -> `card_delivery_estimate` (4 cases), `declined_transfer` -> `declined_card_payment` (4), and `card_payment_not_recognised` -> `compromised_card` (4). Most of those need account or transaction context that a single sentence does not contain. More: [hardest intents](reports/figures/worst_classes.png), [top confusions](reports/figures/top_confusions.png), [confusion matrix](reports/figures/confusion_matrix.png), [per-class metrics](reports/per_class_metrics.csv).

## How the model works

Triage77 is two pieces packaged together:

1. A frozen `sentence-transformers/all-MiniLM-L6-v2` encoder turns the message into a normalized 384-dimensional vector.
2. A multinomial logistic regression head predicts probabilities for the 77 intents.

I left the encoder frozen. Fine-tuning it might add a little accuracy, but it would also make the artifact heavier and slower to reproduce. With the encoder fixed, the only trained part is a linear head on 384 features. Embedding all splits takes about a minute on my laptop CPU and fitting the head takes around two seconds. A rerun with cached embeddings finishes in about 11 seconds.

Configuration: `LogisticRegression(C=30.0, max_iter=3000, random_state=42)` on the cleaned train + validation embeddings (9,999 rows). C was selected from `{1,3,10,30}` on validation accuracy (0.915, 0.924, 0.928, 0.934), and the baseline LinearSVC chose C=2.0 from `{0.5,1,2,4}`. The saved threshold is 0.68.

The artifact is about 91 MB (`model.safetensors` is most of it). `classifier.joblib` is 231 KB.

## Data

Source: [PolyAI's Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) by Casanueva et al. (2020), CC BY 4.0.

I made a cleaned version in [`src/prepare_data.py`](src/prepare_data.py):

- collapsed repeated whitespace and trimmed the text;
- removed 4 exact duplicate rows from train and 1 from test;
- added readable label names and a per-label count table;
- kept the original test pool as the test split;
- took a stratified 1,000 rows from the cleaned training pool as validation (seed 42).

Final split: 8,999 train / 1,000 validation / 3,079 test, 77 labels. Training labels have 32 to 168 examples each; test labels have 39 or 40. Because the cleaning removes a few rows, these scores are not directly comparable with published Banking77 numbers computed on the untouched files.

Files: [dataset card](dataset/README.md), [label counts](data/processed/label_taxonomy.csv), [dataset stats](reports/dataset_stats.json).

## Running it

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.predict "My card has not arrived and it has been two weeks"
streamlit run app.py
```

The CLI prints the label, confidence and decision. Add `--json` for top-3 output.

```
[auto_route] card_arrival  conf=0.901
  text: My card has not arrived and it has been two weeks
  next: card_delivery_estimate (0.09), lost_or_stolen_card (0.00)
```

From Python:

```python
from src.router import TicketRouter

router = TicketRouter("ItsMayuri26/banking77-minilm-router")
result = router.predict("How do I order a replacement card?")[0]
print(result["label"], result["confidence"], result["route"])
# order_physical_card 0.5429 human_review
```

`TicketRouter` also accepts the local folder `models/banking77-minilm-router`. I tested both paths.

### Reproducing the numbers

```bash
python src/prepare_data.py    # raw CSVs -> clean splits and label table
python src/train.py           # baseline, router, threshold, metrics, artifact
python src/make_reports.py    # figures from saved predictions
pytest                        # 6 smoke tests, including artifact reload
```

`reports/metrics.json` has every grid value and metric. `reports/test_predictions.csv` has the baseline and router prediction for each of the 3,079 test rows, so the table above can be recomputed without loading the model.

## What is in the repo

```
triage77/
├─ app.py                       Streamlit demo
├─ src/
│  ├─ prepare_data.py           cleaning and splits
│  ├─ train.py                  training and evaluation
│  ├─ router.py                 inference wrapper
│  ├─ predict.py                command line demo
│  ├─ make_reports.py           report figures
│  └─ make_release.py           builds release folders
├─ data/
│  ├─ raw/                      untouched Banking77 CSVs
│  └─ processed/                clean splits and label table
├─ models/
│  ├─ banking77-minilm-router/  Hugging Face model folder
│  └─ tfidf_baseline.joblib
├─ reports/
│  ├─ metrics.json
│  ├─ test_predictions.csv
│  ├─ per_class_metrics.csv
│  ├─ threshold_sweep.csv
│  └─ figures/
├─ dataset/README.md            data card
├─ model/README.md              model card
├─ submission/                  challenge write-up and post draft
└─ tests/
```

## Limits

- **English only, one intent per message.** The data is short online-banking queries from a research corpus, not one bank's live tickets. Messages with two requests at once are out of scope.
- **Some labels overlap.** `card_arrival` vs `card_delivery_estimate` is a typical example. A single-label classifier has to pick one, and an agent may still need to read the ticket.
- **The threshold is fitted to this validation set.** A different queue mix will move the coverage and accuracy. Check it on local data.
- **No customer metadata.** Banking77 has no demographics, account history or transaction context, so fairness across customer groups and personalised routing cannot be measured here. There are also no customer identifiers in the text that I know of, but treat it as a public benchmark rather than production data.
- **Not a decision system.** This is a prototype and benchmark entry. It should not be used for credit, fraud or account decisions.

## Links

- Hugging Face model: https://huggingface.co/ItsMayuri26/banking77-minilm-router
- Hugging Face dataset: https://huggingface.co/datasets/ItsMayuri26/banking77-triage-clean
- Kaggle dataset: https://www.kaggle.com/datasets/mayurik26/banking77-triage-clean
- Kaggle model weights: https://www.kaggle.com/datasets/mayurik26/triage77-model-weights

## License and credits

Code is MIT (`LICENSE`). The model artifact is Apache-2.0, matching the MiniLM base encoder. The data and my cleaned version are CC BY 4.0 from PolyAI's Banking77.

> Casanueva, I., Temcinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). Efficient Intent Detection with Dual Sentence Encoders. Proceedings of the 2nd Workshop on NLP for ConvAI, ACL 2020.

Base encoder: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
