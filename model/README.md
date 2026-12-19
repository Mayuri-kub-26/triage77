---
license: apache-2.0
library_name: sentence-transformers
pipeline_tag: text-classification
language:
- en
base_model: sentence-transformers/all-MiniLM-L6-v2
tags:
- banking77
- intent-classification
- customer-support
- human-in-the-loop
- selective-classification
metrics:
- accuracy
- f1
- log_loss
---

# Triage77: Banking77 MiniLM Router

Triage77 routes a short English banking support message to one of **77 intents**. If the top probability is below **0.68**, it returns `human_review` instead of forcing a label.

The encoder stays frozen and only a logistic regression head is trained. That kept the experiment reproducible on a laptop CPU and made the confidence scores easy to inspect.

## Results

Held-out test set: 3,079 Banking77 tickets after cleaning. The test split was scored once, after the head and threshold were fixed on validation.

| Metric | TF-IDF + LinearSVC baseline | Triage77 |
|---|---:|---:|
| Accuracy | 89.02% | **92.95%** |
| Macro F1 | 0.8901 | **0.9294** |
| Weighted F1 | 0.8901 | 0.9294 |
| Top-3 accuracy | - | **98.34%** |
| Log loss | - | 0.2639 |
| 15-bin ECE | - | 0.0276 |

That is 3.93 points better than the baseline in accuracy and macro F1, and 35.8% fewer errors (338 -> 217).

At the saved threshold of 0.68:

| Decision on test tickets | Tickets | Share | Result |
|---|---:|---:|---|
| Auto-routed (max probability >= 0.68) | 2,752 | 89.38% | 97.13% accurate (79 errors) |
| Sent to human review | 327 | 10.62% | 138 errors inside, 63.6% of all errors |

The threshold was picked on the 1,000-row validation split, targeting 97.5% accuracy on routed tickets. Test accuracy on routed tickets came in at 97.13%. If a wrong route costs more in your queue, raise the threshold. If review capacity is tight, lower it. The raw probabilities are returned so you can choose.

## How it works

1. `text` -> `sentence-transformers/all-MiniLM-L6-v2` -> 384-dimensional normalized embedding (frozen).
2. Embedding -> multinomial logistic regression (77 classes) -> probability per intent.
3. If `max(probability) >= 0.68`: `auto_route` with the top intent. Otherwise: `human_review` with the top 3 candidates.

## Files

| File | What it is |
|---|---|
| `model.safetensors`, `config.json`, tokenizer files, `modules.json`, `1_Pooling/`, `2_Normalize/`, `sentence_bert_config.json` | SentenceTransformer encoder saved with `SentenceTransformer.save()` |
| `classifier.joblib` | Trained scikit-learn `LogisticRegression` head |
| `labels.json` | Ordered list of 77 label strings; index i is classifier class i |
| `router_config.json` | Base encoder, hyper-parameters, threshold, row counts and rule |
| `README.md` | This model card |

## Usage

Install: `pip install sentence-transformers scikit-learn huggingface_hub joblib`.

```python
import json

import joblib
import numpy as np
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

repo_id = "ItsMayuri26/banking77-minilm-router"

encoder = SentenceTransformer(repo_id, device="cpu")
head = joblib.load(hf_hub_download(repo_id, "classifier.joblib"))
labels = json.loads(open(hf_hub_download(repo_id, "labels.json"), encoding="utf-8").read())
threshold = json.loads(open(hf_hub_download(repo_id, "router_config.json"), encoding="utf-8").read())["abstain_threshold"]

texts = [
    "My card has not arrived and it has been two weeks",
    "How do I order a replacement card?",
]
vectors = encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
probs = head.predict_proba(vectors)

for text, row in zip(texts, probs):
    order = np.argsort(-row)[:3]
    route = "auto_route" if row[order[0]] >= threshold else "human_review"
    print(text)
    print(route, [(labels[i], round(float(row[i]), 3)) for i in order])
# auto_route [('card_arrival', 0.901), ('card_delivery_estimate', 0.09), ('lost_or_stolen_card', 0.002)]
# human_review [('order_physical_card', 0.543), ...]
```

Local use in the project repository (adds batching and a small CLI):

```bash
python -m src.predict "I was charged twice for the same coffee"
```

If you load the files from a local folder, pass that folder to `SentenceTransformer` and load the other files from the same folder.

## Training data and procedure

- **Source:** [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) by PolyAI, CC BY 4.0. Cleaned derivative: 8,999 train / 1,000 validation / 3,079 test, 77 labels.
- **Cleaning:** whitespace normalization, exact-duplicate removal (4 train, 1 test), fixed test pool, stratified validation split (seed 42). The 1,000 validation rows are included in the final fit, so the head is trained on 9,999 rows.
- **Encoder:** `sentence-transformers/all-MiniLM-L6-v2`, frozen, normalized 384-d output. Max sequence length 256.
- **Head:** `LogisticRegression(C=30.0, max_iter=3000, random_state=42)`, L2 penalty, multinomial loss, LBFGS solver.
- **Model selection:** C chosen from `{1, 3, 10, 30}` on validation accuracy, then macro F1. Validation accuracy: 0.915 / 0.924 / 0.928 / 0.934. C=30 won. Baseline LinearSVC chose C=2.0 from `{0.5, 1, 2, 4}`.
- **Threshold:** highest validation coverage with routed accuracy >= 0.975 and at least 30 routed rows; chosen value 0.68, then applied unchanged to test.
- **Baseline:** word 1-2 gram TF-IDF (`min_df=2`, sublinear TF) + `LinearSVC(C=2.0)`. It scored 89.02% on test, so there was a real gap to close.
- **Seed:** 42 for data splitting, classifiers and baseline.
- **Fit cost:** ~56 s to embed all splits and ~2.2 s to fit the selected head on CPU (12 logical cores). Inference for a batch is fast; loading the encoder dominates startup.

All numbers come from `reports/metrics.json` in the [GitHub repository](https://github.com/Mayuri-kub-26/triage77), with per-ticket predictions in `reports/test_predictions.csv`.

## Intended use and limitations

**Use it for:** prototypes of banking support triage, low-cost intent baselines, and experiments in selective classification where uncertain tickets go to an agent.

**Do not use it for:** production routing without local validation, languages other than English, multi-intent messages, fraud or urgency detection, account decisions, or financial advice.

Known weak spots from error analysis:

- `transfer_not_received_by_recipient` (F1 0.78) and `balance_not_updated_after_bank_transfer` (F1 0.78) are the hardest intents.
- Frequent confusions include `card_arrival` -> `card_delivery_estimate` (4 cases), `declined_transfer` -> `declined_card_payment` (4), and `card_payment_not_recognised` -> `compromised_card` (4). These often need account or transaction context that the model does not have.
- The 97.5% routed-accuracy target did not hold exactly on test (97.13%). Thresholds should be monitored and periodically re-selected on fresh validation data.
- Training labels range from 32 to 168 examples, so per-class quality is uneven (2 of 77 classes have F1 below 0.80; 7 reach 1.00).
- Banking77 is a research corpus, not this or any bank's real traffic. The model has not seen customer identifiers, account data, conversation history, demographics or other languages.

## Bias and safety

The dataset has no demographic labels, so group fairness cannot be measured here. Short, ambiguous or colloquial messages are more likely to land in human review, which is the safer failure mode. The `human_review` route should be connected to a real queue before anyone treats a low-confidence guess as a decision.

## Links

- Code, clean data and evaluation: https://github.com/Mayuri-kub-26/triage77
- Dataset: https://huggingface.co/datasets/ItsMayuri26/banking77-triage-clean
- Kaggle data: https://www.kaggle.com/datasets/mayurik26/banking77-triage-clean
- Kaggle weights: https://www.kaggle.com/datasets/mayurik26/triage77-model-weights

## License

- Model artifact: **Apache-2.0**, matching `sentence-transformers/all-MiniLM-L6-v2`; the trained head is released under the same terms.
- Data (Banking77 and the cleaned derivative): **CC BY 4.0**.
- Training code: MIT, in the GitHub repository.

## Citation

If you use Banking77, cite:

> Casanueva, I., Temcinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). Efficient Intent Detection with Dual Sentence Encoders. Proceedings of the 2nd Workshop on NLP for ConvAI, ACL 2020.

Base encoder: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
