# Triage77: a banking support router that knows when to ask for help

## Summary

Triage77 is a banking support-ticket router that knows when to ask for help. I cleaned and re-split PolyAI's Banking77 dataset (13,078 rows, 77 intents), then compared a TF-IDF + LinearSVC baseline with a smaller model: a frozen all-MiniLM-L6-v2 encoder followed by a logistic-regression head. On 3,079 held-out tickets, Triage77 reached 92.95% accuracy and 0.929 macro F1, against 89.02% and 0.890 for the baseline. That is a 35.8% cut in errors. Messages with confidence below 0.68 go to a person: 89.4% were auto-routed at 97.1% accuracy, and the 10.6% held for review contained 63.6% of all errors. Code, data, weights and per-ticket predictions are public.

## Project description

Support teams do not need another model that guesses an intent and leaves the hard cases in the same queue. They need to know which tickets are safe to route and which ones need a person. Triage77 is my attempt at that decision for banking messages.

I started from PolyAI's Banking77 (CC BY 4.0), a public set of about 13,000 English banking questions labelled with 77 intents. I normalised whitespace, removed exact duplicates (four in train, one in test), kept the original test pool locked, and split 1,000 stratified rows off the cleaned training pool for validation. The final dataset is 8,999 train, 1,000 validation and 3,079 test rows, released with a label table and data card.

My baseline was a word-level TF-IDF vectorizer with a LinearSVC (C=2.0). It was stronger than I expected at 89.02% test accuracy. Triage77 uses a frozen all-MiniLM-L6-v2 sentence encoder and a multinomial logistic-regression head over 77 classes (C=30.0). Only the head is trained. The encoder was left frozen, so the full artifact is about 91 MB and the experiment reruns quickly on a laptop CPU.

On the held-out test set, Triage77 scored 92.95% accuracy and 0.9294 macro F1. That is 3.93 points over the baseline and 35.8% fewer errors. Top-3 accuracy is 98.34%. All hyperparameters and the review threshold were chosen on validation; the test set was scored once.

The threshold is where the model becomes useful in a queue. A ticket is auto-routed only if the top probability is at least 0.68. On test, 2,752 tickets (89.38%) met that bar and were routed at 97.13% accuracy. The remaining 327 went to review, and 138 of the model's 217 total errors were in that group (63.6%). A wrong route costs more than a quick manual check, so I preferred to send uncertainty to a person.

There are limits. The model is English-only and single-label, some intents overlap, and the threshold should be re-tuned on fresh data from any real queue. It is a research prototype, not a production decision system.

## Links

- GitHub: https://github.com/Mayuri-kub-26/triage77
- Hugging Face model: https://huggingface.co/ItsMayuri26/banking77-minilm-router
- Hugging Face dataset: https://huggingface.co/datasets/ItsMayuri26/banking77-triage-clean
- Kaggle dataset: https://www.kaggle.com/datasets/mayurik26/banking77-triage-clean
- Kaggle model weights: https://www.kaggle.com/datasets/mayurik26/triage77-model-weights
