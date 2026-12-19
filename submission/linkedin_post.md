# LinkedIn post

I built a support-ticket router for the Adaptive Intelligence Challenge, and the most useful result was not the accuracy number.

The project is called Triage77. It reads a banking support message, predicts one of 77 intents, and decides whether the ticket is safe to route on its own.

A few things I did not expect:

- My baseline was stronger than I thought. TF-IDF with a linear SVM hit 89.02% on the held-out test set. I nearly stopped there.
- A frozen MiniLM encoder with a simple logistic-regression head reached 92.95% and cut errors by 35.8%. Fine-tuning was not needed to get a real gain.
- Confidence changed how I looked at the model. At a 0.68 threshold, 89.4% of test tickets were auto-routed at 97.1% accuracy. The 10.6% sent to review held 63.6% of all mistakes. I would rather show an agent a short list of candidates than route a bad guess.

I also cleaned and re-split Banking77, picked every setting on validation, and scored the test set once. Code, weights, data and per-ticket predictions are public.

Model: https://huggingface.co/ItsMayuri26/banking77-minilm-router
Dataset: https://huggingface.co/datasets/ItsMayuri26/banking77-triage-clean
Kaggle: https://www.kaggle.com/datasets/mayurik26/banking77-triage-clean
Code: https://github.com/Mayuri-kub-26/triage77

Thanks to @Adaption and @HackCulture for running the challenge.

#AdaptiveIntelligenceChallenge #MachineLearning #NLP #HackCulture #OpenSource
