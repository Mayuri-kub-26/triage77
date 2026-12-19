"""Train Triage77: a compact Banking77 support-ticket router.

Two models are compared on the same cleaned split:
  1. Baseline: TF-IDF word n-grams + linear SVM.
  2. Triage77: frozen all-MiniLM-L6-v2 sentence encoder + a trained logistic head.

Hyper-parameters and the abstention threshold are chosen on validation data only.
Both final models are refit on train + validation, then scored once on test.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
MODEL_DIR = ROOT / "models" / "banking77-minilm-router"
SEED = 42
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SELECTIVE_TARGET = 0.975


def load_splits():
    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "validation.csv")
    test = pd.read_csv(DATA / "test.csv")
    return train, val, test


def standard_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 5),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 5),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 5),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 5),
    }


def embed_texts(model: SentenceTransformer, texts, cache_dir: Path, name: str) -> np.ndarray:
    """Encode once and cache by content hash, so reruns are cheap but never stale."""
    digest = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:12]
    path = cache_dir / f"{name}_{digest}.npy"
    if path.exists():
        return np.load(path)
    start = time.time()
    vectors = model.encode(
        list(texts),
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    np.save(path, vectors)
    print(f"embedded {name}: {vectors.shape} in {time.time() - start:.1f}s", flush=True)
    return vectors


def tune_baseline(train, val, labels):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    x_train = vectorizer.fit_transform(train["text"])
    x_val = vectorizer.transform(val["text"])
    grid = []
    best = None
    for c in (0.5, 1.0, 2.0, 4.0):
        clf = LinearSVC(C=c, random_state=SEED)
        clf.fit(x_train, train["label"])
        pred = clf.predict(x_val)
        m = standard_metrics(val["label"], pred)
        grid.append({"C": c, **m})
        print(f"baseline C={c}: val acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f}", flush=True)
        if best is None or (m["accuracy"], m["macro_f1"]) > (best[0]["accuracy"], best[0]["macro_f1"]):
            best = (m, c, clf)
    best_metrics, best_c, _ = best

    # Refit on train + validation with the selected C.
    fit = pd.concat([train, val], ignore_index=True)
    x_fit = vectorizer.fit_transform(fit["text"])
    final = LinearSVC(C=best_c, random_state=SEED).fit(x_fit, fit["label"])
    return {
        "C": best_c,
        "vectorizer": vectorizer,
        "classifier": final,
        "val_metrics": best_metrics,
        "grid": grid,
    }


def softmax(scores: np.ndarray) -> np.ndarray:
    z = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def pick_threshold(y_true, proba, target=SELECTIVE_TARGET):
    """Highest-coverage confidence cut-off that keeps routed accuracy >= target on validation."""
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = pred == y_true
    rows = []
    best = None
    for t in np.round(np.arange(0.20, 0.991, 0.01), 2):
        routed = conf >= t
        coverage = float(routed.mean())
        acc = float(correct[routed].mean()) if routed.any() else 0.0
        rows.append({"threshold": float(t), "coverage": coverage, "routed_accuracy": acc})
        if routed.sum() >= 30 and acc >= target:
            if best is None or coverage > best[1]:
                best = (float(t), coverage, acc)
    if best is None:
        raise RuntimeError("No threshold reached the selective accuracy target")
    return best[0], rows


def selective_report(y_true, proba, threshold) -> dict:
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = pred == y_true
    routed = conf >= threshold
    review = ~routed
    return {
        "threshold": threshold,
        "coverage": round(float(routed.mean()), 5),
        "routed_accuracy": round(float(correct[routed].mean()), 5) if routed.any() else None,
        "routed_count": int(routed.sum()),
        "routed_errors": int((~correct & routed).sum()),
        "review_rate": round(float(review.mean()), 5),
        "review_count": int(review.sum()),
        "errors_captured_for_review": int((~correct & review).sum()),
        "share_of_all_errors_sent_to_review": round(
            float((~correct & review).sum() / max(1, (~correct).sum())), 5
        ),
    }


def ece(y_true_idx, proba, n_bins=15) -> float:
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_true_idx).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        total += (mask.mean()) * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def main() -> None:
    started = time.time()
    np.random.seed(SEED)
    REPORTS.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "data" / "processed" / "embeddings_cache"
    cache.mkdir(exist_ok=True)

    train, val, test = load_splits()
    labels = sorted(train["label"].unique().tolist())
    label_to_id = {label: i for i, label in enumerate(labels)}
    y_train = train["label"].map(label_to_id).to_numpy()
    y_val = val["label"].map(label_to_id).to_numpy()
    y_test = test["label"].map(label_to_id).to_numpy()
    fit = pd.concat([train, val], ignore_index=True)
    y_fit = fit["label"].map(label_to_id).to_numpy()

    print(f"rows: train={len(train)} val={len(val)} test={len(test)} labels={len(labels)}", flush=True)

    # ------------------------------------------------------------------ baseline
    base = tune_baseline(train, val, labels)
    x_test_base = base["vectorizer"].transform(test["text"])
    base_pred = base["classifier"].predict(x_test_base)
    baseline_test = standard_metrics(test["label"], base_pred)
    print("baseline test:", baseline_test, flush=True)

    # ------------------------------------------------------------ candidate
    encoder = SentenceTransformer(BASE_MODEL, device="cpu", local_files_only=True)
    print("encoder loaded", flush=True)
    start = time.time()
    e_train = embed_texts(encoder, train["text"].tolist(), cache, "train")
    e_val = embed_texts(encoder, val["text"].tolist(), cache, "validation")
    e_test = embed_texts(encoder, test["text"].tolist(), cache, "test")
    e_fit = embed_texts(encoder, fit["text"].tolist(), cache, "trainval")
    print(f"all embeddings ready in {time.time() - start:.1f}s", flush=True)

    grid = []
    best = None
    for c in (1.0, 3.0, 10.0, 30.0):
        clf = LogisticRegression(C=c, max_iter=3000, random_state=SEED)
        t0 = time.time()
        clf.fit(e_train, y_train)
        proba_val = clf.predict_proba(e_val)
        pred_val = proba_val.argmax(axis=1)
        m = standard_metrics(y_val, pred_val)
        m["log_loss"] = round(float(log_loss(y_val, proba_val, labels=list(range(len(labels))))), 5)
        grid.append({"C": c, **m, "fit_seconds": round(time.time() - t0, 1), "n_iter": int(clf.n_iter_[0])})
        print(f"router C={c}: val acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if best is None or (m["accuracy"], m["macro_f1"]) > (best[0]["accuracy"], best[0]["macro_f1"]):
            best = (m, c, clf, proba_val)
    best_metrics, best_c, best_clf, proba_val = best
    threshold, threshold_sweep = pick_threshold(y_val, proba_val, SELECTIVE_TARGET)
    val_selective = selective_report(y_val, proba_val, threshold)
    print(f"selected C={best_c}, threshold={threshold}, val {val_selective}", flush=True)

    # Final refit on all labelled non-test rows, threshold kept fixed from validation.
    final_clf = LogisticRegression(C=best_c, max_iter=3000, random_state=SEED).fit(e_fit, y_fit)
    proba_test = final_clf.predict_proba(e_test)
    pred_test = proba_test.argmax(axis=1)
    order = np.argsort(-proba_test, axis=1)
    top3 = order[:, :3]
    router_test = standard_metrics(y_test, pred_test)
    router_test["top3_accuracy"] = round(
        float(top_k_accuracy_score(y_test, proba_test, k=3, labels=list(range(len(labels))))), 5
    )
    router_test["log_loss"] = round(float(log_loss(y_test, proba_test, labels=list(range(len(labels))))), 5)
    router_test["ece_15bin"] = round(ece(y_test, proba_test), 5)
    test_selective = selective_report(y_test, proba_test, threshold)
    print("router test:", router_test, flush=True)
    print("selective test:", test_selective, flush=True)

    # ------------------------------------------------------------- artifacts
    # Save the encoder at the root of the model directory, matching the HF repo layout.
    encoder.save(str(MODEL_DIR), safe_serialization=True)
    joblib.dump(final_clf, MODEL_DIR / "classifier.joblib", compress=3)
    joblib.dump(
        {"vectorizer": base["vectorizer"], "classifier": base["classifier"], "C": base["C"]},
        ROOT / "models" / "tfidf_baseline.joblib",
        compress=3,
    )
    (MODEL_DIR / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    router_config = {
        "model_name": "banking77-minilm-router",
        "task": "multi-class support ticket intent classification",
        "base_encoder": BASE_MODEL,
        "encoder_frozen": True,
        "num_labels": len(labels),
        "embedding_dim": int(e_train.shape[1]),
        "classifier": "multinomial logistic regression",
        "classifier_C": best_c,
        "abstain_threshold": threshold,
        "selective_accuracy_target": SELECTIVE_TARGET,
        "max_seq_length": int(encoder.max_seq_length),
        "trained_on_rows": int(len(fit)),
        "test_rows": int(len(test)),
        "label_order": "alphabetical, see labels.json",
        "decision_rule": "auto_route if max softmax probability >= abstain_threshold else human_review",
        "notes": "The encoder was kept frozen; only the logistic head was trained. Threshold and C were selected on validation data.",
    }
    (MODEL_DIR / "router_config.json").write_text(json.dumps(router_config, indent=2), encoding="utf-8")

    metrics = {
        "dataset": "Banking77 (cleaned and re-split; see reports/dataset_stats.json)",
        "seed": SEED,
        "rows": {"train": len(train), "validation": len(val), "test": len(test), "fit_final": len(fit)},
        "labels": len(labels),
        "selection": {
            "baseline_C": base["C"],
            "baseline_grid": base["grid"],
            "router_C": best_c,
            "router_grid": grid,
            "abstain_threshold": threshold,
            "threshold_rule": f"max coverage on validation with routed accuracy >= {SELECTIVE_TARGET} and >= 30 routed rows",
        },
        "baseline": {"validation": base["val_metrics"], "test": baseline_test},
        "router": {
            "validation": best_metrics,
            "test": router_test,
            "selective_target": SELECTIVE_TARGET,
            "selective_validation": val_selective,
            "selective_test": test_selective,
        },
        "deltas_test": {
            "accuracy_pp": round(100 * (router_test["accuracy"] - baseline_test["accuracy"]), 2),
            "macro_f1_pp": round(100 * (router_test["macro_f1"] - baseline_test["macro_f1"]), 2),
            "error_reduction_pct": round(
                100 * (1 - (1 - router_test["accuracy"]) / (1 - baseline_test["accuracy"])), 2
            ),
        },
        "versions": {
            "python": "3.11",
            "scikit_learn": sklearn.__version__,
            "sentence_transformers": __import__("sentence_transformers").__version__,
        },
        "train_seconds": round(time.time() - started, 1),
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (REPORTS / "threshold_sweep.csv").write_text(
        pd.DataFrame(threshold_sweep).to_csv(index=False), encoding="utf-8"
    )

    # Per-class metrics for the router.
    from sklearn.metrics import precision_recall_fscore_support

    p, r, f1, support = precision_recall_fscore_support(
        y_test, pred_test, labels=list(range(len(labels))), zero_division=0
    )
    per_class = pd.DataFrame(
        {
            "label": labels,
            "label_name": [labels[i].replace("_", " ").title() for i in range(len(labels))],
            "precision": p.round(4),
            "recall": r.round(4),
            "f1": f1.round(4),
            "support": support,
        }
    ).sort_values("f1")
    per_class.to_csv(REPORTS / "per_class_metrics.csv", index=False)

    # Prediction table: enough for independent verification and error analysis.
    top3_labels = [[labels[j] for j in row] for row in top3]
    top3_probs = [[round(float(proba_test[i, j]), 5) for j in row] for i, row in enumerate(top3)]
    pred_df = pd.DataFrame(
        {
            "id": test["id"],
            "text": test["text"],
            "true_label": test["label"],
            "true_label_name": test["label_name"],
            "router_label": [labels[i] for i in pred_test],
            "router_confidence": proba_test.max(axis=1).round(5),
            "router_correct": pred_test == y_test,
            "auto_routed": proba_test.max(axis=1) >= threshold,
            "top3_labels": [" | ".join(x) for x in top3_labels],
            "top3_probs": [" | ".join(f"{v:.3f}" for v in x) for x in top3_probs],
            "baseline_label": [labels[int(label_to_id[x])] for x in base_pred],
            "baseline_correct": base_pred == test["label"].to_numpy(),
        }
    )
    pred_df.to_csv(REPORTS / "test_predictions.csv", index=False)

    # Sanity check: reload the saved encoder from the artifact and score 3 examples.
    reloaded = SentenceTransformer(str(MODEL_DIR), device="cpu", local_files_only=True)
    sample = test["text"].head(3).tolist()
    sample_vecs = reloaded.encode(sample, normalize_embeddings=True, convert_to_numpy=True)
    sample_proba = final_clf.predict_proba(sample_vecs)
    assert np.allclose(sample_proba, proba_test[:3], atol=1e-4), "Reloaded artifact differs from trained head"
    print(f"artifact reload check passed; total {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
