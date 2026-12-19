"""Build the Hugging Face and Kaggle release folders plus zip files.

Run after training and reports:
    python src/make_release.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "banking77-minilm-router"
REPORTS = ROOT / "reports"
RELEASE = ROOT / "release"
HF_USER = "ItsMayuri26"
KAGGLE_USER = "mayurik26"


def fresh_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def strip_frontmatter(text: str) -> str:
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            return parts[2].lstrip()
    return text


def zip_folder(folder: Path, out_base: Path) -> Path:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    target = Path(shutil.make_archive(str(out_base), "zip", root_dir=folder))
    return target


def build_hf_dataset() -> None:
    out = fresh_dir(RELEASE / "hf_dataset")
    for name in ("train", "validation", "test"):
        df = pd.read_csv(PROCESSED / f"{name}.csv")
        df.to_parquet(out / f"{name}.parquet", index=False)
    full = pd.read_csv(PROCESSED / "banking77_clean.csv")
    full.to_parquet(out / "banking77_clean.parquet", index=False)
    shutil.copy2(PROCESSED / "label_taxonomy.csv", out / "label_taxonomy.csv")
    labels = sorted(full["label"].unique().tolist())
    (out / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    card = (ROOT / "dataset" / "README.md").read_text(encoding="utf-8")
    (out / "README.md").write_text(card, encoding="utf-8")
    print("HF dataset folder:", [p.name for p in sorted(out.iterdir())])


def build_hf_model() -> None:
    out = fresh_dir(RELEASE / "hf_model")
    for item in MODEL_DIR.iterdir():
        if item.name == "README.md":
            continue  # replaced with the model card below
        dest = out / item.name
        if item.is_dir():
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)
    card = (ROOT / "model" / "README.md").read_text(encoding="utf-8")
    (out / "README.md").write_text(card, encoding="utf-8")
    shutil.copy2(REPORTS / "metrics.json", out / "metrics.json")
    shutil.copy2(REPORTS / "per_class_metrics.csv", out / "per_class_metrics.csv")
    shutil.copy2(ROOT / "reports" / "figures" / "model_comparison.png", out / "model_comparison.png")
    print("HF model folder files:", [p.name for p in sorted(out.iterdir())])


def build_kaggle() -> None:
    base = fresh_dir(RELEASE / "kaggle")
    dataset_card = strip_frontmatter((ROOT / "dataset" / "README.md").read_text(encoding="utf-8"))
    model_card = (ROOT / "model" / "README.md").read_text(encoding="utf-8")

    # ---- cleaned dataset for Kaggle
    ds = fresh_dir(base / "banking77-triage-clean")
    for name in ("train.csv", "validation.csv", "test.csv", "banking77_clean.csv", "label_taxonomy.csv"):
        shutil.copy2(PROCESSED / name, ds / name)
    shutil.copy2(PROCESSED / "label_taxonomy.csv", ds / "label_taxonomy.csv")
    (ds / "README.md").write_text(dataset_card, encoding="utf-8")
    metadata = {
        "title": "Banking77 Triage Clean",
        "id": f"{KAGGLE_USER}/banking77-triage-clean",
        "subtitle": "Cleaned Banking77 support-intent data with fixed splits",
        "description": (
            "Cleaned derivative of PolyAI's Banking77 (CC BY 4.0). 13,078 English banking "
            "support messages, 77 intents, fixed 8,999 / 1,000 / 3,079 train/validation/test "
            "splits. Whitespace normalised, 5 exact duplicates removed, readable label names "
            "and count table added. No text was rewritten or relabelled. See README.md."
        ),
        "licenses": [{"name": "CC-BY-4.0"}],
        "keywords": ["text classification", "banking", "nlp", "intent detection", "customer support", "sklearn"],
    }
    zip_folder(ds, base / "banking77-triage-clean")
    (ds / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # ---- model weights as a Kaggle dataset (for Kaggle-only users)
    ms = fresh_dir(base / "triage77-model-weights")
    inner = ms / "banking77-minilm-router"
    inner.mkdir()
    for item in MODEL_DIR.iterdir():
        if item.name == "README.md":
            continue
        dest = inner / item.name
        if item.is_dir():
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)
    shutil.copy2(ROOT / "model" / "README.md", inner / "README.md")
    shutil.copy2(REPORTS / "metrics.json", inner / "metrics.json")
    (ms / "README.md").write_text(
        "# Triage77 model weights\n\n"
        "This is the trained Triage77 routing artifact. The same files live in the Hugging Face "
        "model repository and in the GitHub repo under `models/banking77-minilm-router/`.\n\n"
        "Quick start (run from this folder):\n\n"
        "```python\n"
        "from sentence_transformers import SentenceTransformer\n"
        "import joblib, json, numpy as np\n\n"
        "encoder = SentenceTransformer('banking77-minilm-router', device='cpu')\n"
        "head = joblib.load('banking77-minilm-router/classifier.joblib')\n"
        "labels = json.load(open('banking77-minilm-router/labels.json'))\n"
        "config = json.load(open('banking77-minilm-router/router_config.json'))\n\n"
        "vec = encoder.encode(['My card has not arrived yet'], normalize_embeddings=True)\n"
        "p = head.predict_proba(vec)[0]\n"
        "i = int(np.argmax(p))\n"
        "route = 'auto_route' if p[i] >= config['abstain_threshold'] else 'human_review'\n"
        "print(labels[i], round(float(p[i]), 3), route)\n"
        "```\n\n"
        "## Model card\n\n" + model_card + "\n",
        encoding="utf-8",
    )
    model_meta = {
        "title": "Triage77 Model Weights",
        "id": f"{KAGGLE_USER}/triage77-model-weights",
        "subtitle": "Frozen MiniLM encoder plus logistic head for Banking77 routing",
        "description": (
            "Triage77 maps short English banking support messages to 77 intents and sends "
            "low-confidence tickets to human review. Held-out test accuracy 92.95% and macro F1 "
            "0.9294, versus 89.02% / 0.8901 for a TF-IDF + LinearSVC baseline. Auto-routes 89.38% "
            "of test tickets at 97.13% accuracy at threshold 0.68. Encoder Apache-2.0; data CC BY 4.0."
        ),
        "licenses": [{"name": "Apache-2.0"}],
        "keywords": ["sentence-transformers", "intent classification", "banking77", "nlp", "sklearn"],
    }
    zip_folder(ms, base / "triage77-model-weights")
    (ms / "dataset-metadata.json").write_text(json.dumps(model_meta, indent=2), encoding="utf-8")


def main() -> None:
    RELEASE.mkdir(exist_ok=True)
    build_hf_dataset()
    build_hf_model()
    build_kaggle()
    print("\nRelease ready under", RELEASE)
    for path in sorted(RELEASE.rglob("*")):
        if path.is_file() and path.suffix == ".zip":
            print(f"  {path.relative_to(ROOT)}  ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
