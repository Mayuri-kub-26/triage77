"""Clean Banking77 and create reproducible train/validation/test files.

Source: https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data
The raw files are kept unchanged in data/raw so every number in the reports can
be traced back to the public release.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
SEED = 42


def display_name(label: str) -> str:
    small = {"atm", "pin", "iban", "bic", "sepa", "fee", "fees", "id", "uk", "us"}
    words = []
    for word in label.split("_"):
        words.append(word.upper() if word in small else word.capitalize())
    return " ".join(words)


def clean(frame: pd.DataFrame, split: str) -> tuple[pd.DataFrame, dict]:
    before = len(frame)
    df = frame.copy()
    df["text"] = (
        df["text"].astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    df["category"] = df["category"].astype(str).str.strip()
    empty = int((df["text"] == "").sum())
    df = df[df["text"] != ""]

    # Identical wording with two different labels cannot be learned honestly.
    per_text = df.groupby("text")["category"].nunique()
    conflicts = set(per_text[per_text > 1].index)
    df = df[~df["text"].isin(conflicts)]
    conflict_rows = len(conflicts)

    exact_dupes = int(df.duplicated(subset=["text", "category"]).sum())
    df = df.drop_duplicates(subset=["text", "category"]).reset_index(drop=True)
    df["split"] = split
    stats = {
        "rows_in": before,
        "empty_text_rows_removed": empty,
        "conflicting_texts_removed": conflict_rows,
        "duplicate_rows_removed": exact_dupes,
        "rows_out": len(df),
    }
    return df, stats


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw_train = pd.read_csv(RAW / "train.csv")
    raw_test = pd.read_csv(RAW / "test.csv")

    train_all, train_stats = clean(raw_train, "train")
    test, test_stats = clean(raw_test, "test")

    labels_train = set(train_all["category"])
    labels_test = set(test["category"])
    if labels_train != labels_test:
        raise ValueError(f"Label mismatch: {labels_train ^ labels_test}")

    train, val = train_test_split(
        train_all,
        test_size=0.10,
        random_state=SEED,
        stratify=train_all["category"],
    )
    train = train.sort_values(["category", "text"]).reset_index(drop=True)
    val = val.sort_values(["category", "text"]).reset_index(drop=True)
    test = test.sort_values(["category", "text"]).reset_index(drop=True)

    names = {label: display_name(label) for label in sorted(labels_train)}
    for frame in (train, val, test):
        frame.insert(0, "id", range(len(frame)))
        frame["label_name"] = frame["category"].map(names)
        frame.rename(columns={"category": "label"}, inplace=True)
        frame.drop(columns=["split"], inplace=True)

    cols = ["id", "text", "label", "label_name"]
    train[cols].to_csv(OUT / "train.csv", index=False)
    val[cols].to_csv(OUT / "validation.csv", index=False)
    test[cols].to_csv(OUT / "test.csv", index=False)
    full = pd.concat(
        [train.assign(split="train"), val.assign(split="validation"), test.assign(split="test")],
        ignore_index=True,
    )
    full.to_csv(OUT / "banking77_clean.csv", index=False)

    taxonomy = (
        full.groupby(["label", "label_name", "split"]).size().unstack(fill_value=0).reset_index()
    )
    taxonomy["total"] = taxonomy[["train", "validation", "test"]].sum(axis=1)
    taxonomy = taxonomy.sort_values("label")
    taxonomy.to_csv(OUT / "label_taxonomy.csv", index=False)

    stats = {
        "source": "PolyAI Banking77 (Casaneuva et al., 2020)",
        "seed": SEED,
        "raw_train_rows": len(raw_train),
        "raw_test_rows": len(raw_test),
        "train": train_stats,
        "test": test_stats,
        "final_rows": {"train": len(train), "validation": len(val), "test": len(test)},
        "num_labels": len(names),
        "text_chars": {
            "min": int(full["text"].str.len().min()),
            "median": float(full["text"].str.len().median()),
            "max": int(full["text"].str.len().max()),
        },
        "label_count_range": {
            "train_min": int(train["label"].value_counts().min()),
            "train_max": int(train["label"].value_counts().max()),
            "test_min": int(test["label"].value_counts().min()),
            "test_max": int(test["label"].value_counts().max()),
        },
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
