"""Reusable inference wrapper for Triage77 (Banking77 MiniLM Router)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "banking77-minilm-router"


def _asset(source: str, filename: str) -> str:
    """Return a local file path, downloading the file if source is a Hub repo id."""
    path = Path(source)
    if path.is_dir():
        return str(path / filename)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=source, filename=filename)


class TicketRouter:
    """Frozen MiniLM encoder followed by a trained multinomial logistic head."""

    def __init__(self, source: str | Path = DEFAULT_MODEL, device: str = "cpu"):
        source = str(source)
        local = Path(source).is_dir()
        encoder_source = source if not local else str(Path(source))
        self.encoder = SentenceTransformer(encoder_source, device=device, local_files_only=local)
        self.classifier = joblib.load(_asset(source, "classifier.joblib"))
        with open(_asset(source, "labels.json"), encoding="utf-8") as f:
            self.labels: list[str] = json.load(f)
        with open(_asset(source, "router_config.json"), encoding="utf-8") as f:
            self.config: dict = json.load(f)
        self.threshold: float = float(self.config["abstain_threshold"])

    def predict(self, texts: str | Iterable[str], top_k: int = 3) -> list[dict]:
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if not texts:
            return []
        vectors = self.encoder.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        proba = self.classifier.predict_proba(vectors)
        out = []
        for text, row in zip(texts, proba):
            order = np.argsort(-row)[:top_k]
            confidence = float(row[order[0]])
            out.append(
                {
                    "text": text,
                    "label": self.labels[int(order[0])],
                    "confidence": round(confidence, 4),
                    "route": "auto_route" if confidence >= self.threshold else "human_review",
                    "top_k": [
                        {"label": self.labels[int(i)], "confidence": round(float(row[i]), 4)}
                        for i in order
                    ],
                }
            )
        return out
