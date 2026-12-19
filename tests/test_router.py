"""Smoke tests for the released artifact. Run: pytest -q"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.router import TicketRouter

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def router() -> TicketRouter:
    return TicketRouter(ROOT / "models" / "banking77-minilm-router")


def test_metadata(router: TicketRouter) -> None:
    assert len(router.labels) == 77
    assert router.threshold == pytest.approx(0.68)
    assert router.labels == sorted(router.labels)


def test_card_arrival(router: TicketRouter) -> None:
    r = router.predict("My card has not arrived and it has been two weeks")[0]
    assert r["label"] == "card_arrival"
    assert r["route"] == "auto_route"
    assert 0.0 < r["confidence"] <= 1.0
    assert r["confidence"] == r["top_k"][0]["confidence"]
    assert [x["confidence"] for x in r["top_k"]] == sorted(
        [x["confidence"] for x in r["top_k"]], reverse=True
    )


def test_double_charge(router: TicketRouter) -> None:
    r = router.predict("I was charged twice for the same coffee")[0]
    assert r["label"] == "transaction_charged_twice"
    assert r["route"] == "auto_route"


def test_low_confidence_goes_to_review(router: TicketRouter) -> None:
    r = router.predict("How do I order a replacement card?")[0]
    assert r["label"] == "order_physical_card"
    assert r["confidence"] < router.threshold
    assert r["route"] == "human_review"


def test_batch_and_empty(router: TicketRouter) -> None:
    assert router.predict([]) == []
    results = router.predict(["Where is my card?", "I was charged twice"])
    assert len(results) == 2
    assert all(set(r) == {"text", "label", "confidence", "route", "top_k"} for r in results)


def test_saved_metrics_match_predictions() -> None:
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(ROOT / "reports" / "test_predictions.csv")
    assert len(pred) == metrics["rows"]["test"] == 3079
    assert pred["router_correct"].mean() == pytest.approx(metrics["router"]["test"]["accuracy"], abs=1e-4)
    routed = pred[pred["auto_routed"]]
    assert len(routed) == metrics["router"]["selective_test"]["routed_count"]
    assert routed["router_correct"].mean() == pytest.approx(
        metrics["router"]["selective_test"]["routed_accuracy"], abs=1e-4
    )
