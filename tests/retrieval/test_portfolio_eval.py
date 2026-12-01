import hashlib
import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
evaluation = importlib.import_module("evaluate_portfolio_demo")


def test_recall_uses_all_reference_positives_and_precision_uses_returned_items():
    relevant = {str(i) for i in range(20)}
    assert evaluation.retrieval_metrics(["0", "wrong", "1"], relevant) == {
        "hits_at_5": 2,
        "hits_at_10": 2,
        "recall_at_5": 0.1,
        "recall_at_10": 0.1,
        "recall_ceiling_at_10": 0.5,
        "precision_among_returned": 2 / 3,
    }
    assert evaluation.retrieval_metrics([], relevant)["recall_at_10"] == 0
    with pytest.raises(ValueError, match="unique"):
        evaluation.retrieval_metrics(["0", "0"], relevant)


def test_latency_uses_median_and_nearest_rank_p95():
    assert evaluation.latency([5, 1, 2, 3]) == {
        "n": 4,
        "p50_seconds": 2.5,
        "p95_seconds": 5,
    }


def test_saved_plans_match_exact_request_and_never_mutate_ledger():
    payload = {"input": "finbro"}
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    response = {"status": "completed", "estimated_usd": 0.002}
    records = {key: {"request_sha256": key, "response": response}}
    ledger = evaluation.SavedPlans(records)

    assert ledger.call(key, payload) == response | {"resumed": True}
    assert "resumed" not in response
    with pytest.raises(ValueError, match="No completed saved"):
        ledger.call(key, {"input": "techbro"})
