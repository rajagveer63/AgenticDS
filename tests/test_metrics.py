import pytest

from agenticds.evaluation.metrics import evaluate


def test_perfect_ranking():
    scores = evaluate(["a", "b"], {"a": 2, "b": 1}, k=2)
    assert scores.pop("Unjudged") == 0
    assert all(value == pytest.approx(1.0) for value in scores.values())


def test_partial_ranking_counts_unjudged_results():
    scores = evaluate(["new", "a"], {"a": 1, "b": 1}, k=2)
    assert scores["Precision@2"] == 0.5
    assert scores["RR@2"] == 0.5
    assert scores["AP@2"] == 0.25
    assert scores["Unjudged"] == 1


def test_no_relevant_labels():
    assert evaluate(["a"], {"a": 0}, k=1)["NDCG@1"] == 0.0
