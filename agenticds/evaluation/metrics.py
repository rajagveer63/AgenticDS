"""Ranking metrics. Relevance labels: 0 (irrelevant), 1 (partly), 2 (fully relevant)."""

import math


def dcg(relevances: list[int]) -> float:
    return sum((2**rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(relevances, start=1))


def evaluate(retrieved: list[str], labels: dict[str, int], k: int) -> dict[str, float]:
    if k < 1:
        raise ValueError("k must be positive")
    top = list(dict.fromkeys(retrieved))[:k]
    relevances = [labels.get(dataset_id, 0) for dataset_id in top]
    total_relevant = sum(label > 0 for label in labels.values())
    hits = [rank for rank, rel in enumerate(relevances, start=1) if rel > 0]
    ideal = dcg(sorted(labels.values(), reverse=True)[:k])
    return {
        f"Precision@{k}": len(hits) / k,
        f"Recall@{k}": len(hits) / total_relevant if total_relevant else 0.0,
        f"RR@{k}": 1 / hits[0] if hits else 0.0,
        f"AP@{k}": (
            sum(i / rank for i, rank in enumerate(hits, start=1)) / min(total_relevant, k)
            if total_relevant
            else 0.0
        ),
        f"NDCG@{k}": dcg(relevances) / ideal if ideal else 0.0,
        "Unjudged": sum(dataset_id not in labels for dataset_id in top),
    }
