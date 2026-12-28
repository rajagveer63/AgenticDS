import re

import numpy as np

from agenticds.retrieval.records import search_text


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class SparseRetriever:
    """Keyword search with BM25."""

    def __init__(self, records: list[dict], k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi

        self.records = records
        self.index = BM25Okapi([tokenize(search_text(r)) for r in records], k1=k1, b=b)

    def search(self, query: str, top_k: int) -> list[dict]:
        scores = self.index.get_scores(tokenize(query))
        best = np.argsort(-scores, kind="stable")[:top_k]
        return [
            {"dataset": self.records[i], "score": float(scores[i])} for i in best if scores[i] > 0
        ]
