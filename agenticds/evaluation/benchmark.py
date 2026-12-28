"""Compare the search methods on labeled queries.

Each JSON file in the benchmark folder holds {"query": ..., "ground_truth": {id: 0 | 1 | 2}}.
"""

import json
import time
from pathlib import Path

import pandas as pd

from agenticds.evaluation.metrics import evaluate
from agenticds.retrieval.fusion import fuse


def load_queries(folder: Path) -> list[dict]:
    queries = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
    if not queries:
        raise FileNotFoundError(f"No benchmark files in {folder}")
    return queries


def run(executor, queries: list[dict], k: int = 10, pipeline=None) -> pd.DataFrame:
    """One row per query and method. Pass a pipeline to include AgenticDS (uses the LLM API)."""
    methods = {
        "Dense": lambda q: executor.dense.search(q, k),
        "BM25": lambda q: executor.sparse.search(q, k),
        "Hybrid": lambda q: fuse(
            {"dense:0": executor.dense.search(q, 50), "bm25:0": executor.sparse.search(q, 50)}
        ),
    }
    if pipeline:
        methods["AgenticDS"] = lambda q: pipeline.run(q, top_k=k)["results"]

    rows = []
    for item in queries:
        for name, search in methods.items():
            start = time.perf_counter()
            ids = [r["dataset"]["id"] for r in search(item["query"])]
            seconds = time.perf_counter() - start
            scores = evaluate(ids, item["ground_truth"], k)
            rows.append({"Query": item["query"], "Method": name, **scores, "Seconds": seconds})
    return pd.DataFrame(rows)


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.groupby("Method", sort=False).mean(numeric_only=True).round(4)
