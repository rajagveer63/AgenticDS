from agenticds.contracts import ExecutionPlan, SearchPlan
from agenticds.retrieval.constraints import satisfies
from agenticds.retrieval.fusion import fuse


class Executor:
    """Runs an ExecutionPlan. No LLM is involved here."""

    def __init__(self, dense, sparse, graph):
        self.dense = dense
        self.sparse = sparse
        self.graph = graph

    def run(
        self,
        plan: SearchPlan,
        execution: ExecutionPlan,
        limit: int,
        exclude: frozenset[str] | set[str] = frozenset(),
    ) -> dict:
        results = {}
        for i, query in enumerate(dict.fromkeys(plan.search_queries)):
            if execution.dense_search:
                results[f"dense:{i}"] = self.dense.search(query, execution.dense_top_k)
            if execution.bm25_search:
                results[f"bm25:{i}"] = self.sparse.search(query, execution.bm25_top_k)
        if execution.graph_search:
            results["graph:entities"] = self.graph.search(plan.entities, top_k=20)
            if execution.graph_depth == 2:
                seeds = [item["dataset"]["id"] for item in fuse(results)[:5]]
                for seed in seeds:
                    results[f"graph:{seed}"] = self.graph.related(seed, top_k=10)

        fused = fuse(results)
        matching = [item for item in fused if satisfies(item["dataset"], plan)]
        new = [item for item in matching if item["dataset"]["id"] not in exclude]
        return {
            "candidates": new[:limit],
            "counts": {
                "per_source": {source: len(items) for source, items in results.items()},
                "unique": len(fused),
                "after_constraints": len(matching),
            },
        }
