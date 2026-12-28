from agenticds.contracts import ExecutionPlan, SearchPlan


def dataset(dataset_id, **fields):
    base = {
        "id": dataset_id, "author": dataset_id.split("/")[0], "description": "", "downloads": 0,
        "likes": 0, "tags": [], "language": [], "license": [], "task": [], "size_category": [],
    }  # fmt: skip
    return {**base, **fields}


def hit(dataset_id, score=1.0, **fields):
    return {"dataset": dataset(dataset_id, **fields), "score": score, "evidence": []}


def plan(*queries, **fields):
    return SearchPlan(search_queries=list(queries) or ["q"], **fields)


def execution(**fields):
    base = {
        "dense_search": True, "bm25_search": True, "graph_search": False, "dense_top_k": 10,
        "bm25_top_k": 10, "graph_depth": 0, "fusion_method": "RRF",
    }  # fmt: skip
    return ExecutionPlan(**{**base, **fields})
