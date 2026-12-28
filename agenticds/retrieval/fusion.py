from collections import Counter, defaultdict


def fuse(results: dict[str, list[dict]], k: int = 60) -> list[dict]:
    """Group-normalized reciprocal rank fusion. Scores fall between 0 and 1.

    Sources are named "group:detail", for example "dense:0". Each group has equal weight,
    so extra lists in one group cannot outvote the others.
    """
    lists = {source: items for source, items in results.items() if items}
    group_sizes = Counter(source.split(":")[0] for source in lists)

    datasets, scores, evidence = {}, defaultdict(float), defaultdict(list)
    for source, items in lists.items():
        weight = 1 / (len(group_sizes) * group_sizes[source.split(":")[0]])
        for rank, item in enumerate(items, start=1):
            dataset_id = item["dataset"]["id"]
            datasets[dataset_id] = item["dataset"]
            scores[dataset_id] += weight * (k + 1) / (k + rank)
            evidence[dataset_id].append(
                {
                    "source": source,
                    "rank": rank,
                    "score": item["score"],
                    "graph_links": item.get("evidence", []),
                }
            )
    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return [
        {"dataset": datasets[i], "score": score, "evidence": evidence[i]} for i, score in ranked
    ]
