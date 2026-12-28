import math
import re
from collections import defaultdict

import networkx as nx

MIN_PARTIAL_NAME = 5  # shorter names only match exactly


def normalize_name(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


class GraphRetriever:
    """Datasets linked to their author, tasks, languages, licenses and tags."""

    def __init__(self, records: list[dict]):
        self.records = {r["id"]: r for r in records}
        self.names = {r["id"]: normalize_name(r["id"].split("/")[-1]) for r in records}
        self.graph = nx.Graph()
        self.entity_nodes = defaultdict(set)
        for record in records:
            self._add(record)

    def _add(self, record: dict) -> None:
        links = [("author", record["author"])]
        for kind in ("task", "language", "license"):
            links += [(kind, value) for value in record[kind]]
        links += [("tag", tag) for tag in record["tags"] if ":" not in tag]
        dataset_node = ("dataset", record["id"])
        self.graph.add_node(dataset_node)
        for kind, value in links:
            value = (value or "").strip().lower()
            if value:
                self.graph.add_edge(dataset_node, (kind, value))
                self.entity_nodes[value].add((kind, value))

    def search(self, entities: list[str], top_k: int) -> list[dict]:
        """Datasets whose name matches an entity, or that link to it."""
        scores, evidence = defaultdict(float), defaultdict(list)
        for entity in dict.fromkeys(e.strip().lower() for e in entities):
            for dataset_id, weight in self._match_names(entity):
                scores[dataset_id] += weight
                evidence[dataset_id].append(f"name:{entity}")
            for node in sorted(self.entity_nodes.get(entity, ())):
                self._spread(node, scores, evidence)
        return self._rank(scores, evidence, top_k)

    def related(self, dataset_id: str, top_k: int) -> list[dict]:
        """Datasets that share links with the given dataset."""
        scores, evidence = defaultdict(float), defaultdict(list)
        for node in self.graph.neighbors(("dataset", dataset_id)):
            self._spread(node, scores, evidence)
        scores.pop(dataset_id, None)
        return self._rank(scores, evidence, top_k)

    def _match_names(self, entity: str):
        wanted = normalize_name(entity.split("/")[-1])
        if not wanted:
            return
        for dataset_id, name in self.names.items():
            if name == wanted:
                yield dataset_id, 1.0
            elif len(wanted) >= MIN_PARTIAL_NAME and wanted in name:
                yield dataset_id, 0.5

    def _spread(self, node, scores, evidence) -> None:
        weight = 1 / math.log2(self.graph.degree(node) + 2)  # rare links count more
        for _, dataset_id in self.graph.neighbors(node):
            scores[dataset_id] += weight
            evidence[dataset_id].append(":".join(node))

    def _rank(self, scores, evidence, top_k) -> list[dict]:
        ranked = sorted(
            scores.items(), key=lambda x: (-x[1], -self.records[x[0]]["downloads"], x[0])
        )
        return [
            {"dataset": self.records[i], "score": score, "evidence": evidence[i]}
            for i, score in ranked[:top_k]
        ]
