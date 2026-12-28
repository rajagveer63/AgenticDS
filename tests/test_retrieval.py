import pytest
from helpers import dataset, execution, hit, plan

from agenticds.retrieval.constraints import satisfies
from agenticds.retrieval.executor import Executor
from agenticds.retrieval.fusion import fuse
from agenticds.retrieval.graph import GraphRetriever


def ids(items):
    return [item["dataset"]["id"] for item in items]


def test_graph_finds_datasets_by_name():
    graph = GraphRetriever(
        [dataset("a/medmcqa"), dataset("b/MedQA-USMLE-4-options"), dataset("c/cooking")]
    )
    assert ids(graph.search(["MedMCQA"], 10)) == ["a/medmcqa"]
    assert ids(graph.search(["MedQA"], 10)) == ["b/MedQA-USMLE-4-options"]


def test_graph_short_names_need_an_exact_match():
    graph = GraphRetriever([dataset("a/squad"), dataset("b/sq")])
    assert ids(graph.search(["sq"], 10)) == ["b/sq"]


def test_graph_related_excludes_the_dataset_itself():
    graph = GraphRetriever([dataset("a/x", tags=["law"]), dataset("b/y", tags=["law"])])
    assert ids(graph.related("a/x", 10)) == ["b/y"]


@pytest.mark.parametrize(
    "wanted, tags, expected",
    [
        ("Chinese", ["zh"], True),
        ("en", ["en"], True),
        ("English", ["en-US"], True),
        ("English", ["fr"], False),
        ("English", ["multilingual"], True),
        ("English", [], True),
        ("Klingon", ["en"], True),
    ],
)
def test_language_constraint(wanted, tags, expected):
    assert satisfies(dataset("a/x", language=tags), plan(language=wanted)) is expected


@pytest.mark.parametrize("tags, expected", [(["mit"], True), (["gpl-3.0"], False), ([], True)])
def test_license_constraint(tags, expected):
    assert satisfies(dataset("a/x", license=tags), plan(licenses=["MIT"])) is expected


def test_fusion_gives_each_group_equal_weight():
    fused = fuse({"dense:0": [hit("a")], "graph:0": [hit("b")], "graph:1": [hit("b")]})
    assert [item["score"] for item in fused] == pytest.approx([0.5, 0.5])


def test_fusion_top_score_is_one_and_empty_lists_are_ignored():
    fused = fuse({"dense:0": [hit("a")], "bm25:0": [hit("a")], "graph:entities": []})
    assert fused[0]["score"] == pytest.approx(1.0)


class FakeSearch:
    def search(self, query, top_k):
        return [hit("a"), hit("b", language=["fr"]), hit("c")]


def test_executor_applies_constraints_and_exclusions():
    executor = Executor(FakeSearch(), FakeSearch(), graph=None)
    output = executor.run(plan(language="English"), execution(), limit=10, exclude={"a"})
    assert ids(output["candidates"]) == ["c"]
