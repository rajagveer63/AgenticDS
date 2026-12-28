import pytest
from helpers import execution, hit, plan

from agenticds.contracts import CriticFeedback, DatasetEvaluation
from agenticds.llm.client import StructuredOutputError
from agenticds.pipeline import SearchPipeline


class FakeAgents:
    """Plays every role. rounds[i] maps the dataset ids found in round i to a verdict."""

    def __init__(self, *rounds, plans=None, fail_in_round=None):
        self.rounds = rounds
        self.plans = plans or [plan(f"query {i}") for i in range(len(rounds))]
        self.fail_in_round = fail_in_round
        self.planner, self.engineer, self.executor, self.critic = (
            Role(self._plan), Role(lambda p: execution()), Role(self._execute), Role(self._judge)
        )  # fmt: skip
        self.round = -1
        self.excluded = []

    def _plan(self, query, previous, feedback):
        self.round += 1
        if self.round == self.fail_in_round:
            raise StructuredOutputError("bad output")
        return self.plans[self.round]

    def _execute(self, plan, execution, limit, exclude):
        self.excluded.append(set(exclude))
        return {"candidates": [hit(i) for i in self.rounds[self.round]], "counts": {}}

    def _judge(self, query, plan, candidates):
        verdicts = self.rounds[self.round]
        return CriticFeedback(
            evaluations=[
                DatasetEvaluation(dataset_id=i, score=0.5, status=s) for i, s in verdicts.items()
            ],
            feedback="",
        )

    def pipeline(self, **options):
        return SearchPipeline(self.planner, self.engineer, self.executor, self.critic, **options)


class Role:
    def __init__(self, run):
        self.run = run


def ids(items):
    return [item["dataset"]["id"] for item in items]


def test_keeps_searching_and_keeps_earlier_results():
    fake = FakeAgents({"a": "accepted", "b": "rejected"}, {"c": "accepted", "d": "unverified"})
    result = fake.pipeline(min_accepted=2).run("q")
    assert result["status"] == "accepted"
    assert ids(result["results"]) == ["a", "c"]
    assert ids(result["unverified"]) == ["d"]
    assert fake.excluded == [set(), {"a", "b"}]


def test_stops_once_enough_are_accepted():
    fake = FakeAgents({"a": "accepted", "b": "accepted"}, {"c": "accepted"})
    assert len(fake.pipeline(min_accepted=2).run("q")["history"]) == 1


def test_top_k_limits_results_and_target():
    result = FakeAgents({"a": "accepted", "b": "accepted"}).pipeline().run("q", top_k=1)
    assert result["status"] == "accepted" and len(result["results"]) == 1


def test_stops_when_queries_repeat():
    fake = FakeAgents({"a": "accepted"}, {"b": "accepted"}, plans=[plan("Same"), plan("same")])
    result = fake.pipeline().run("q")
    assert result["status"] == "partial" and len(result["history"]) == 1


def test_later_failure_keeps_results_but_first_failure_is_raised():
    fake = FakeAgents({"a": "accepted"}, {}, fail_in_round=1)
    assert ids(fake.pipeline().run("q")["results"]) == ["a"]
    with pytest.raises(StructuredOutputError):
        FakeAgents({}, fail_in_round=0).pipeline().run("q")


def test_no_match():
    result = FakeAgents({"a": "rejected"}).pipeline(max_iterations=1).run("q")
    assert result["status"] == "no_match" and result["results"] == []
