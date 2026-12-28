import pytest
from helpers import hit, plan
from pydantic import ValidationError

from agenticds.agents.critic import CriticAgent
from agenticds.config import Settings
from agenticds.contracts import CriticFeedback, DatasetEvaluation, SearchPlan
from agenticds.llm.client import LLMClient, StructuredOutputError


class FakeLLM:
    def __init__(self, *evaluations):
        self.evaluations = list(evaluations)
        self.calls = 0

    def generate_structured(self, prompt, system_prompt, response_model):
        self.calls += 1
        return CriticFeedback(evaluations=self.evaluations, feedback="try more")


def accepted(dataset_id):
    return DatasetEvaluation(dataset_id=dataset_id, score=0.9, status="accepted")


def test_critic_repairs_missing_duplicate_and_unknown_ids():
    llm = FakeLLM(accepted("a"), accepted("a"), accepted("invented"))
    feedback = CriticAgent(llm).run("q", plan(), [hit("a"), hit("b")])
    assert [(e.dataset_id, e.status) for e in feedback.evaluations] == [
        ("a", "accepted"),
        ("b", "unverified"),
    ]
    assert feedback.accepted_count == 1


def test_critic_batches_and_keeps_order():
    llm = FakeLLM()
    feedback = CriticAgent(llm, batch_size=2).run("q", plan(), [hit(c) for c in "abcde"])
    assert llm.calls == 3
    assert [e.dataset_id for e in feedback.evaluations] == list("abcde")


def test_accepted_dataset_cannot_have_open_issues():
    with pytest.raises(ValidationError):
        DatasetEvaluation(dataset_id="a", score=1.0, status="accepted", violations=["x"])


@pytest.fixture
def client(monkeypatch):
    client = LLMClient(Settings(api_key="test", base_url="http://localhost"))
    client.replies = []
    monkeypatch.setattr(client, "generate", lambda prompt, system: client.replies.pop(0))
    return client


def test_llm_output_accepts_code_fences_and_retries(client):
    client.replies = ["not json", '```json\n{"search_queries": ["x"]}\n```']
    assert client.generate_structured("p", "s", SearchPlan).search_queries == ["x"]


def test_llm_gives_up_after_the_last_attempt(client):
    client.replies = ["bad"] * 3
    with pytest.raises(StructuredOutputError):
        client.generate_structured("p", "s", SearchPlan)


def test_api_key_is_not_printed():
    assert "secret" not in repr(Settings(api_key="secret"))
