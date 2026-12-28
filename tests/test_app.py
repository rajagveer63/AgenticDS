import json

import pytest

pytest.importorskip("streamlit")
import streamlit as st
from helpers import hit
from streamlit.testing.v1 import AppTest

from agenticds import cli, pipeline
from agenticds.config import PROJECT_DIR

EXAMPLE = json.loads((PROJECT_DIR / "docs" / "example_search.json").read_text(encoding="utf-8"))


class FakeSearch:
    def search(self, query, top_k):
        return [hit("a/one"), hit("b/two")]


class FakeExecutor:
    dense = sparse = FakeSearch()


@pytest.fixture
def app(monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setenv("AGENTICDS_API_KEY", "test-key")
    monkeypatch.setenv("AGENTICDS_BASE_URL", "http://localhost")
    monkeypatch.setattr(pipeline, "build_executor", lambda settings: FakeExecutor())
    monkeypatch.setattr(cli, "save_result", lambda result, folder: None)
    return AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=30).run()


def search(app, query, mode):
    app.text_input[0].set_value(query)
    app.radio[0].set_value(mode)
    return app.button[0].click().run()


def shown(app):
    return " ".join(m.value for m in app.markdown)


def test_saved_example(app):
    app.button[1].click().run()
    assert not app.exception
    assert EXAMPLE["results"][0]["dataset"]["id"] in shown(app)


def test_fast_search_needs_no_llm(app, monkeypatch):
    monkeypatch.setattr(pipeline, "build_pipeline", lambda *args: pytest.fail("used the LLM"))
    search(app, "anything", "Fast search")
    assert not app.exception
    assert "a/one" in shown(app)


def test_agent_search_shows_progress_and_results(app, monkeypatch):
    class Pipeline:
        def run(self, query, top_k, on_step):
            for step in ("plan", "retrieve", "critique"):
                on_step(step, 1)
            return EXAMPLE

    monkeypatch.setattr(pipeline, "build_pipeline", lambda *args: Pipeline())
    search(app, "medical questions", "Agent")
    assert not app.exception
    assert "Round 1: Planning the search" in shown(app)
    assert EXAMPLE["results"][0]["dataset"]["id"] in shown(app)


def test_missing_key_and_empty_query_are_explained(app, monkeypatch):
    search(app, "  ", "Agent")
    assert "Type what data you need" in app.warning[0].value
    monkeypatch.setenv("AGENTICDS_API_KEY", "")
    search(app, "medical questions", "Agent")
    assert not app.exception
    assert "AGENTICDS_API_KEY" in app.error[0].value
