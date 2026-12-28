"""Web app for AgenticDS. Start it with: streamlit run app.py"""

import json
from dataclasses import replace

import streamlit as st
from openai import OpenAIError

from agenticds import cli, pipeline
from agenticds.config import PROJECT_DIR, Settings
from agenticds.llm.client import StructuredOutputError
from agenticds.retrieval.fusion import fuse

DOCS = PROJECT_DIR / "docs"
AGENT, FAST = "Agent", "Fast search"
STEPS = {
    "plan": "Planning the search",
    "retrieve": "Searching 5,000 datasets",
    "critique": "Checking each dataset against your request",
}
METHODS = {"dense": "meaning", "bm25": "keywords", "graph": "names and links"}
STATUS = {
    "accepted": "Found enough matching datasets.",
    "partial": "Found only a few matching datasets.",
    "no_match": "No dataset could be confirmed. Try a broader request.",
}


@st.cache_resource(show_spinner="Loading the search index. This is slow only the first time.")
def load_executor():
    return pipeline.build_executor(Settings())


def agent_search(query: str, top_k: int, rounds: int) -> dict:
    settings = replace(Settings(), max_iterations=rounds)
    if not settings.api_key or not settings.base_url:
        raise ValueError("Agent mode needs AGENTICDS_API_KEY and AGENTICDS_BASE_URL in the .env file.")
    search = pipeline.build_pipeline(settings, load_executor())
    with st.status("Starting", expanded=True) as box:

        def show(step: str, iteration: int) -> None:
            label = f"Round {iteration}: {STEPS[step]}"
            box.update(label=label)
            box.write(label)

        try:
            result = search.run(query, top_k, on_step=show)
        except Exception:
            box.update(label="Search failed", state="error")
            raise
        box.update(label="Search finished", state="complete", expanded=False)
    cli.save_result(result, settings.output_dir)
    return result


def fast_search(query: str, top_k: int) -> dict:
    executor = load_executor()
    found = fuse(
        {"dense:0": executor.dense.search(query, 50), "bm25:0": executor.sparse.search(query, 50)}
    )
    return {"query": query, "status": "fast", "results": found[:top_k]}


def show_dataset(rank: int, item: dict) -> None:
    # Descriptions and LLM text come from outside, so they are shown as plain text, not Markdown.
    dataset = item["dataset"]
    with st.container(border=True):
        left, right = st.columns([5, 1], vertical_alignment="center")
        left.markdown(f"**{rank}. [{dataset['id']}](https://huggingface.co/datasets/{dataset['id']})**")
        if "final_score" in item:
            right.markdown(f"Score **{item['final_score']:.2f}**")
        languages = dataset["language"]
        more = f" and {len(languages) - 5} more" if len(languages) > 5 else ""
        st.text(
            f"License: {', '.join(dataset['license']) or 'unknown'}   |   "
            f"Language: {', '.join(languages[:5]) or 'unknown'}{more}   |   "
            f"Downloads: {dataset['downloads'] or 0:,}"
        )
        for reason in item.get("missing_evidence", []):
            st.text(f"Not confirmed: {reason}")
        found_by = dict.fromkeys(METHODS[e["source"].split(":")[0]] for e in item["evidence"])
        st.caption(f"Found by {', '.join(found_by)}")
        if dataset["description"].strip():
            with st.expander("Description"):
                st.text(" ".join(dataset["description"].split()))


def show_steps(history: list[dict]) -> None:
    for entry in history:
        plan = entry["search_plan"]
        st.subheader(f"Round {entry['iteration']} ({entry['seconds']:.1f} s)")
        st.text("Search queries:\n" + "\n".join(f"- {q}" for q in plan["search_queries"]))
        if plan["hard_constraints"]:
            st.text("Must have:\n" + "\n".join(f"- {c}" for c in plan["hard_constraints"]))
        st.dataframe(
            [
                {
                    "Dataset": e["dataset_id"],
                    "Verdict": e["status"].capitalize(),
                    "Critic score": e["score"],
                    "Reason": "; ".join(e["violations"] + e["missing_evidence"]),
                }
                for e in sorted(entry["critic"]["evaluations"], key=lambda e: -e["score"])
            ],
            hide_index=True,
            width="stretch",
        )


def show_result(result: dict) -> None:
    st.divider()
    st.text(f"Results for: {result['query']}")
    if result["status"] == "fast":
        st.info("Fast search ranks by similarity only. Nothing here was checked against your request.")
        for rank, item in enumerate(result["results"], start=1):
            show_dataset(rank, item)
        return

    notice = st.success if result["status"] == "accepted" else st.warning
    notice(STATUS[result["status"]])
    unverified = result["unverified"]
    accepted_tab, unverified_tab, steps_tab = st.tabs(
        [f"Accepted ({len(result['results'])})", f"Unverified ({len(unverified)})", "How it searched"]
    )
    with accepted_tab:
        for rank, item in enumerate(result["results"], start=1):
            show_dataset(rank, item)
        if not result["results"]:
            st.write("No accepted datasets.")
    with unverified_tab:
        st.caption("The public information was not enough to decide. Check these yourself.")
        for rank, item in enumerate(unverified, start=1):
            show_dataset(rank, item)
    with steps_tab:
        show_steps(result["history"])
    st.download_button(
        "Download full result (JSON)",
        json.dumps(result, indent=2, ensure_ascii=False),
        file_name="agenticds_result.json",
        mime="application/json",
    )


def search_page() -> None:
    st.title("AgenticDS")
    st.write("Describe the training data you need. AgenticDS searches 5,000 popular Hugging Face datasets.")

    with st.form("search"):
        query = st.text_input(
            "What data do you need?", placeholder="English medical question answering datasets"
        )
        mode = st.radio(
            "Search mode",
            [AGENT, FAST],
            captions=["Checks the best matches. Uses your LLM API.", "Free, no API key. No checking."],
            horizontal=True,
        )
        left, right = st.columns(2)
        top_k = left.slider("Datasets to show", 1, 20, 5)
        rounds = right.slider("Most search rounds (Agent only)", 1, 5, min(Settings().max_iterations, 5))
        submitted = st.form_submit_button("Search", type="primary")
    if st.button("Show a saved example"):
        example = (DOCS / "example_search.json").read_text(encoding="utf-8")
        st.session_state.result = json.loads(example)

    if submitted:
        st.session_state.pop("result", None)
        query = query.strip()
        if not query:
            st.warning("Type what data you need first.")
        else:
            try:
                st.session_state.result = (
                    agent_search(query, top_k, rounds) if mode == AGENT else fast_search(query, top_k)
                )
            except ValueError as error:
                st.error(str(error))
            except (OpenAIError, StructuredOutputError) as error:
                # The type only: API messages can contain parts of the key.
                st.error(
                    f"The LLM request failed ({type(error).__name__}). Check the key, address and "
                    "model in .env, or use Fast search."
                )
    if "result" in st.session_state:
        show_result(st.session_state.result)


def benchmark_page() -> None:
    st.title("Benchmark")
    st.warning(
        "Early evidence only. AI suggested the labels, and most have not been checked by a person. "
        "The agent ran once on each of the 10 queries."
    )
    st.image((DOCS / "images" / "benchmark.svg").read_text(encoding="utf-8"), width="stretch")
    st.subheader("Scores for each query (NDCG@5)")
    queries = json.loads((DOCS / "benchmark_results.json").read_text(encoding="utf-8"))["queries"]
    st.dataframe([{"Query": q["query"], **q["ndcg"]} for q in queries], hide_index=True, width="stretch")


st.set_page_config(page_title="AgenticDS", page_icon=":material/search:")
st.navigation(
    [
        st.Page(search_page, title="Search", icon=":material/search:", default=True),
        st.Page(benchmark_page, title="Benchmark", icon=":material/bar_chart:"),
    ]
).run()
