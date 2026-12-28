# AgenticDS

[![Tests](https://github.com/rajagveer63/AgenticDS/actions/workflows/tests.yml/badge.svg)](https://github.com/rajagveer63/AgenticDS/actions/workflows/tests.yml)

Describe the training data you need in plain language. AgenticDS searches 5,000 popular Hugging
Face datasets, checks each candidate against your request, and tells you why it was accepted or
rejected.

> This is an independent, compact implementation of ideas from the paper
> [From Intent to Improvement: Agentic Dataset Search for Better Model Training](https://arxiv.org/abs/2610.39608).
> The authors' official code is at [nju-websoft/AgenticDS](https://github.com/nju-websoft/AgenticDS).

![How AgenticDS works](docs/images/architecture.svg)

## Example

```
python -m agenticds search "English medical question answering datasets" --top-k 5
```

In this run, the search found 145 of the 5,000 datasets, and the Critic checked the best 20.

![Critic scores for one search](docs/images/example-results.svg)

Shortened output:

```
Status: accepted after 1 round(s)

ACCEPTED (5)
1. GBaker/MedQA-USMLE-4-options  score 0.803
   license cc-by-4.0 | language en
2. qiaojin/PubMedQA  score 0.779
   license mit | language en
3. openlifescienceai/medmcqa  score 0.776
   license apache-2.0 | language en

UNVERIFIED (1)
1. FreedomIntelligence/medical-o1-reasoning-SFT  score 0.535
   not confirmed: Language is listed as ['en', 'zh']; cannot confirm the dataset is English-only
```

The full record is in [docs/example_search.json](docs/example_search.json). Results vary a little
between runs because an LLM does the planning and checking.

## Benchmark

![Benchmark scores for AgenticDS and three plain search methods](docs/images/benchmark.svg)

| Method | NDCG@5 | Average time per search |
|---|---|---|
| **AgenticDS** | **0.94** | 8.2 s |
| BM25 | 0.58 | 0.01 s |
| Hybrid (dense and BM25) | 0.57 | 0.02 s |
| Dense | 0.50 | 0.01 s |

AgenticDS beat hybrid search on all 10 queries. It beat BM25 on 9 and tied on 1.

**Read these scores as early evidence, not proof:**

- **The labels were suggested by AI.** They come from dataset names, tags and descriptions. A person
  has approved 4 of the 383 and has not checked the rest. The AI labels and the AI agent may share
  the same mistakes.
- **Those 4 labels favor the agent.** They cover datasets that only the agent found, and were added
  after its run. Before that, its score was 0.89.
- **The test is small:** 10 queries, one agent run each, using GLM-5.3 Flash. Scores can change
  between runs.

Every label and its reason is in [benchmarks/labels.csv](benchmarks/labels.csv). The scores and the
agent's top 5 are in [docs/benchmark_results.json](docs/benchmark_results.json).

## Web app

```
streamlit run app.py
```

![The AgenticDS web app](docs/images/app.png)

- **Agent** checks the best matches against your request. It uses your LLM API.
- **Fast search** is free and needs no API key, but it does not check its results.
- **Show a saved example** and the **Benchmark** page also work without a key.

Only your own computer can open the app. Add a login before you put it online, because anyone who
can open it can spend your LLM credit.

## Setup

You need Python 3.10 or newer and an API key for any OpenAI-compatible LLM.

```
git clone https://github.com/rajagveer63/AgenticDS.git
cd AgenticDS
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your details. Git ignores `.env`, so your key stays on
your computer.

```
AGENTICDS_API_KEY=your-key
AGENTICDS_BASE_URL=https://your-endpoint/v1
AGENTICDS_LLM_MODEL_NAME=your-model
```

The first search also downloads a small embedding model from Hugging Face.

## Commands

| Command | What it does | Needs the LLM |
|---|---|---|
| `python -m agenticds search "..." --top-k 5` | Finds and checks datasets | yes |
| `streamlit run app.py` | Opens the web app | only in Agent mode |
| `python -m agenticds benchmark --k 5` | Compares dense, BM25 and hybrid search | no |
| `python -m agenticds benchmark --k 5 --agent` | Adds AgenticDS to the comparison | yes |
| `python -m agenticds collect` | Replaces the dataset list with fresh metadata | no |
| `python -m agenticds build-index` | Rebuilds the index, needed after `collect` | no |
| `python -m pytest` | Runs the tests | no |

Each search is saved in `outputs/` with every plan and verdict.

## How it works

1. **Planner** turns the request into search queries, hard constraints and entities.
2. **Engineer** picks the search methods and how many results each may return.
3. **Executor** runs them without an LLM:
   - Dense search finds similar meaning (MiniLM embeddings and FAISS).
   - BM25 finds matching keywords.
   - The graph finds datasets by name, author, task, language, license or tag.
   - The rankings are combined with equal weight per method, then language and license filters
     are applied. Missing metadata never removes a dataset.
4. **Critic** marks each candidate:
   - **Accepted:** the metadata supports every hard constraint.
   - **Rejected:** a hard constraint is broken.
   - **Unverified:** the metadata is not enough to decide.

If fewer than 3 datasets are accepted, the Planner tries new queries, for up to 3 rounds. The LLM's
answers must match typed contracts in `agenticds/contracts.py`, or it is asked to correct them.

## Settings

Set these in `.env`. All of them are optional except the API key and URL.

| Setting | Default | Meaning |
|---|---|---|
| `AGENTICDS_API_KEY` | none | LLM API key |
| `AGENTICDS_BASE_URL` | none | LLM API address |
| `AGENTICDS_LLM_MODEL_NAME` | `GLM-5` | LLM model |
| `AGENTICDS_LLM_MAX_TOKENS` | `4096` | Longest LLM answer |
| `AGENTICDS_CANDIDATE_POOL` | `20` | Datasets checked per round; lower means fewer LLM calls |
| `AGENTICDS_MIN_ACCEPTED` | `3` | Stop once this many are accepted |
| `AGENTICDS_AGENT_MAX_ITERATIONS` | `3` | Most search rounds |
| `AGENTICDS_EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Run `build-index` after changing it |

## Project layout

```
app.py            web app
agenticds/
  cli.py          commands
  config.py       settings
  contracts.py    typed objects the agents exchange
  pipeline.py     the search loop
  agents/         planner, engineer, critic, prompts
  llm/            API client with validation and retries
  retrieval/      dense, sparse, graph, fusion, constraints, executor
  evaluation/     metrics and benchmark
benchmarks/       10 labeled queries, and labels.csv with the reason for each label
data/             5,000 dataset records and their FAISS index
docs/             images, the example run, benchmark scores, and the script that draws the images
tests/
```

## Limits

- The benchmark is small and most of its labels have not been checked by a person. See
  [Benchmark](#benchmark).
- The Critic reads metadata only. It does not open the datasets, so check a dataset and its
  license yourself before using it.
- The paper's graph also covers models, papers and collections. This one does not.
- The paper's training experiments are not reproduced here.

## Credits

- Method: Qiaosheng Chen, Kaijia Huang, Fanqi Zhou and Gong Cheng, Nanjing University (arXiv 2610.39608).
- Dataset names, descriptions and tags come from public pages on the
  [Hugging Face Hub](https://huggingface.co/datasets) and belong to their authors.

## License

The code is under the [MIT License](LICENSE). It does not cover the dataset metadata in `data/`.
