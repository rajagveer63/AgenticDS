import argparse
import json
import logging
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from agenticds.config import Settings


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agenticds", description="Agentic dataset search")
    commands = parser.add_subparsers(dest="command", required=True)

    search = commands.add_parser("search", help="find datasets for a request (uses the LLM API)")
    search.add_argument("query")
    search.add_argument("--top-k", type=positive_int, default=5)
    search.add_argument("--max-iterations", type=positive_int, default=settings.max_iterations)

    benchmark = commands.add_parser("benchmark", help="compare methods on labeled queries")
    benchmark.add_argument("--k", type=positive_int, default=5)
    benchmark.add_argument("--agent", action="store_true", help="include AgenticDS (LLM API)")

    collect = commands.add_parser("collect", help="download fresh metadata from Hugging Face")
    collect.add_argument("--limit", type=positive_int, default=5000)

    commands.add_parser("build-index", help="rebuild the FAISS index")
    return parser


def print_results(result: dict) -> None:
    print(f"\nQuery:  {result['query']}")
    print(f"Status: {result['status']} after {len(result['history'])} round(s)")
    for title, items in (("ACCEPTED", result["results"]), ("UNVERIFIED", result["unverified"])):
        print(f"\n{title} ({len(items)})")
        for rank, item in enumerate(items, start=1):
            dataset = item["dataset"]
            print(f"{rank}. {dataset['id']}  score {item['final_score']:.3f}")
            print(f"   license {', '.join(dataset['license']) or 'unknown'}"
                  f" | language {', '.join(dataset['language'][:5]) or 'unknown'}")
            if item["missing_evidence"]:
                print(f"   not confirmed: {'; '.join(item['missing_evidence'])}")
            print(f"   https://huggingface.co/datasets/{dataset['id']}")


def save_result(result: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"search_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("agenticds").setLevel(logging.INFO)
    settings = Settings()
    parser = build_parser(settings)
    args = parser.parse_args(argv)
    if args.command == "search" and not args.query.strip():
        parser.error("the query cannot be empty")

    # Heavy libraries are imported only by the commands that need them.
    if args.command == "search":
        from agenticds.pipeline import build_pipeline

        pipeline = build_pipeline(replace(settings, max_iterations=args.max_iterations))
        result = pipeline.run(args.query, args.top_k)
        print_results(result)
        print(f"\nSaved: {save_result(result, settings.output_dir)}")

    elif args.command == "benchmark":
        from agenticds.evaluation import benchmark
        from agenticds.pipeline import build_executor, build_pipeline

        executor = build_executor(settings)
        pipeline = build_pipeline(settings, executor) if args.agent else None
        queries = benchmark.load_queries(settings.benchmark_dir)
        rows = benchmark.run(executor, queries, args.k, pipeline)
        print(f"\nAverage over {len(queries)} query/queries")
        print(benchmark.summarize(rows).to_string())

    elif args.command == "collect":
        from agenticds.retrieval import records

        found = records.collect(args.limit)
        records.save(found, settings.records_path)
        print(f"Saved {len(found)} datasets. Next, run: python -m agenticds build-index")

    elif args.command == "build-index":
        from agenticds.retrieval import records
        from agenticds.retrieval.dense import DenseRetriever

        dense = DenseRetriever(records.load(settings.records_path), settings.embedding_model)
        dense.build()
        dense.save(settings.index_path)
        print(f"Saved {settings.index_path}")
