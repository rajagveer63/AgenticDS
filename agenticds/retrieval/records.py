"""Collecting, storing and loading dataset metadata."""

import json
from pathlib import Path


def _tag_values(tags: list[str], prefix: str) -> list[str]:
    return [tag.split(":", 1)[1] for tag in tags if tag.startswith(prefix + ":")]


def collect(limit: int = 5000) -> list[dict]:
    """Fetch metadata of the most downloaded datasets from Hugging Face."""
    from huggingface_hub import HfApi

    datasets = HfApi().list_datasets(
        limit=limit,
        sort="downloads",
        expand=["description", "tags", "downloads", "likes", "author"],
    )
    records = []
    for ds in datasets:
        tags = ds.tags or []
        records.append(
            {
                "id": ds.id,
                "author": ds.author,
                "description": (ds.description or "")[:2000],
                "downloads": ds.downloads or 0,
                "likes": ds.likes or 0,
                "tags": tags,
                "language": _tag_values(tags, "language"),
                "license": _tag_values(tags, "license"),
                "task": _tag_values(tags, "task_categories"),
                "size_category": _tag_values(tags, "size_categories"),
            }
        )
    return records


def save(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m agenticds collect")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def search_text(record: dict) -> str:
    """Text that gets indexed. Changing this format requires `build-index`."""
    return f"""
    Dataset: {record['id']}
    Description: {record['description']}
    Task: {', '.join(record['task'])}
    Language: {', '.join(record['language'])}
    Tags: {', '.join(record['tags'])}
    """
