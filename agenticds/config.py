"""All settings live here. Override them in .env or with environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")  # real environment variables take priority


def _env(name: str, default: str):
    return field(default_factory=lambda: os.getenv(f"AGENTICDS_{name}", default))


def _env_int(name: str, default: int):
    return field(default_factory=lambda: int(os.getenv(f"AGENTICDS_{name}", default)))


@dataclass(frozen=True)
class Settings:
    # LLM (any OpenAI-compatible API)
    api_key: str = field(default_factory=lambda: os.getenv("AGENTICDS_API_KEY", ""), repr=False)
    base_url: str = _env("BASE_URL", "")
    llm_model: str = _env("LLM_MODEL_NAME", "GLM-5")
    llm_max_tokens: int = _env_int("LLM_MAX_TOKENS", 4096)
    llm_temperature: float = 0.2

    # Must match the model that built data/faiss.index. After changing it, run `build-index`.
    embedding_model: str = _env(
        "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # Search loop
    max_iterations: int = _env_int("AGENT_MAX_ITERATIONS", 3)
    candidate_pool: int = _env_int("CANDIDATE_POOL", 20)  # sent to the Critic each round
    min_accepted: int = _env_int("MIN_ACCEPTED", 3)  # stop searching once this many pass

    # Paths
    data_dir: Path = PROJECT_DIR / "data"
    output_dir: Path = PROJECT_DIR / "outputs"
    benchmark_dir: Path = PROJECT_DIR / "benchmarks"

    @property
    def records_path(self) -> Path:
        return self.data_dir / "datasets.jsonl"

    @property
    def index_path(self) -> Path:
        return self.data_dir / "faiss.index"
