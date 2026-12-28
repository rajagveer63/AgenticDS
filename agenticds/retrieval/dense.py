import json
from pathlib import Path

from agenticds.retrieval.records import search_text


class DenseRetriever:
    """Semantic search with sentence embeddings and FAISS."""

    def __init__(self, records: list[dict], model_name: str):
        from sentence_transformers import SentenceTransformer

        self.records = records
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.index = None

    def _encode(self, texts: list[str], progress: bool = False):
        return self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=progress,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

    def build(self) -> None:
        import faiss

        vectors = self._encode([search_text(r) for r in self.records], progress=True)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def save(self, path: Path) -> None:
        import faiss

        faiss.write_index(self.index, str(path))
        self._meta_path(path).write_text(json.dumps({"embedding_model": self.model_name}))

    def load(self, path: Path) -> None:
        import faiss

        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run: python -m agenticds build-index")
        built_with = json.loads(self._meta_path(path).read_text())["embedding_model"]
        if built_with != self.model_name:
            raise ValueError(
                f"Index was built with {built_with}, but {self.model_name} is configured. "
                "Run: python -m agenticds build-index"
            )
        index = faiss.read_index(str(path))
        if index.ntotal != len(self.records):
            raise ValueError("Index and records differ. Run: python -m agenticds build-index")
        self.index = index

    @staticmethod
    def _meta_path(path: Path) -> Path:
        return path.with_name("index_meta.json")

    def search(self, query: str, top_k: int) -> list[dict]:
        scores, indices = self.index.search(self._encode([query]), min(top_k, len(self.records)))
        return [
            {"dataset": self.records[i], "score": float(score)}
            for score, i in zip(scores[0], indices[0])
        ]
