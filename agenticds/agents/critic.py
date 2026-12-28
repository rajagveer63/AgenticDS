import json
import logging
from concurrent.futures import ThreadPoolExecutor

from agenticds.agents import prompts
from agenticds.contracts import CriticFeedback, DatasetEvaluation, SearchPlan

logger = logging.getLogger(__name__)

EVIDENCE_FIELDS = ("language", "license", "task", "size_category", "downloads")


class CriticAgent:
    def __init__(self, llm, batch_size: int = 5):
        self.llm = llm
        self.batch_size = batch_size

    def run(self, query: str, plan: SearchPlan, candidates: list[dict]) -> CriticFeedback:
        """Evaluate candidates in batches, in parallel, keeping their order."""
        if not candidates:
            return CriticFeedback(
                evaluations=[], feedback="No new candidates found. Use different search queries."
            )
        batches = [
            candidates[i : i + self.batch_size]
            for i in range(0, len(candidates), self.batch_size)
        ]
        with ThreadPoolExecutor(max_workers=4) as pool:
            reviews = list(pool.map(lambda batch: self._review(query, plan, batch), batches))
        return CriticFeedback(
            evaluations=[e for review in reviews for e in review.evaluations],
            feedback="\n".join(review.feedback for review in reviews),
        )

    def _review(self, query, plan, batch) -> CriticFeedback:
        prompt = json.dumps(
            {
                "original_query": query,
                "search_plan": plan.model_dump(),
                "candidates": [self._evidence(item) for item in batch],
            },
            ensure_ascii=False,
        )
        review = self.llm.generate_structured(prompt, prompts.CRITIC, CriticFeedback)
        return self._match_to_batch(review, batch)

    @staticmethod
    def _evidence(item: dict) -> dict:
        dataset = item["dataset"]
        return {
            "dataset_id": dataset["id"],
            "description": dataset["description"][:600],
            **{name: dataset[name] for name in EVIDENCE_FIELDS},
            "found_by": [e["source"] for e in item["evidence"]][:4],
        }

    @staticmethod
    def _match_to_batch(review: CriticFeedback, batch: list[dict]) -> CriticFeedback:
        """One evaluation per candidate: drop unknown ids, mark skipped ones unverified."""
        by_id = {}
        for evaluation in review.evaluations:
            by_id.setdefault(evaluation.dataset_id, evaluation)
        ids = [item["dataset"]["id"] for item in batch]
        if set(by_id) != set(ids):
            logger.warning("Critic returned missing or unknown dataset ids")
        evaluations = [
            by_id.get(dataset_id)
            or DatasetEvaluation(
                dataset_id=dataset_id,
                score=0.0,
                status="unverified",
                missing_evidence=["The Critic returned no evaluation"],
            )
            for dataset_id in ids
        ]
        return CriticFeedback(evaluations=evaluations, feedback=review.feedback)
