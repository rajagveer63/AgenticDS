"""The search loop: plan, choose tools, retrieve, critique, and replan if needed."""

import logging
import time

from openai import OpenAIError

from agenticds.agents.critic import CriticAgent
from agenticds.agents.engineer import EngineerAgent
from agenticds.agents.planner import PlannerAgent
from agenticds.config import Settings
from agenticds.llm.client import LLMClient, StructuredOutputError
from agenticds.retrieval import records as record_store
from agenticds.retrieval.executor import Executor

logger = logging.getLogger(__name__)

CRITIC_WEIGHT = 0.7


class SearchPipeline:
    def __init__(
        self,
        planner,
        engineer,
        executor,
        critic,
        max_iterations: int = 3,
        candidate_pool: int = 20,
        min_accepted: int = 3,
    ):
        if min(max_iterations, candidate_pool, min_accepted) < 1:
            raise ValueError("max_iterations, candidate_pool and min_accepted must be positive")
        self.planner = planner
        self.engineer = engineer
        self.executor = executor
        self.critic = critic
        self.max_iterations = max_iterations
        self.candidate_pool = candidate_pool
        self.min_accepted = min_accepted

    def run(self, query: str, top_k: int = 10, on_step=lambda step, iteration: None) -> dict:
        """Search until enough datasets are accepted.

        status: "accepted" (enough found), "partial" (some found) or "no_match".
        on_step is called with "plan", "retrieve" or "critique" as each step starts.
        """
        query = query.strip()
        if not query or top_k < 1:
            raise ValueError("Provide a non-empty query and a positive top_k")

        target = min(self.min_accepted, top_k)
        judged: dict[str, dict] = {}  # every evaluated dataset, across all rounds
        searched: set[str] = set()
        history = []
        plan = feedback = None

        for iteration in range(1, self.max_iterations + 1):
            start = time.perf_counter()
            try:
                on_step("plan", iteration)
                new_plan = self.planner.run(query, plan, feedback)
                queries = {q.lower() for q in new_plan.search_queries}
                if queries <= searched:
                    logger.info("The Planner has no new queries")
                    break
                on_step("retrieve", iteration)
                execution = self.engineer.run(new_plan)
                retrieval = self.executor.run(
                    new_plan, execution, limit=self.candidate_pool, exclude=judged.keys()
                )
                on_step("critique", iteration)
                feedback = self.critic.run(query, new_plan, retrieval["candidates"])
            except (StructuredOutputError, OpenAIError):
                if iteration == 1:
                    raise
                logger.exception("Round %s failed; keeping earlier results", iteration)
                break

            plan = new_plan
            searched |= queries
            for item, evaluation in zip(retrieval["candidates"], feedback.evaluations):
                judged[item["dataset"]["id"]] = _result(item, evaluation)
            accepted = _ranked(judged, "accepted")
            history.append(
                {
                    "iteration": iteration,
                    "search_plan": plan.model_dump(),
                    "execution_plan": execution.model_dump(),
                    "retrieval": retrieval["counts"],
                    "critic": feedback.model_dump(),
                    "seconds": round(time.perf_counter() - start, 3),
                }
            )
            logger.info("Round %s: %s accepted so far", iteration, len(accepted))
            if len(accepted) >= target:
                break

        accepted = _ranked(judged, "accepted")
        status = "accepted" if len(accepted) >= target else "partial" if accepted else "no_match"
        return {
            "query": query,
            "status": status,
            "results": accepted[:top_k],
            "unverified": _ranked(judged, "unverified")[:top_k],
            "history": history,
        }


def _result(item: dict, evaluation) -> dict:
    return {
        "dataset": item["dataset"],
        "status": evaluation.status,
        "final_score": CRITIC_WEIGHT * evaluation.score + (1 - CRITIC_WEIGHT) * item["score"],
        "critic_score": evaluation.score,
        "retrieval_score": item["score"],
        "missing_evidence": evaluation.missing_evidence,
        "evidence": item["evidence"],
    }


def _ranked(judged: dict[str, dict], status: str) -> list[dict]:
    return sorted(
        (r for r in judged.values() if r["status"] == status), key=lambda r: -r["final_score"]
    )


def build_executor(settings: Settings) -> Executor:
    from agenticds.retrieval.dense import DenseRetriever
    from agenticds.retrieval.graph import GraphRetriever
    from agenticds.retrieval.sparse import SparseRetriever

    records = record_store.load(settings.records_path)
    dense = DenseRetriever(records, settings.embedding_model)
    dense.load(settings.index_path)
    return Executor(dense, SparseRetriever(records), GraphRetriever(records))


def build_pipeline(settings: Settings, executor: Executor | None = None) -> SearchPipeline:
    llm = LLMClient(settings)  # first, so a missing API key fails before the slow loading
    return SearchPipeline(
        planner=PlannerAgent(llm),
        engineer=EngineerAgent(llm),
        executor=executor or build_executor(settings),
        critic=CriticAgent(llm),
        max_iterations=settings.max_iterations,
        candidate_pool=settings.candidate_pool,
        min_accepted=settings.min_accepted,
    )
