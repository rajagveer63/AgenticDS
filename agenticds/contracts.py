"""Typed objects passed between the agents. LLM output must validate against these."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

Text = Annotated[str, Field(min_length=1)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class SearchPlan(Contract):
    domain: Text | None = None
    task: Text | None = None
    language: Text | None = None
    training_stage: Text | None = None
    licenses: list[Text] = Field(default_factory=list)
    hard_constraints: list[Text] = Field(default_factory=list)
    soft_preferences: list[Text] = Field(default_factory=list)
    search_queries: list[Text] = Field(min_length=1, max_length=5)
    entities: list[Text] = Field(default_factory=list)


class ExecutionPlan(Contract):
    dense_search: bool
    bm25_search: bool
    graph_search: bool
    dense_top_k: int = Field(ge=1, le=100)
    bm25_top_k: int = Field(ge=1, le=100)
    graph_depth: int = Field(ge=0, le=2)
    fusion_method: Literal["RRF"]

    @model_validator(mode="after")
    def _check(self):
        if not (self.dense_search or self.bm25_search or self.graph_search):
            raise ValueError("At least one retrieval method is required")
        if self.graph_search != (self.graph_depth > 0):
            raise ValueError("graph_depth must be 1 or 2 with graph_search, otherwise 0")
        return self


class DatasetEvaluation(Contract):
    dataset_id: Text
    score: float = Field(ge=0, le=1)
    status: Literal["accepted", "rejected", "unverified"]
    violations: list[Text] = Field(default_factory=list)
    missing_evidence: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self):
        if self.status == "accepted" and (self.violations or self.missing_evidence):
            raise ValueError("Accepted datasets must have no unresolved issues")
        return self


class CriticFeedback(Contract):
    evaluations: list[DatasetEvaluation]
    feedback: str

    # Derived in code, so the LLM cannot contradict its own evaluations.
    @computed_field
    @property
    def accepted_count(self) -> int:
        return sum(e.status == "accepted" for e in self.evaluations)
