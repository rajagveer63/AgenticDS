import json

from agenticds.agents import prompts
from agenticds.contracts import CriticFeedback, SearchPlan


class PlannerAgent:
    def __init__(self, llm):
        self.llm = llm

    def run(
        self,
        query: str,
        previous_plan: SearchPlan | None = None,
        feedback: CriticFeedback | None = None,
    ) -> SearchPlan:
        context = {"original_query": query}
        system_prompt = prompts.PLANNER
        if previous_plan and feedback:
            context["previous_plan"] = previous_plan.model_dump()
            context["critic_feedback"] = feedback.model_dump()
            system_prompt += prompts.PLANNER_REVISION
        return self.llm.generate_structured(
            json.dumps(context, ensure_ascii=False), system_prompt, SearchPlan
        )
