from agenticds.agents import prompts
from agenticds.contracts import ExecutionPlan, SearchPlan


class EngineerAgent:
    def __init__(self, llm):
        self.llm = llm

    def run(self, plan: SearchPlan) -> ExecutionPlan:
        return self.llm.generate_structured(
            plan.model_dump_json(), prompts.ENGINEER, ExecutionPlan
        )
