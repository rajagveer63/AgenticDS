import json
import logging
import re
from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from agenticds.config import Settings

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger(__name__)

SCHEMA_RULES = """

Return one JSON object that matches this JSON Schema. No markdown, no explanations.
{schema}
"""

REPAIR_PROMPT = """
Original request:
{prompt}

Previous invalid output:
{response}

Validation errors:
{errors}

Correct the output. Preserve the original requirements. Return valid JSON only.
"""


class StructuredOutputError(Exception):
    """The LLM did not produce valid output within the allowed attempts."""


def strip_code_fence(text: str) -> str:
    match = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, re.DOTALL)
    return match.group(1) if match else text


class LLMClient:
    def __init__(self, settings: Settings):
        if not settings.api_key or not settings.base_url:
            raise ValueError("Set AGENTICDS_API_KEY and AGENTICDS_BASE_URL in the .env file")
        self.settings = settings
        self.client = OpenAI(
            api_key=settings.api_key, base_url=settings.base_url, timeout=60.0, max_retries=2
        )

    def generate(self, prompt: str, system_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.settings.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
        )
        choice = response.choices[0]
        if choice.finish_reason == "length":
            logger.warning("LLM output was cut off; raise AGENTICDS_LLM_MAX_TOKENS")
        return choice.message.content or ""

    def generate_structured(
        self, prompt: str, system_prompt: str, response_model: type[T], max_attempts: int = 3
    ) -> T:
        name = response_model.__name__
        system_prompt += SCHEMA_RULES.format(schema=json.dumps(response_model.model_json_schema()))
        current_prompt = prompt
        for attempt in range(1, max_attempts + 1):
            response = self.generate(current_prompt, system_prompt)
            try:
                return response_model.model_validate_json(strip_code_fence(response))
            except ValidationError as error:
                logger.warning("%s: invalid output on attempt %s", name, attempt)
                errors = error.errors(include_input=False, include_url=False, include_context=False)
                current_prompt = REPAIR_PROMPT.format(
                    prompt=prompt, response=response, errors=json.dumps(errors)
                )
        raise StructuredOutputError(f"No valid {name} after {max_attempts} attempts")
