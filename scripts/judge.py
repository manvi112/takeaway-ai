"""An LLM that grades an answer, for the cases a substring match cannot read.

`key_fact_found` searches the answer for a wording you listed in advance. It cannot handle
negation ("refunds were not cut" contains "cut"), and it has nothing to say about a question
with no single fact to look for. A judge reads instead.

It is a model, so it can be wrong. Nothing here is trusted until it has been measured against
the hand-written labels in data/retrieval/human_labels.json.

The prompt lives in prompts/judge_v1.md rather than in this file. It is part of the measuring
instrument, so changing it changes every number it has ever produced, and that should be a
visible, versioned act rather than an edit buried in a module.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.llm import LLMProvider
from app.model_json import describe_errors, strip_code_fences

PROMPT_VERSION = "judge_v1"
PROMPT_PATH = Path("prompts") / f"{PROMPT_VERSION}.md"

MAX_ATTEMPTS = 2


class JudgingError(Exception):
    """The judge did not return a verdict that could be read."""


class Verdict(BaseModel):
    """What the judge must return."""

    model_config = ConfigDict(extra="forbid")

    reasoning: str = Field(min_length=1, description="Two or three sentences. Write this first.")
    verdict: Literal["correct", "incorrect"]


@dataclass
class Judgement:
    """One graded answer."""

    verdict: str
    reasoning: str
    prompt_version: str = PROMPT_VERSION


def load_template(path: Path = PROMPT_PATH) -> str:
    return path.read_text(encoding="utf-8")


def build_prompt(template: str, *, question: str, expected: str, answer: str) -> str:
    """Fill the template. The schema goes in so the model knows the exact shape to return."""
    return template.format(
        schema=json.dumps(Verdict.model_json_schema(), indent=2),
        question=question,
        expected=expected,
        answer=_neutralise(answer),
    )


def _neutralise(answer: str) -> str:
    """Stop an answer from closing the tag it sits inside and addressing the judge directly."""
    return answer.replace("</answer>", "[/answer]")


def parse(response: str) -> Verdict:
    """Read the judge's reply, or say exactly what was wrong with it."""
    text = strip_code_fences(response).strip()
    try:
        return Verdict.model_validate_json(text)
    except ValidationError as error:
        raise JudgingError(describe_errors(error)) from error
    except ValueError as error:
        raise JudgingError(f"not valid JSON: {error}") from error


class Judge:
    """Grades one answer at a time against the question and the expected answer."""

    def __init__(self, llm: LLMProvider, *, template: str | None = None) -> None:
        self._llm = llm
        self._template = template if template is not None else load_template()

    def judge(self, *, question: str, expected: str, answer: str) -> Judgement:
        """Grade one answer. Retries once, the same way extraction does, before giving up."""
        prompt = build_prompt(self._template, question=question, expected=expected, answer=answer)
        problems = ""
        for attempt in range(MAX_ATTEMPTS):
            response = self._llm.generate(prompt if not problems else _retry(prompt, problems))
            try:
                verdict = parse(response)
            except JudgingError as error:
                problems = str(error)
                if attempt == MAX_ATTEMPTS - 1:
                    raise
                continue
            return Judgement(verdict=verdict.verdict, reasoning=verdict.reasoning)
        raise JudgingError("unreachable")


def _retry(prompt: str, problems: str) -> str:
    return (
        f"{prompt}\n\nYour previous response was rejected:\n{problems}\nReturn corrected JSON only."
    )
