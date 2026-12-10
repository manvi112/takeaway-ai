import logging

from pydantic import ValidationError

from app.domain import Answer, Citation, SearchHit
from app.llm import LLMProvider
from app.model_json import describe_errors, strip_code_fences
from app.observability import span
from app.retrieval.prompts import ModelAnswer, build_answer_prompt, build_answer_retry_prompt
from app.services.search import DEFAULT_LIMIT, SearchService

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 2
NOTHING_INDEXED = "There are no meetings to search yet."


class AnsweringError(Exception):
    """The model never produced a usable answer within the allowed attempts."""


class _InvalidAnswer(Exception):
    """One attempt failed. The message is fed back to the model on the next attempt."""


def _parse(response: str, passage_count: int) -> ModelAnswer:
    try:
        answer = ModelAnswer.model_validate_json(strip_code_fences(response))
    except ValidationError as error:
        raise _InvalidAnswer(describe_errors(error)) from error

    # The model may only cite passages it was actually given. Anything else is invented.
    invented = [number for number in answer.sources if not 1 <= number <= passage_count]
    if invented:
        raise _InvalidAnswer(
            f"These passage numbers do not exist: {invented}. Only 1 to {passage_count} were given."
        )
    return answer


class AskService:
    """Answers a question about past meetings from the passages that best match it."""

    def __init__(self, search: SearchService, llm: LLMProvider) -> None:
        self._search = search
        self._llm = llm

    def ask(self, question: str, *, limit: int = DEFAULT_LIMIT) -> Answer:
        """Find the closest passages and have the model answer from them, with citations."""
        with span("ask", metadata={"limit": limit}) as obs:
            hits = self._search.search(question, limit=limit)
            if not hits:
                return Answer(question=question, answer=NOTHING_INDEXED, citations=[])

            answer = self._answer(question, hits)
            obs.update(output={"citations": len(answer.citations)})
            return answer

    def _answer(self, question: str, hits: list[SearchHit]) -> Answer:
        """Ask the model, rejecting replies that are malformed or cite passages it never saw.

        No threshold is applied to how close the passages are.
        """
        original_prompt = build_answer_prompt(question, hits)
        prompt = original_prompt
        problem = ""

        for attempt in range(1, MAX_ATTEMPTS + 1):
            response = self._llm.generate(prompt)
            try:
                model_answer = _parse(response, len(hits))
            except _InvalidAnswer as invalid:
                problem = str(invalid)
                logger.warning("Answer attempt %d/%d rejected: %s", attempt, MAX_ATTEMPTS, problem)
                prompt = build_answer_retry_prompt(original_prompt, response, problem)
                continue
            return Answer(
                question=question,
                answer=model_answer.answer,
                citations=[_citation(hits[number - 1]) for number in model_answer.sources],
            )

        raise AnsweringError(
            f"No valid answer after {MAX_ATTEMPTS} attempts. Last problem:\n{problem}"
        )


def _citation(hit: SearchHit) -> Citation:
    return Citation(
        document_id=hit.chunk.document_id,
        position=hit.chunk.position,
        text=hit.chunk.text,
        meeting_date=hit.meeting_date,
        title=hit.title,
    )
