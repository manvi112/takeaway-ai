"""Score POST /ask against the questions in data/retrieval/questions.json.

Usage: uv run python -m scripts.evaluate_ask [--limit 5]
"""

import argparse
import json
import textwrap
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from app.config import get_settings
from app.db import get_engine
from app.embeddings import build_embedding_provider
from app.llm import build_provider
from app.repositories.documents import ChunkRepository
from app.reranking import build_reranker
from app.services.ask import AnsweringError, AskService
from app.services.search import SearchService
from scripts.ask_scoring import score_answer
from scripts.evaluate_retrieval import load_questions
from scripts.retrieval_scoring import average

RUNS_DIR = Path("eval_runs")


def build_service(*, rerank: bool = True) -> AskService:
    engine = get_engine()
    reranker = build_reranker() if rerank else None
    search = SearchService(
        ChunkRepository(engine),
        build_embedding_provider(),
        reranker,
        candidates=get_settings().rerank_candidates,
    )
    return AskService(search, build_provider())


def run_question(service: AskService, question: dict, limit: int) -> dict:
    try:
        answer = service.ask(question["question"], limit=limit)
    except AnsweringError as exc:
        return {**_identity(question), "answer": "", "cited": [], "error": str(exc)}

    cited = [citation.document_id for citation in answer.citations]
    positions = [f"{c.document_id}:{c.position}" for c in answer.citations]
    score = score_answer(
        answer.answer,
        cited,
        question["answers_in"],
        trap=question.get("trap"),
        answer_contains=question.get("answer_contains"),
    )
    return {
        **_identity(question),
        "answer": answer.answer,
        "cited": cited,
        "cited_chunks": positions,
        "error": None,
        "cited_correct": score.cited_correct,
        "cited_stale": score.cited_stale,
        "declined": score.declined,
        "key_fact_found": score.key_fact_found,
    }


def _identity(question: dict) -> dict:
    return {"id": question["id"], "kind": question["kind"], "question": question["question"]}


def print_report(results: list[dict]) -> None:
    answerable = [r for r in results if r["kind"] != "unanswerable"]
    unanswerable = [r for r in results if r["kind"] == "unanswerable"]
    checked = [r for r in answerable if r.get("key_fact_found") is not None]

    print(f"\n{'id':<5}{'kind':<18}{'cited':>7}{'fact':>6}  answer")
    for r in results:
        if r["kind"] == "unanswerable":
            cited = "declined" if r.get("declined") else "ANSWERED"
            fact = "-"
        else:
            cited = "yes" if r.get("cited_correct") else "NO"
            found = r.get("key_fact_found")
            fact = "-" if found is None else ("yes" if found else "NO")
        print(f"{r['id']:<5}{r['kind']:<18}{cited:>7}{fact:>6}  {_one_line(r['answer'])}")
        if r.get("cited_stale"):
            print("       cited the out-of-date meeting")
        if r["error"]:
            print(f"       FAILED: {r['error'].splitlines()[0]}")

    cited_rate = average([float(r.get("cited_correct", 0)) for r in answerable])
    print(f"\nAnswerable questions: {len(answerable)}")
    print(f"  Cited a correct meeting: {cited_rate:.0%}")
    print(
        f"  Said the right thing:    {average([float(r['key_fact_found']) for r in checked]):.0%}"
        f"  ({len(checked)} of them have a fact to check)"
    )
    print(f"  Cited the stale meeting: {sum(bool(r.get('cited_stale')) for r in answerable)}")

    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in answerable:
        by_kind[r["kind"]].append(r)
    print("\n  By kind:")
    for kind, group in sorted(by_kind.items()):
        cited = average([float(r.get("cited_correct", 0)) for r in group])
        print(f"    {kind:<18} cited {cited:>4.0%}   ({len(group)} questions)")

    if unanswerable:
        declined = average([float(r.get("declined", False)) for r in unanswerable])
        print(f"\nUnanswerable questions: {len(unanswerable)}")
        print(f"  Declined rather than answered: {declined:.0%}")
        print("  A confident wrong answer costs more trust than an admitted gap, so this")
        print("  number matters more than its three questions suggest.")


def _one_line(text: str) -> str:
    return textwrap.shorten(" ".join(text.split()), width=70, placeholder=" ...") or "(nothing)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score /ask against the question set.")
    parser.add_argument("--limit", type=int, default=5, help="how many passages to answer from")
    parser.add_argument(
        "--no-rerank", action="store_true", help="skip reranking, to compare with the baseline"
    )
    args = parser.parse_args()

    service = build_service(rerank=not args.no_rerank)
    results = []
    for question in load_questions():
        print(f"asking {question['id']}...", flush=True)
        results.append(run_question(service, question, args.limit))

    print_report(results)

    RUNS_DIR.mkdir(exist_ok=True)
    out = RUNS_DIR / f"ask_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved details to {out}")


if __name__ == "__main__":
    main()
