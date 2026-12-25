"""Score search against the questions in data/retrieval/questions.json.

Usage: uv run python -m scripts.evaluate_retrieval [--limit 5]
"""

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from app.config import get_settings
from app.db import get_engine
from app.embeddings import build_embedding_provider
from app.repositories.documents import ChunkRepository
from app.reranking import build_reranker
from app.services.search import SearchService
from scripts.retrieval_scoring import average, distinct_in_order, score_question

QUESTIONS_FILE = Path("data/retrieval/questions.json")
RUNS_DIR = Path("eval_runs")


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))["questions"]


def run_question(service: SearchService, question: dict, limit: int) -> dict:
    hits = service.search(question["question"], limit=limit)
    retrieved = [hit.chunk.document_id for hit in hits]
    best_distance = hits[0].distance if hits else None

    result = {
        "id": question["id"],
        "kind": question["kind"],
        "question": question["question"],
        "retrieved": retrieved,
        "best_distance": best_distance,
    }
    if question["kind"] == "unanswerable":
        return result

    trap = question.get("trap")
    score = score_question(retrieved, question["answers_in"], trap=trap)
    meetings = distinct_in_order(retrieved)
    return result | {
        "trap": trap,
        "trap_rank": meetings.index(trap) + 1 if trap in meetings else None,
        "hit": score.hit,
        "rank": score.rank,
        "reciprocal_rank": score.reciprocal_rank,
        "recall": score.recall,
        "trap_outranked_answer": score.trap_outranked_answer,
    }


def print_report(results: list[dict], limit: int) -> None:
    answerable = [r for r in results if r["kind"] != "unanswerable"]
    unanswerable = [r for r in results if r["kind"] == "unanswerable"]

    print(f"\n{'id':<5}{'kind':<18}{'hit':>5}{'rank':>6}{'recall':>8}{'dist':>7}  question")
    for r in results:
        if r["kind"] == "unanswerable":
            hit, rank, recall = "-", "-", "-"
        else:
            hit = "yes" if r["hit"] else "NO"
            rank = str(r["rank"]) if r["rank"] else "-"
            recall = f"{r['recall']:.2f}"
        distance = f"{r['best_distance']:.3f}" if r["best_distance"] is not None else "-"
        print(
            f"{r['id']:<5}{r['kind']:<18}{hit:>5}{rank:>6}{recall:>8}{distance:>7}  {r['question']}"
        )
        if r.get("trap_outranked_answer"):
            trap = r["trap"]
            where = f"rank {r['trap_rank']}" if r.get("trap_rank") else "retrieved"
            against = f"answer at rank {r['rank']}" if r["rank"] else "answer not found"
            print(f"       stale: {trap} ({where}) beat the {against}")

    print(f"\nAnswerable questions: {len(answerable)}")
    print(f"  Hit rate at {limit}: {average([float(r['hit']) for r in answerable]):.0%}")
    print(f"  MRR:              {average([r['reciprocal_rank'] for r in answerable]):.2f}")
    print(f"  Recall:           {average([r['recall'] for r in answerable]):.2f}")
    print(f"  Stale first:      {sum(r['trap_outranked_answer'] for r in answerable)}")

    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in answerable:
        by_kind[r["kind"]].append(r)
    print("\n  By kind:")
    for kind, group in sorted(by_kind.items()):
        hit_rate = average([float(r["hit"]) for r in group])
        mrr = average([r["reciprocal_rank"] for r in group])
        print(f"    {kind:<18} hit {hit_rate:>4.0%}   MRR {mrr:.2f}   ({len(group)} questions)")

    if unanswerable:
        answerable_distance = average([r["best_distance"] for r in answerable])
        unanswerable_distance = average([r["best_distance"] for r in unanswerable])
        print(f"\nBest distance, answerable:   {answerable_distance:.3f}")
        print(f"Best distance, unanswerable: {unanswerable_distance:.3f}")
        print(f"Gap:                         {unanswerable_distance - answerable_distance:.3f}")
        print("A small gap means no single distance threshold could tell them apart.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score search against the question set.")
    parser.add_argument("--limit", type=int, default=5, help="how many chunks to retrieve")
    parser.add_argument(
        "--no-rerank", action="store_true", help="skip reranking, to compare with the baseline"
    )
    args = parser.parse_args()

    reranker = None if args.no_rerank else build_reranker()
    service = SearchService(
        ChunkRepository(get_engine()),
        build_embedding_provider(),
        reranker,
        candidates=get_settings().rerank_candidates,
    )
    results = [run_question(service, q, args.limit) for q in load_questions()]

    print_report(results, args.limit)

    RUNS_DIR.mkdir(exist_ok=True)
    out = RUNS_DIR / f"retrieval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved details to {out}")


if __name__ == "__main__":
    main()
