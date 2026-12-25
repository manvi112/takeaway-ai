"""Run search over the Langfuse question set and record how well it did."""

import argparse
from datetime import datetime

from langfuse import Evaluation

from app import observability
from app.config import get_settings
from app.db import get_engine
from app.embeddings import build_embedding_provider
from app.repositories.documents import ChunkRepository
from app.reranking import build_reranker
from app.services.search import SearchService
from scripts.retrieval_scoring import distinct_in_order, score_question
from scripts.upload_retrieval_dataset import DATASET_NAME


def make_task(service: SearchService, limit: int):
    """The thing being measured: a question in, the meetings search found out."""

    def task(*, item, **kwargs) -> dict:
        hits = service.search(item.input["question"], limit=limit)
        return {
            # Which meeting each chunk came from, in rank order. The chunk text is not part
            # of the measurement: what matters is whether the right meeting was found.
            "retrieved": [hit.chunk.document_id for hit in hits],
            "meetings": distinct_in_order([hit.chunk.document_id for hit in hits]),
            "best_distance": hits[0].distance if hits else None,
        }

    return task


def _score(output: dict, expected_output: dict):
    return score_question(
        output["retrieved"], expected_output["answers_in"], trap=expected_output.get("trap")
    )


def retrieval_hit(*, output, expected_output, **kwargs) -> Evaluation:
    """1 if a meeting holding the answer came back at all."""
    score = _score(output, expected_output)
    found = ", ".join(output["meetings"][:3]) or "nothing"
    return Evaluation(name="retrieval_hit", value=float(score.hit), comment=f"top: {found}")


def reciprocal_rank(*, output, expected_output, **kwargs) -> Evaluation:
    """1/rank of the first correct meeting. Averaged over questions this is MRR."""
    score = _score(output, expected_output)
    where = f"rank {score.rank}" if score.rank else "not found"
    return Evaluation(name="reciprocal_rank", value=score.reciprocal_rank, comment=where)


def recall(*, output, expected_output, **kwargs) -> Evaluation:
    """Of the meetings that should have been found, the share that were."""
    score = _score(output, expected_output)
    return Evaluation(
        name="recall",
        value=score.recall,
        comment=f"needed {len(expected_output['answers_in'])} meeting(s)",
    )


def stale_outranked_answer(*, output, expected_output, **kwargs) -> Evaluation:
    """1 when the out-of-date meeting was ranked above the right one. Lower is better."""
    score = _score(output, expected_output)
    trap = expected_output.get("trap")
    comment = "no trap for this question" if not trap else trap
    return Evaluation(
        name="stale_outranked_answer", value=float(score.trap_outranked_answer), comment=comment
    )


def best_distance(*, output, **kwargs) -> Evaluation:
    """How close the nearest chunk was. Lower is nearer in meaning."""
    distance = output["best_distance"]
    return Evaluation(name="best_distance", value=distance if distance is not None else 1.0)


EVALUATORS = [retrieval_hit, reciprocal_rank, recall, stale_outranked_answer, best_distance]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a retrieval experiment on the question set.")
    parser.add_argument("--run-name", help='a label for this run, e.g. "baseline"')
    parser.add_argument("--limit", type=int, default=5, help="how many chunks to retrieve")
    parser.add_argument(
        "--no-rerank", action="store_true", help="skip reranking, to compare with the baseline"
    )
    args = parser.parse_args()

    client = observability.require_client()
    dataset = client.get_dataset(DATASET_NAME)
    reranker = None if args.no_rerank else build_reranker()
    service = SearchService(
        ChunkRepository(get_engine()),
        build_embedding_provider(),
        reranker,
        candidates=get_settings().rerank_candidates,
    )

    result = dataset.run_experiment(
        name="takeaway-retrieval",
        run_name=args.run_name or f"run {datetime.now():%Y-%m-%d %H:%M}",
        description=(
            f"Search over the indexed meetings, top {args.limit},"
            f" {'without' if args.no_rerank else 'with'} reranking."
        ),
        task=make_task(service, args.limit),
        evaluators=EVALUATORS,
    )
    print(result.format())
    observability.flush()


if __name__ == "__main__":
    main()
