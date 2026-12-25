"""Ask a question against the stored meetings and print the closest passages.

Usage: uv run python -m scripts.search "what did we decide about the launch?"
"""

import argparse
import textwrap

from app.config import get_settings
from app.db import get_engine
from app.embeddings import build_embedding_provider
from app.repositories.documents import ChunkRepository
from app.reranking import build_reranker
from app.services.search import SearchService


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the stored meetings.")
    parser.add_argument("question", help="what to look for")
    parser.add_argument("--limit", type=int, default=5, help="how many passages to show")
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
    hits = service.search(args.question, limit=args.limit)

    if not hits:
        print("Nothing found. Have the meetings been indexed yet?")
        return

    for position, hit in enumerate(hits, start=1):
        where = f"{hit.title or hit.chunk.document_id} ({hit.meeting_date})"
        # The distance is still the vector distance. Once reranking is on it no longer
        # decides the order, so it will not run smallest to largest.
        print(
            f"\n--- #{position}  {where}  piece {hit.chunk.position}  distance {hit.distance:.3f}"
        )
        print(textwrap.indent(hit.chunk.text, "    "))


if __name__ == "__main__":
    main()
