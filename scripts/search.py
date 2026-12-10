"""Ask a question against the stored meetings and print the closest passages.

Usage: uv run python -m scripts.search "what did we decide about the launch?"
"""

import argparse
import textwrap

from app.db import get_engine
from app.embeddings import build_embedding_provider
from app.repositories.documents import ChunkRepository
from app.services.search import SearchService


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the stored meetings.")
    parser.add_argument("question", help="what to look for")
    parser.add_argument("--limit", type=int, default=5, help="how many passages to show")
    args = parser.parse_args()

    service = SearchService(ChunkRepository(get_engine()), build_embedding_provider())
    hits = service.search(args.question, limit=args.limit)

    if not hits:
        print("Nothing found. Have the meetings been indexed yet?")
        return

    for hit in hits:
        where = f"{hit.title or hit.chunk.document_id} ({hit.meeting_date})"
        print(f"\n--- {where}  piece {hit.chunk.position}  distance {hit.distance:.3f}")
        print(textwrap.indent(hit.chunk.text, "    "))


if __name__ == "__main__":
    main()
