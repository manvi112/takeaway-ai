"""Store the evaluation meetings in the database and make them searchable.

Usage: uv run python -m scripts.index_eval_set

"""

from datetime import date
from pathlib import Path

from app.db import get_engine
from app.domain import Document
from app.embeddings import build_embedding_provider
from app.repositories.documents import ChunkRepository, DocumentRepository
from app.services.indexing import IndexingService

SOURCES = {"eval": Path("data/eval"), "retrieval": Path("data/retrieval")}

DATE_PREFIX = "Meeting Date:"
TITLE_PREFIX = "Meeting:"


def read_header(transcript: str, name: str) -> tuple[date, str]:
    """Both sets start with a 'Meeting Date:' line and usually a 'Meeting:' line."""
    meeting_date = None
    title = None
    for line in transcript.splitlines()[:5]:
        if line.startswith(DATE_PREFIX):
            meeting_date = date.fromisoformat(line.removeprefix(DATE_PREFIX).strip())
        elif line.startswith(TITLE_PREFIX):
            title = line.removeprefix(TITLE_PREFIX).strip()
    if meeting_date is None:
        raise SystemExit(f"{name} has no '{DATE_PREFIX}' line in its first five lines.")
    return meeting_date, title or name


def load_documents() -> list[Document]:
    documents = []
    for prefix, folder in SOURCES.items():
        for path in sorted(folder.glob("*.txt")):
            name = path.stem
            transcript = path.read_text(encoding="utf-8")
            meeting_date, title = read_header(transcript, path.name)
            documents.append(
                Document(
                    id=f"{prefix}:{name}",
                    meeting_date=meeting_date,
                    transcript=transcript,
                    title=title,
                )
            )
    return documents


def main() -> None:
    engine = get_engine()
    documents = DocumentRepository(engine)
    indexing = IndexingService(ChunkRepository(engine), build_embedding_provider())

    loaded = load_documents()
    total = 0
    for document in loaded:
        documents.save(document)
        count = indexing.index(document)
        total += count
        print(f"{document.id:<34} {count:>3} chunks  {document.title}")

    print(f"\n{len(loaded)} meetings, {total} chunks in total.")


if __name__ == "__main__":
    main()
