from datetime import date, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    DateTime,
    Engine,
    ForeignKey,
    Text,
    UniqueConstraint,
    delete,
    func,
    select,
)
from sqlalchemy.orm import Mapped, Session, mapped_column

from app.db import Base
from app.domain import Chunk, Document, SearchHit
from app.embeddings.base import EMBEDDING_DIMENSIONS


class DocumentRow(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(primary_key=True)
    meeting_date: Mapped[date]
    transcript: Mapped[str] = mapped_column(Text)
    title: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ChunkRow(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "position", name="uq_chunks_document_position"),
    )

    id: Mapped[str] = mapped_column(primary_key=True)
    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    position: Mapped[int]
    text: Mapped[str] = mapped_column(Text)
    # The chunk's meaning as numbers, for similarity search. Empty until the chunk is embedded.
    # sqlite has no vector type, so tests keep the numbers as JSON; only Postgres can search.
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIMENSIONS).with_variant(JSON, "sqlite"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


def to_row(document: Document) -> DocumentRow:
    return DocumentRow(
        id=document.id,
        meeting_date=document.meeting_date,
        transcript=document.transcript,
        title=document.title,
    )


def to_document(row: DocumentRow) -> Document:
    return Document(
        id=row.id,
        meeting_date=row.meeting_date,
        transcript=row.transcript,
        title=row.title,
        created_at=row.created_at,
    )


class DocumentRepository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def save(self, document: Document) -> None:
        with Session(self._engine) as session:
            session.merge(to_row(document))
            session.commit()

    def get(self, document_id: str) -> Document | None:
        with Session(self._engine) as session:
            row = session.get(DocumentRow, document_id)
            return to_document(row) if row else None


def to_chunk_row(chunk: Chunk) -> ChunkRow:
    return ChunkRow(
        id=chunk.id,
        document_id=chunk.document_id,
        position=chunk.position,
        text=chunk.text,
        embedding=chunk.embedding,
    )


def to_chunk(row: ChunkRow) -> Chunk:
    return Chunk(
        id=row.id,
        document_id=row.document_id,
        position=row.position,
        text=row.text,
        # Postgres hands these back as a numpy array, which Chunk does not accept.
        embedding=list(row.embedding) if row.embedding is not None else None,
    )


class ChunkRepository:
    """The only place that talks to the chunks table."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def replace_for_document(self, document_id: str, chunks: list[Chunk]) -> None:
        """Store these chunks as the document's only chunks.

        Replacing rather than adding means re-indexing the same meeting twice cannot leave
        stale pieces behind from an earlier chunking.
        """
        with Session(self._engine) as session:
            session.execute(delete(ChunkRow).where(ChunkRow.document_id == document_id))
            session.add_all([to_chunk_row(chunk) for chunk in chunks])
            session.commit()

    def list_for_document(self, document_id: str) -> list[Chunk]:
        with Session(self._engine) as session:
            rows = session.scalars(
                select(ChunkRow)
                .where(ChunkRow.document_id == document_id)
                .order_by(ChunkRow.position)
            ).all()
            return [to_chunk(row) for row in rows]

    def search(self, embedding: list[float], *, limit: int = 5) -> list[SearchHit]:
        """The chunks whose meaning is closest to this vector, nearest first."""
        distance = ChunkRow.embedding.cosine_distance(embedding).label("distance")
        with Session(self._engine) as session:
            rows = session.execute(
                select(ChunkRow, DocumentRow.title, DocumentRow.meeting_date, distance)
                .join(DocumentRow, DocumentRow.id == ChunkRow.document_id)
                .order_by(distance)
                .limit(limit)
            ).all()
            return [
                SearchHit(
                    chunk=to_chunk(row.ChunkRow),
                    distance=row.distance,
                    title=row.title,
                    meeting_date=row.meeting_date,
                )
                for row in rows
            ]
