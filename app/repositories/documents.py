from datetime import date, datetime

from sqlalchemy import DateTime, Engine, ForeignKey, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, Session, mapped_column

from app.db import Base
from app.domain import Document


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
