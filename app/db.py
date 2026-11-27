from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings


class Base(DeclarativeBase):
    pass


_engine: Engine | None = None


def configure_engine(db_url: str) -> None:
    """Point the app at a database. Tests use this to get a throwaway one."""
    global _engine
    _engine = create_engine(db_url)


def get_engine() -> Engine:
    if _engine is None:
        configure_engine(get_settings().database_url)
    return _engine


def init_db() -> None:
    """Create the tables if they do not exist yet."""
    import app.repositories.jobs  # noqa: F401  (registers the tables on Base)

    Base.metadata.create_all(get_engine())
