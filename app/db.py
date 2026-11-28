from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings


class Base(DeclarativeBase):
    pass


_engine: Engine | None = None


def normalise_url(db_url: str) -> str:
    """Make a Postgres URL from Neon (postgresql://...) use the psycopg 3 driver.

    URLs that already name a driver (postgresql+psycopg://, sqlite://) are left unchanged.
    """
    for plain in ("postgresql://", "postgres://"):
        if db_url.startswith(plain):
            return "postgresql+psycopg://" + db_url[len(plain) :]
    return db_url


def configure_engine(db_url: str) -> None:
    """Point the app at a database. Tests use this to get a throwaway one."""
    global _engine
    # pool_pre_ping: Neon pauses idle databases and drops their connections, so test each
    # connection before use and quietly replace a dead one instead of failing the request.
    _engine = create_engine(normalise_url(db_url), pool_pre_ping=True)


def get_engine() -> Engine:
    if _engine is None:
        configure_engine(get_settings().database_url)
    return _engine
