"""Alembic environment: tells Alembic which database to migrate and what the models look like."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

import app.repositories.documents  # noqa: F401  (importing it registers the tables on Base)
import app.repositories.jobs  # noqa: F401
from app.config import get_settings
from app.db import Base, normalise_url

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# What "the models say the database should look like". Autogenerate compares this to the real one.
target_metadata = Base.metadata


def get_url() -> str:
    """The database to migrate: an explicit override (tests), otherwise the app's DATABASE_URL."""
    return config.get_main_option("sqlalchemy.url") or normalise_url(get_settings().database_url)


def run_migrations_offline() -> None:
    """Write the SQL to the screen instead of running it (`alembic upgrade head --sql`)."""
    context.configure(
        url=get_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Connect to the database and run the migrations."""
    engine = create_engine(get_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata, compare_type=True)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
