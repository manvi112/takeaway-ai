from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect

from app.db import Base

ROOT = Path(__file__).resolve().parent.parent


def alembic_config(db_url: str) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", db_url.replace("%", "%%"))
    return config


def test_migrations_build_the_schema_the_models_describe(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'migrated.db'}"

    command.upgrade(alembic_config(db_url), "head")

    engine = create_engine(db_url)
    assert "jobs" in inspect(engine).get_table_names()
    with engine.connect() as connection:
        differences = compare_metadata(MigrationContext.configure(connection), Base.metadata)
    # If this fails, a model was changed without writing a migration: run
    # `uv run alembic revision --autogenerate -m "describe the change"`.
    assert differences == []


def test_migrations_can_be_undone(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'migrated.db'}"
    config = alembic_config(db_url)

    command.upgrade(config, "head")
    command.downgrade(config, "base")

    assert "jobs" not in inspect(create_engine(db_url)).get_table_names()
