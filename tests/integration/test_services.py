"""Stack wiring against a real database (throwaway ParadeDB container, see conftest)."""

from sqlalchemy import text
from src.config import get_settings


def test_settings_loading():
    settings = get_settings()

    assert hasattr(settings, "app_version")
    assert hasattr(settings, "service_name")
    assert hasattr(settings, "environment")


def test_the_database_has_the_search_extensions_and_the_bm25_index(database):
    with database.get_session() as session:
        extensions = {r[0] for r in session.execute(text("select extname from pg_extension"))}
        indexes = {r[0] for r in session.execute(text("select indexname from pg_indexes where tablename='chunks'"))}

    assert {"vector", "pg_search"} <= extensions
    assert {"ix_chunks_bm25", "ix_chunks_embedding"} <= indexes


def test_an_empty_knowledge_base_searches_without_error(repo):
    assert repo.search_bm25("anything", 5) == []
    assert repo.list_sources() == []
