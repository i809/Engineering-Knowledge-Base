"""Real-database fixtures: a throwaway ParadeDB container, migrated with Alembic.

Skipped when Docker is unavailable. The image tag matches compose.yml.
"""

import os
import shutil
import subprocess
import time
import uuid

import pytest

IMAGE = "paradedb/paradedb:0.27.1-pg18"


def _docker_ready() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


@pytest.fixture(scope="session")
def database_url():
    if not _docker_ready():
        pytest.skip("Docker is not available for the real-database tests")

    name = f"kb-itest-{uuid.uuid4().hex[:8]}"
    subprocess.run(
        ["docker", "run", "-d", "--rm", "--name", name, "-e", "POSTGRES_USER=rag_user",
         "-e", "POSTGRES_PASSWORD=rag_password", "-e", "POSTGRES_DB=rag_db", "-p", "127.0.0.1::5432", IMAGE],
        check=True, capture_output=True,
    )
    try:
        port = subprocess.run(
            ["docker", "port", name, "5432/tcp"], check=True, capture_output=True, text=True
        ).stdout.split(":")[-1].strip()
        # TCP check on purpose: the image's temporary init server only answers on the Unix
        # socket, then restarts; connecting over TCP waits for the real server.
        for _ in range(90):
            ready = subprocess.run(
                ["docker", "exec", name, "psql", "-h", "127.0.0.1", "-U", "rag_user", "-d", "rag_db", "-Atc", "select 1"],
                capture_output=True,
            )
            if ready.returncode == 0:
                break
            time.sleep(1)
        else:
            pytest.fail("ParadeDB test container did not become ready")

        url = f"postgresql+psycopg2://rag_user:rag_password@127.0.0.1:{port}/rag_db"
        previous = os.environ.get("POSTGRES_DATABASE_URL")
        os.environ["POSTGRES_DATABASE_URL"] = url
        try:
            from alembic import command
            from alembic.config import Config

            command.upgrade(Config("alembic.ini"), "head")
        finally:
            if previous is None:
                os.environ.pop("POSTGRES_DATABASE_URL", None)
            else:
                os.environ["POSTGRES_DATABASE_URL"] = previous
        yield url
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


@pytest.fixture(scope="session")
def database(database_url):
    from src.db.interfaces.postgresql import PostgreSQLDatabase
    from src.schemas.database.config import PostgreSQLSettings

    db = PostgreSQLDatabase(
        PostgreSQLSettings(database_url=database_url, echo_sql=False, pool_size=5, max_overflow=2)
    )
    db.startup()
    yield db
    db.teardown()


@pytest.fixture
def repo(database):
    """Repository on a clean schema for every test."""
    from sqlalchemy import text
    from src.repositories.knowledge import KnowledgeRepository

    with database.get_session() as session:
        session.execute(text("TRUNCATE sources, feedback CASCADE"))
        session.commit()
    return KnowledgeRepository(database.get_session)
