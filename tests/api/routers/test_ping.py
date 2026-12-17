async def test_health_reports_services(client):
    response = await client.get("/api/v1/health")

    assert response.status_code == 200
    data = response.json()
    assert data["services"]["database"]["status"] == "healthy"
    assert data["services"]["nvidia_nim"]["status"] == "healthy"
    # Modal is only reported as configured, never pinged (a probe would wake the GPU)
    assert "modal" in data["services"]
    assert data["services"]["cache"]["status"] == "unhealthy"  # no Redis in this test
    assert data["status"] == "degraded"  # cache and Modal URL are not set


async def test_health_reports_unhealthy_and_loud_when_postgres_is_down(client):
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    from src import dependencies as deps
    from src.main import app

    database = MagicMock()

    @contextmanager
    def _session():
        raise RuntimeError("connection refused")
        yield  # pragma: no cover

    database.get_session = _session
    app.dependency_overrides[deps.get_database] = lambda: database

    response = await client.get("/api/v1/health")

    data = response.json()
    assert data["services"]["database"]["status"] == "unhealthy"
    assert data["services"]["database"]["message"] == "Database check failed"
    assert "connection refused" not in response.text
    assert data["status"] == "unhealthy"
