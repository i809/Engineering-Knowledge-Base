import pytest
from src.config import AuthSettings, Settings


def test_settings_initialization():
    """Test settings can be initialized."""
    settings = Settings()

    assert settings.app_version == "0.1.0"
    assert settings.debug is True
    assert settings.environment == "development"
    assert settings.service_name == "rag-api"


def test_settings_postgres_defaults():
    """Test PostgreSQL default configuration."""
    settings = Settings()

    assert "postgresql://" in settings.postgres_database_url
    assert settings.postgres_echo_sql is False
    assert settings.postgres_pool_size == 20
    assert settings.postgres_max_overflow == 0


def test_models_run_on_modal_with_matching_dimensions():
    """Embedding model, vector column and search settings must agree, or inserts fail."""
    settings = Settings()

    assert settings.embeddings.model_name == "Qwen/Qwen3-Embedding-4B"
    assert settings.embeddings.embedding_dimension == 1024
    assert settings.vector_search.embedding_dimension == settings.embeddings.embedding_dimension
    assert settings.reranker.model_name == "Qwen/Qwen3-Reranker-4B"


def test_the_reranker_sees_twenty_candidates():
    """Measured 2026-12-09: 20 candidates halves query time (6.9 s vs 12.2 s median) and keeps the
    same top result in 7 of 8 queries; revisit with the Phase 8 evaluation set."""
    assert Settings().vector_search.rrf_candidates == 20


def test_searches_wait_out_a_cold_start_before_giving_up():
    """One timeout for everything: long enough for a cold container (about 30 s with weights cached)."""
    modal = Settings().modal

    assert modal.timeout_seconds >= 120
    assert not hasattr(modal, "query_timeout_seconds")  # no shorter limit for searches
    assert modal.cooldown_seconds > 0


def test_nim_answer_timeout_defaults_to_five_minutes():
    """R014 took 107 s and passes with a 300 s budget; 120 s timed out."""
    assert Settings().nvidia_nim.timeout_seconds == 300


def test_rerank_cap_is_opt_in_and_bounded(monkeypatch):
    assert Settings().reranker.max_length is None

    monkeypatch.setenv("RERANKER__MAX_LENGTH", "512")
    assert Settings().reranker.max_length == 512

    monkeypatch.setenv("RERANKER__MAX_LENGTH", "1025")
    with pytest.raises(ValueError, match="128 and 1024"):
        Settings()


def test_langfuse_reads_sdk_style_names(monkeypatch):
    """Config and .env.example use the same single-underscore names as the Langfuse SDK."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_HOST", "http://langfuse.example:3000")

    langfuse = Settings().langfuse

    assert (langfuse.public_key, langfuse.secret_key) == ("pk-test", "sk-test")
    assert langfuse.host == "http://langfuse.example:3000"


def test_env_example_documents_every_langfuse_setting():
    """Every app-level Langfuse setting in config has an entry in .env.example.

    The .env.example also holds variables for the Langfuse server containers
    (NEXTAUTH_SECRET, SALT, ...), so only the app's own fields are required.
    """
    from pathlib import Path

    from src.config import LangfuseSettings

    documented = {
        line.split("=")[0]
        for line in Path(".env.example").read_text().splitlines()
        if line.startswith("LANGFUSE_") and "=" in line
    }
    expected = {f"LANGFUSE_{name.upper()}" for name in LangfuseSettings.model_fields}

    assert expected <= documented


def test_production_accepts_hardened_settings():
    """A production configuration with real secrets and safe flags is accepted."""
    settings = Settings(
        environment="production",
        debug=False,
        postgres_database_url="postgresql+psycopg2://kb_user:strong-db-password@postgres:5432/rag_db",
        auth=AuthSettings(reader_key="r" * 32, admin_key="a" * 32),
        airflow_admin_username="airflow_ops",
        airflow_admin_password="strong-airflow-password",
    )

    assert settings.environment == "production"


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"debug": True}, "DEBUG must be false"),
        (
            {"postgres_database_url": "postgresql://rag_user:rag_password@localhost:5432/rag_db"},
            "POSTGRES_DATABASE_URL",
        ),
        ({"auth": AuthSettings(reader_key="r" * 32, admin_key="")}, "AUTH__READER_KEY"),
        (
            {"auth": AuthSettings(reader_key="r" * 32, admin_key="a" * 31)},
            "at least 32 characters",
        ),
        (
            {"auth": AuthSettings(reader_key="same-key" * 4, admin_key="same-key" * 4)},
            "must be distinct",
        ),
        ({"airflow_admin_username": ""}, "AIRFLOW_ADMIN_USERNAME"),
        ({"airflow_admin_username": "admin"}, "AIRFLOW_ADMIN_USERNAME"),
        ({"airflow_admin_password": ""}, "AIRFLOW_ADMIN_PASSWORD"),
        ({"airflow_admin_password": "admin"}, "AIRFLOW_ADMIN_PASSWORD"),
    ],
)
def test_production_rejects_unsafe_settings(overrides, match):
    values = {
        "environment": "production",
        "debug": False,
        "postgres_database_url": "postgresql+psycopg2://kb_user:strong-db-password@postgres:5432/rag_db",
        "auth": AuthSettings(reader_key="r" * 32, admin_key="a" * 32),
        "airflow_admin_username": "airflow_ops",
        "airflow_admin_password": "strong-airflow-password",
    }
    values.update(overrides)

    with pytest.raises(ValueError, match=match):
        Settings(**values)


def test_staging_also_requires_hardened_settings():
    with pytest.raises(ValueError, match="Unsafe configuration for staging"):
        Settings(environment="staging")


def test_development_keeps_local_defaults(monkeypatch):
    monkeypatch.setenv("AIRFLOW_ADMIN_USERNAME", "")
    monkeypatch.setenv("AIRFLOW_ADMIN_PASSWORD", "")
    settings = Settings(
        environment="development",
        debug=True,
        auth=AuthSettings(reader_key="", admin_key=""),
    )

    assert settings.airflow_admin_username == ""


def test_example_documents_hardened_airflow_defaults():
    from pathlib import Path

    example = Path(".env.example").read_text()

    assert "AIRFLOW__WEBSERVER__EXPOSE_CONFIG=false" in example
    assert "AIRFLOW_ADMIN_USERNAME=" in example
    assert "AIRFLOW_ADMIN_PASSWORD=" in example


def test_modal_backpressure_and_agentic_budget_defaults_are_bounded():
    settings = Settings()

    assert settings.modal.max_concurrent_requests == 2
    assert settings.modal.queue_timeout_seconds == 5.0
    assert settings.agentic.timeout_seconds == 300.0


def test_agentic_budget_and_modal_admission_are_configurable(monkeypatch):
    monkeypatch.setenv("AGENTIC__TIMEOUT_SECONDS", "45")
    monkeypatch.setenv("MODAL__MAX_CONCURRENT_REQUESTS", "1")
    monkeypatch.setenv("MODAL__QUEUE_TIMEOUT_SECONDS", "0.5")

    settings = Settings()

    assert settings.agentic.timeout_seconds == 45.0
    assert settings.modal.max_concurrent_requests == 1
    assert settings.modal.queue_timeout_seconds == 0.5


def test_agentic_and_modal_admission_are_documented_in_env_example():
    from pathlib import Path

    example = Path(".env.example").read_text()

    assert "AGENTIC__TIMEOUT_SECONDS=" in example
    assert "MODAL__MAX_CONCURRENT_REQUESTS=" in example
    assert "MODAL__QUEUE_TIMEOUT_SECONDS=" in example


def test_compose_does_not_force_langfuse_debug_and_entrypoint_cleans_legacy_admin():
    from pathlib import Path

    compose = Path("compose.yml").read_text()
    entrypoint = Path("airflow/entrypoint.sh").read_text()

    assert "LANGFUSE_DEBUG=true" not in compose
    assert "airflow users delete --username admin" in entrypoint
    assert "airflow users reset-password" in entrypoint


@pytest.mark.parametrize("overrides, match", [
    ({"agentic": {"timeout_seconds": 0}}, "timeout_seconds"),
    ({"modal": {"max_concurrent_requests": 0}}, "max_concurrent_requests"),
    ({"modal": {"queue_timeout_seconds": -1}}, "queue_timeout_seconds"),
])
def test_budget_and_admission_reject_invalid_values(overrides, match):
    with pytest.raises(ValueError, match=match):
        Settings(**overrides)


def test_langfuse_values_load_from_the_documented_names(monkeypatch):
    """Loading the .env.example-style names lands them in the settings object."""
    monkeypatch.setenv("LANGFUSE_ENABLED", "false")
    monkeypatch.setenv("LANGFUSE_FLUSH_AT", "7")
    monkeypatch.setenv("LANGFUSE_FLUSH_INTERVAL", "0.5")
    monkeypatch.setenv("LANGFUSE_MAX_RETRIES", "2")
    monkeypatch.setenv("LANGFUSE_TIMEOUT", "9")
    monkeypatch.setenv("LANGFUSE_DEBUG", "true")

    langfuse = Settings().langfuse

    assert langfuse.enabled is False
    assert langfuse.flush_at == 7
    assert langfuse.flush_interval == 0.5
    assert langfuse.max_retries == 2
    assert langfuse.timeout == 9
    assert langfuse.debug is True
