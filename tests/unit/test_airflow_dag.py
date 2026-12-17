"""The knowledge DAG is glue: it must call the CLI in the isolated virtualenv, in order.

Airflow is not installed in the dev environment, so the DAG file is checked statically.
"""

import ast
from pathlib import Path

DAG = Path("airflow/dags/knowledge_ingestion_dag.py")
DOCKERFILE = Path("airflow/Dockerfile").read_text()


def test_the_dag_runs_queue_work_report_through_the_isolated_venv_in_order():
    source = DAG.read_text()
    ast.parse(source)

    assert 'CLI = "/opt/knowledge-venv/bin/python -m src.services.ingestion.cli"' in source
    order = [source.index(c) for c in ("enqueue-all", " work", " sources")]
    assert order == sorted(order)
    assert "queue >> run >> report" in source
    assert 'schedule="0 6 * * *"' in source and "max_active_runs=1" in source


def test_the_image_builds_that_venv_from_the_knowledge_requirements():
    assert "python -m venv /opt/knowledge-venv" in DOCKERFILE
    assert "requirements-knowledge.txt" in DOCKERFILE


def test_the_knowledge_requirements_need_sqlalchemy_2_and_airflow_env_does_not_pull_heavy_packages():
    assert "sqlalchemy>=2.0" in Path("airflow/requirements-knowledge.txt").read_text()
    airflow_reqs = Path("airflow/requirements-airflow.txt").read_text().lower()
    assert not any(bad in airflow_reqs for bad in ("docling", "opensearch", "torch", "sqlalchemy"))
