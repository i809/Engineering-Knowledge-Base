from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

# The knowledge-base code (src/, mounted at /opt/airflow/src) needs SQLAlchemy 2, so it runs
# in its own virtualenv (see airflow/Dockerfile) through the CLI; Airflow only schedules.
CLI = "/opt/knowledge-venv/bin/python -m src.services.ingestion.cli"

default_args = {
    "owner": "knowledge-base",
    "depends_on_past": False,
    "start_date": datetime(2026, 1, 1),
    "retries": 1,
    "retry_delay": timedelta(minutes=30),
}

with DAG(
    "knowledge_ingestion",
    default_args=default_args,
    description="Daily: queue every enabled source, discover and ingest new pages, report",
    schedule="0 6 * * *",
    max_active_runs=1,  # one run at a time; each source also has at most one active job
    catchup=False,
    tags=["knowledge", "ingestion"],
) as dag:
    queue = BashOperator(task_id="queue_sources", bash_command=f"{CLI} enqueue-all", cwd="/opt/airflow")
    run = BashOperator(task_id="run_jobs", bash_command=f"{CLI} work", cwd="/opt/airflow")
    report = BashOperator(task_id="report", bash_command=f"{CLI} sources", cwd="/opt/airflow")

    queue >> run >> report
