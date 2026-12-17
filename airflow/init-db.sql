-- Airflow keeps its metadata in its own database.
--
-- It used to share rag_db with the app, but both use an `alembic_version`
-- table: once the knowledge schema stamped 0002_feedback, `airflow db init`
-- failed with "Can't locate revision identified by '0002_feedback'".
-- This script only runs when the ParadeDB volume is first created; on an
-- existing volume create the database once by hand.
CREATE DATABASE airflow_db OWNER rag_user;
