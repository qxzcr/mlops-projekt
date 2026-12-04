-- Osobna baza na metadane MLflow na tym samym serwerze PostgreSQL.
-- Tabela "predykcje" API jest w bazie "mlflow", tabele MLflow (migracje
-- Alembic) w bazie "mlflow_metadane" - obie czesci sa od siebie odizolowane.
-- Skrypt wykonuje sie tylko przy inicjalizacji PUSTEGO wolumenu postgres-data.
CREATE DATABASE mlflow_metadane OWNER mlflow;
