# Serwer MLflow ze sterownikiem PostgreSQL (lab 7, zadanie samodzielne 1).
# Oficjalny obraz nie zawiera psycopg2, dlatego doinstalowujemy go przy budowie.
FROM ghcr.io/mlflow/mlflow:v3.14.0
RUN pip install --no-cache-dir psycopg2-binary==2.9.10
