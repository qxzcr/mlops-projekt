# Klasyfikator raka piersi — projekt semestralny MLOps

Stan projektu po laboratoriach 1–7, gotowy do laboratorium 8 (CI/CD: GitHub Actions + GitFlow).

Model `RandomForestClassifier` klasyfikuje guzy ze zbioru **Breast Cancer Wisconsin** (569 próbek, 30 cech; `0` – złośliwy, `1` – łagodny). Eksperymenty i rejestr modeli prowadzi **MLflow 3.14.0**, model jest serwowany przez **FastAPI**, a każda predykcja trafia do **PostgreSQL 16** (kolumna `JSONB`).

## Struktura

```
mlops-projekt/
├── src/
│   ├── config.py      # wczytanie config.yaml (+ nadpisywanie zmiennymi środowiskowymi)
│   ├── data.py        # wczytanie zbioru i podział train/test (stratify)
│   ├── train.py       # trening, logowanie w MLflow, rejestracja z aliasem champion
│   ├── tune.py        # strojenie hiperparametrów Optuna (próby jako zagnieżdżone przebiegi)
│   ├── evaluate.py    # metryki i zapis metrics.json
│   ├── db.py          # PostgreSQL: tabela predykcje, zapis i historia
│   └── api.py         # FastAPI: /health, /predict, /history
├── tests/             # test_model.py, test_api.py, test_db.py (bez usług zewnętrznych)
├── docker/mlflow/Dockerfile   # obraz MLflow + psycopg2 (backend PostgreSQL)
├── db/init/01-baza-mlflow.sql # osobna baza mlflow_metadane dla MLflow
├── config.yaml        # jedno źródło prawdy konfiguracji
├── Dockerfile         # obraz API: multi-stage, python:3.12-slim, appuser
├── docker-compose.yml # db + mlflow + api, healthchecki, wolumeny, depends_on
├── Makefile           # lint, test, train, tune, evaluate, serve, up, down, tag, push...
├── requirements.txt       # środowisko deweloperskie
├── requirements-api.txt   # zależności uruchomieniowe obrazu API
├── requirements-ci.txt    # zależności potoku CI (lab 8)
└── .env.example       # wzór sekretów (.env jest w .gitignore)
```

## Konfiguracja

`config.yaml` zawiera wartości wspólne dla wszystkich uruchomień (nazwa modelu `klasyfikator-raka-piersi`, alias `champion`, 30 cech, `test_size: 0.2`, `random_state: 42`, `n_trials: 5`). Wartości zależne od środowiska nadpisują zmienne:

| Zmienna | Znaczenie | Domyślnie |
|---|---|---|
| `MLFLOW_URI` | adres serwera MLflow | `http://127.0.0.1:5000` z `config.yaml` |
| `DATABASE_URL` | adres PostgreSQL dla historii predykcji | brak → historia wyłączona, `/history` zwraca 503 |
| `POSTGRES_PASSWORD` | hasło bazy (tylko w `.env`) | — |
| `DOCKERHUB_USER` | nazwa użytkownika Docker Hub | `student` |

## Uruchomienie

### 1. Środowisko lokalne

```bash
conda create -n mlops python=3.12 -y && conda activate mlops
pip install -r requirements.txt
make lint && make test        # działa bez MLflow i bez bazy
```

### 2. Układ Docker Compose

```bash
cp .env.example .env              # uzupełnij POSTGRES_PASSWORD i DOCKERHUB_USER
docker volume create mlflow-data  # wolumen z lab. 3 (jeśli jeszcze nie istnieje)
docker compose up -d --build
docker compose ps                 # db, mlflow, api → running (healthy)
```

Usługi: MLflow UI – http://127.0.0.1:5000, API (Swagger) – http://127.0.0.1:8000/docs. Baza nie wystawia portu na zewnątrz.

> **Ważne:** metadane MLflow są teraz w PostgreSQL (lab 7, zadanie 1), więc rejestr jest na początku pusty. Wytrenuj model z hosta (serwer MLflow jest pod `127.0.0.1:5000`):

```bash
make train      # rejestruje klasyfikator-raka-piersi z aliasem @champion
make tune       # opcjonalnie: Optuna (5 prób), wynik w best_params.json
make evaluate   # metryki modelu champion → metrics.json
```

API ładuje model przy starcie, a jeśli go jeszcze nie ma – próbuje ponownie przy pierwszym `/predict`, więc restart nie jest potrzebny.

```bash
make predict    # przykładowa predykcja (30 cech)
make history    # curl "http://127.0.0.1:8000/history?limit=5"
docker compose down && docker compose up -d && make history   # test trwałości
```

### 3. Lokalne API bez Dockera

```bash
make serve      # MLFLOW_URI z config.yaml; bez DATABASE_URL historia nie jest zapisywana
```

## API

| Metoda | Ścieżka | Opis |
|---|---|---|
| GET | `/health` | stan usługi, `model_zaladowany`, `baza_danych` |
| POST | `/predict` | body `{"cechy": [30 liczb]}` → `{"wynik", "etykieta", "prawdopodobienstwo"}`; zła liczba cech → 422; brak modelu → 503 |
| GET | `/history?limit=10` | ostatnie predykcje z bazy (`limit` 1–100); brak bazy → 503 |

Start API nie wymaga działającego MLflow ani bazy: brak modelu lub bazy jest logowany jako ostrzeżenie, a odpowiednie punkty zwracają 503.

## Laboratorium 7 — co zostało zrobione

1. **Publikacja obrazu** — w `docker-compose.yml` obraz API ma nazwę rejestrową `${DOCKERHUB_USER}/projekt-api:latest`. Publikacja:
   ```bash
   docker login -u <uzytkownik>          # hasłem jest token dostępu, nie hasło konta
   make tag push VERSION=1.0             # docker tag/push: :1.0 oraz :latest
   make pull-test VERSION=1.0            # docker rmi + docker pull "na czysto"
   ```
2. **Sekrety w `.env`** — hasło bazy występuje w Compose tylko jako `${POSTGRES_PASSWORD}`; `.env` jest w `.gitignore` i `.dockerignore`, `.env.example` dokumentuje wymagane zmienne. Po zmianie hasła istniejący wolumen trzeba zainicjalizować od nowa: `docker compose down -v` (usuwa `postgres-data`, ale nie zewnętrzny `mlflow-data`).
3. **Zapis predykcji** — `src/db.py` tworzy tabelę `predykcje(id, utworzono, cechy JSONB, wynik)`; API łączy się przez `DATABASE_URL`, a `depends_on` czeka na gotowość `mlflow` i `db`.
4. **`/history`** — zwraca ostatnie rekordy; dane przetrwają `docker compose down` / `up`.
5. **Zadanie samodzielne 1** — MLflow używa `--backend-store-uri postgresql+psycopg2://…@db:5432/mlflow_metadane`:
   - osobna baza `mlflow_metadane` (tworzona przez `db/init/01-baza-mlflow.sql`) oddziela tabele i migracje MLflow od tabeli `predykcje`,
   - obraz `docker/mlflow/Dockerfile` doinstalowuje `psycopg2-binary`,
   - prefiks `postgresql+psycopg2` jest konieczny: SQLAlchemy 2.1 (zależność MLflow 3.14) domyślnie szuka sterownika psycopg v3,
   - artefakty nadal trafiają do wolumenu `mlflow-data` (`--artifacts-destination /mlflow/artifacts`),
   - `--allowed-hosts` zawiera `mlflow:*`, więc API nie dostaje 403.

   Weryfikacja: `docker compose exec db psql -U mlflow -d mlflow_metadane -c "\dt"`.

## Obraz jedno- i wieloetapowy

| Wariant | Szacowany rozmiar | Skład |
|---|---|---|
| jednoetapowy (`pip install -r ...` w jednym `FROM`) | ≈ 0,95 GB | obraz bazowy (~0,12 GB) + pakiety (~0,65 GB) + pamięć podręczna pip (~0,19 GB) |
| wieloetapowy (ten `Dockerfile`) | ≈ 0,77 GB | obraz bazowy + pakiety skopiowane z `/install` |

Rozmiary pakietów zmierzono instalacją `requirements-api.txt` dla Pythona 3.12 (649 MB po instalacji, 191 MB samych plików wheel). Rzeczywiste wartości odczytasz po zbudowaniu obu wariantów poleceniem `docker images projekt-api`.

Różnica bierze się z tego, że do finalnego obrazu trafia tylko to, co skopiowano przez `COPY --from=builder /install /usr/local`. Pamięć podręczna pip i pliki pośrednie zostają w porzuconym etapie `builder`. Przy zależnościach wymagających kompilacji zysk jest jeszcze większy, bo kompilator też zostaje w etapie budowania. Finalny proces działa jako nieuprzywilejowany `appuser`.

## Uwagi dotyczące wersji

- MLflow 3.x zapisuje modele scikit-learn w formacie **skops**. `train.py` oznacza typ `sklearn.tree._tree.Tree` jako zaufany (`skops_trusted_types`), bez tego rejestracja RandomForest kończy się błędem.
- Wersja `mlflow` w `requirements-api.txt` (3.14.0) jest zgodna z obrazem serwera `ghcr.io/mlflow/mlflow:v3.14.0`.
