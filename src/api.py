"""API predykcyjne FastAPI: model z rejestru MLflow, historia w PostgreSQL.

Start API nie zalezy twardo od dostepnosci MLflow ani bazy: brak modelu
skutkuje kodem 503 dla /predict (z ponowna proba ladowania), a brak
DATABASE_URL - kodem 503 dla /history.
"""

import logging
import os
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
import pandas as pd
import psycopg2
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src import db
from src.config import mlflow_uri, model_uri, wczytaj_konfiguracje

logger = logging.getLogger("uvicorn.error")

# Krotsze ponawianie zadan do MLflow (domyslnie ~2 min) - niedostepny serwer
# nie blokuje startu API. Wartosci mozna nadpisac zmiennymi srodowiskowymi.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")

KONFIGURACJA = wczytaj_konfiguracje()
MLFLOW_URI = mlflow_uri()
NAZWA_MODELU = KONFIGURACJA["model"]["nazwa"]
ALIAS_MODELU = KONFIGURACJA["model"]["alias"]
LICZBA_CECH = KONFIGURACJA["model"]["liczba_cech"]
ETYKIETY = {0: "zlosliwy", 1: "lagodny"}


class DaneWejsciowe(BaseModel):
    """Wektor cech jednej obserwacji (30 wartosci zbioru Breast Cancer)."""

    cechy: list[float] = Field(
        ...,
        min_length=LICZBA_CECH,
        max_length=LICZBA_CECH,
        description=f"Dokladnie {LICZBA_CECH} cech w kolejnosci zbioru treningowego",
    )


class Predykcja(BaseModel):
    """Wynik predykcji."""

    wynik: int
    etykieta: str
    prawdopodobienstwo: float | None = None


def zaladuj_model():
    """Laduje model z rejestru MLflow; zwraca None, gdy jest niedostepny."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    try:
        model = mlflow.sklearn.load_model(model_uri())
        logger.info("Zaladowano model %s z %s", model_uri(), MLFLOW_URI)
        return model
    except Exception as blad:  # noqa: BLE001 - brak modelu nie zatrzymuje API
        logger.warning("Nie zaladowano modelu %s: %s", model_uri(), blad)
        return None


def przygotuj_baze(dsn: str | None) -> bool:
    """Tworzy tabele predykcji; zwraca False, gdy baza jest nieosiagalna."""
    if not dsn:
        return False
    try:
        db.inicjalizuj_baze(dsn)
        return True
    except psycopg2.Error as blad:
        logger.warning("Baza danych niedostepna: %s", blad)
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ladowanie modelu i konfiguracja bazy przy starcie aplikacji."""
    app.state.model = zaladuj_model()

    # Konfiguracja bazy danych, jesli srodowisko ja udostepnia
    app.state.db_dsn = db.pobierz_dsn()
    if app.state.db_dsn:
        app.state.db_gotowa = przygotuj_baze(app.state.db_dsn)
    else:
        app.state.db_gotowa = False
        logger.warning(
            "Ostrzezenie: brak DATABASE_URL, historia predykcji nie bedzie zapisywana"
        )
    yield


app = FastAPI(title="Klasyfikator raka piersi", version="1.0.0", lifespan=lifespan)


def pobierz_model():
    """Zwraca model; przy braku probuje go ponownie zaladowac."""
    if app.state.model is None:
        app.state.model = zaladuj_model()
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Model nie jest dostepny")
    return app.state.model


@app.get("/health")
def health():
    """Stan uslugi - uzywany przez healthcheck Docker Compose."""
    return {
        "status": "ok",
        "model_zaladowany": app.state.model is not None,
        "model": f"{NAZWA_MODELU}@{ALIAS_MODELU}",
        "baza_danych": app.state.db_gotowa,
    }


@app.post("/predict", response_model=Predykcja)
def predict(zadanie: DaneWejsciowe):
    """Zwraca klase (0 - zlosliwy, 1 - lagodny) i zapisuje predykcje w bazie."""
    model = pobierz_model()

    # DataFrame z nazwami kolumn zgodnymi z danymi treningowymi (jesli znane)
    kolumny = getattr(model, "feature_names_in_", None)
    X = pd.DataFrame([zadanie.cechy], columns=kolumny)

    wynik = int(model.predict(X)[0])
    prawdopodobienstwo = None
    if hasattr(model, "predict_proba"):
        prawdopodobienstwo = round(float(model.predict_proba(X)[0][wynik]), 4)

    # Zapis predykcji do bazy, o ile baza jest skonfigurowana
    if app.state.db_dsn:
        if not app.state.db_gotowa:
            app.state.db_gotowa = przygotuj_baze(app.state.db_dsn)
        if app.state.db_gotowa:
            try:
                db.zapisz_predykcje(app.state.db_dsn, zadanie.cechy, wynik)
            except psycopg2.Error as blad:
                # Awaria bazy nie blokuje serwowania predykcji
                logger.error("Nie zapisano predykcji: %s", blad)

    return Predykcja(
        wynik=wynik,
        etykieta=ETYKIETY.get(wynik, str(wynik)),
        prawdopodobienstwo=prawdopodobienstwo,
    )


@app.get("/history")
def history(limit: int = Query(10, ge=1, le=100)):
    """Zwraca ostatnie predykcje zapisane w bazie danych."""
    if not app.state.db_dsn:
        raise HTTPException(
            status_code=503, detail="Baza danych nie jest skonfigurowana"
        )
    try:
        return {"rekordy": db.pobierz_historie(app.state.db_dsn, limit)}
    except psycopg2.Error as blad:
        raise HTTPException(
            status_code=503, detail="Baza danych jest niedostepna"
        ) from blad
