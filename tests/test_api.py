"""Testy API z atrapami modelu i bazy - bez MLflow i PostgreSQL."""

from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api

PROBKA = [0.1] * 30


@pytest.fixture
def atrapa_modelu():
    model = MagicMock()
    model.feature_names_in_ = None
    model.predict.return_value = np.array([1])
    model.predict_proba.return_value = np.array([[0.1, 0.9]])
    return model


@pytest.fixture
def klient(monkeypatch, atrapa_modelu):
    """Klient API bez bazy danych (brak DATABASE_URL)."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(api, "zaladuj_model", lambda: atrapa_modelu)
    with TestClient(api.app) as klient:
        yield klient


@pytest.fixture
def klient_z_baza(monkeypatch, atrapa_modelu):
    """Klient API z atrapa modulu db."""
    atrapa_db = MagicMock()
    atrapa_db.pobierz_dsn.return_value = "postgresql://test"
    atrapa_db.pobierz_historie.return_value = [
        {"id": 1, "utworzono": "2026-01-01T00:00:00", "cechy": PROBKA, "wynik": 1}
    ]
    monkeypatch.setattr(api, "db", atrapa_db)
    monkeypatch.setattr(api, "zaladuj_model", lambda: atrapa_modelu)
    with TestClient(api.app) as klient:
        yield klient, atrapa_db


def test_health(klient):
    odpowiedz = klient.get("/health")
    assert odpowiedz.status_code == 200
    dane = odpowiedz.json()
    assert dane["status"] == "ok"
    assert dane["model_zaladowany"] is True
    assert dane["baza_danych"] is False


def test_predict(klient):
    odpowiedz = klient.post("/predict", json={"cechy": PROBKA})
    assert odpowiedz.status_code == 200
    assert odpowiedz.json() == {
        "wynik": 1,
        "etykieta": "lagodny",
        "prawdopodobienstwo": 0.9,
    }


@pytest.mark.parametrize(
    "cialo",
    [
        {"cechy": [0.1] * 29},
        {"cechy": [0.1] * 31},
        {"cechy": ["abc"] * 30},
        {},
    ],
)
def test_predict_walidacja_422(klient, cialo):
    assert klient.post("/predict", json=cialo).status_code == 422


def test_history_bez_bazy_503(klient):
    odpowiedz = klient.get("/history")
    assert odpowiedz.status_code == 503
    assert odpowiedz.json()["detail"] == "Baza danych nie jest skonfigurowana"


def test_predict_zapisuje_do_bazy(klient_z_baza):
    klient, atrapa_db = klient_z_baza
    assert klient.post("/predict", json={"cechy": PROBKA}).status_code == 200
    atrapa_db.inicjalizuj_baze.assert_called_once_with("postgresql://test")
    atrapa_db.zapisz_predykcje.assert_called_once_with("postgresql://test", PROBKA, 1)


def test_history_z_baza(klient_z_baza):
    klient, atrapa_db = klient_z_baza
    odpowiedz = klient.get("/history", params={"limit": 5})
    assert odpowiedz.status_code == 200
    assert odpowiedz.json()["rekordy"][0]["wynik"] == 1
    atrapa_db.pobierz_historie.assert_called_once_with("postgresql://test", 5)


def test_history_limit_walidacja(klient_z_baza):
    klient, _ = klient_z_baza
    assert klient.get("/history", params={"limit": 0}).status_code == 422


def test_brak_modelu_503(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(api, "zaladuj_model", lambda: None)
    with TestClient(api.app) as klient:
        assert klient.get("/health").json()["model_zaladowany"] is False
        assert klient.post("/predict", json={"cechy": PROBKA}).status_code == 503
