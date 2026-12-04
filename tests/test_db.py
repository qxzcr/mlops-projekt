"""Testy modulu db z atrapa sterownika psycopg2 - bez dzialajacej bazy."""

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from src import db

DSN = "postgresql://mlflow:haslo@db:5432/mlflow"


@pytest.fixture
def atrapa_polaczenia(monkeypatch):
    """Podmienia psycopg2.connect i zwraca atrape kursora."""
    polaczenie = MagicMock()
    kursor = polaczenie.cursor.return_value.__enter__.return_value
    monkeypatch.setattr(db.psycopg2, "connect", MagicMock(return_value=polaczenie))
    return polaczenie, kursor


def test_pobierz_dsn(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DSN)
    assert db.pobierz_dsn() == DSN
    monkeypatch.delenv("DATABASE_URL")
    assert db.pobierz_dsn() is None


def test_inicjalizuj_baze(atrapa_polaczenia):
    polaczenie, kursor = atrapa_polaczenia
    db.inicjalizuj_baze(DSN)
    kursor.execute.assert_called_once_with(db.SQL_UTWORZ_TABELE)
    polaczenie.close.assert_called_once()
    assert "JSONB" in db.SQL_UTWORZ_TABELE


def test_zapisz_predykcje(atrapa_polaczenia):
    _, kursor = atrapa_polaczenia
    db.zapisz_predykcje(DSN, [1.0, 2.5], 1)
    zapytanie, parametry = kursor.execute.call_args.args
    assert zapytanie.startswith("INSERT INTO predykcje")
    assert parametry == (json.dumps([1.0, 2.5]), 1)


def test_pobierz_historie_konwertuje_date(atrapa_polaczenia):
    _, kursor = atrapa_polaczenia
    czas = datetime(2026, 1, 1, tzinfo=timezone.utc)
    kursor.fetchall.return_value = [
        {"id": 1, "utworzono": czas, "cechy": [1.0], "wynik": 0}
    ]
    rekordy = db.pobierz_historie(DSN, limit=3)
    assert rekordy[0]["utworzono"] == "2026-01-01T00:00:00+00:00"
    assert kursor.execute.call_args.args[1] == (3,)
