"""Wczytywanie konfiguracji z pliku config.yaml.

Hierarchia: zmienna srodowiskowa ma pierwszenstwo przed wartoscia z pliku.
"""

import os
from functools import lru_cache
from pathlib import Path

import yaml

# Sciezka wyznaczana wzgledem modulu, a nie katalogu roboczego
SCIEZKA_KONFIGURACJI = Path(__file__).resolve().parent.parent / "config.yaml"


@lru_cache
def wczytaj_konfiguracje(sciezka: Path = SCIEZKA_KONFIGURACJI) -> dict:
    """Zwraca konfiguracje projektu jako slownik."""
    with open(sciezka, encoding="utf-8") as plik:
        # safe_load nie wykonuje kodu osadzonego w pliku YAML
        return yaml.safe_load(plik)


def mlflow_uri() -> str:
    """Adres serwera MLflow: MLFLOW_URI albo wartosc z config.yaml."""
    return os.getenv("MLFLOW_URI", wczytaj_konfiguracje()["mlflow"]["tracking_uri"])


def model_uri() -> str:
    """Adres modelu w rejestrze MLflow w postaci models:/nazwa@alias."""
    model = wczytaj_konfiguracje()["model"]
    return f"models:/{model['nazwa']}@{model['alias']}"
