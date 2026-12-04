"""Ocena modelu: metryki klasyfikacji i zapis do pliku metrics.json.

Uruchomienie (make evaluate) ocenia model champion z rejestru MLflow
na zbiorze testowym.
"""

import json
from pathlib import Path

import mlflow
import mlflow.sklearn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import mlflow_uri, model_uri, wczytaj_konfiguracje
from src.data import przygotuj_dane

KATALOG_GLOWNY = Path(__file__).resolve().parent.parent


def oblicz_metryki(model, X, y) -> dict[str, float]:
    """Zwraca slownik metryk modelu na danych (X, y)."""
    y_pred = model.predict(X)
    metryki = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
    }
    if hasattr(model, "predict_proba"):
        metryki["roc_auc"] = roc_auc_score(y, model.predict_proba(X)[:, 1])
    return {nazwa: round(float(wartosc), 4) for nazwa, wartosc in metryki.items()}


def zapisz_metryki(metryki: dict, sciezka: Path) -> Path:
    """Zapisuje metryki w formacie JSON."""
    sciezka.write_text(json.dumps(metryki, indent=2), encoding="utf-8")
    return sciezka


def main() -> dict:
    """Ocena modelu z rejestru MLflow na zbiorze testowym."""
    mlflow.set_tracking_uri(mlflow_uri())
    model = mlflow.sklearn.load_model(model_uri())
    _, X_test, _, y_test = przygotuj_dane()

    metryki = oblicz_metryki(model, X_test, y_test)
    plik = KATALOG_GLOWNY / wczytaj_konfiguracje()["ewaluacja"]["plik_metryk"]
    zapisz_metryki(metryki, plik)
    print(json.dumps(metryki, indent=2))
    print(f"Zapisano metryki do {plik}")
    return metryki


if __name__ == "__main__":
    main()
