"""Wczytanie zbioru Breast Cancer Wisconsin i podzial na zbiory treningowy/testowy."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.config import wczytaj_konfiguracje

KATALOG_DANYCH = Path(__file__).resolve().parent.parent / "data"


def wczytaj_dane() -> tuple[pd.DataFrame, pd.Series]:
    """Zwraca macierz cech (569 x 30) oraz etykiety (0 - zlosliwy, 1 - lagodny)."""
    zbior = load_breast_cancer(as_frame=True)
    return zbior.data, zbior.target


def podziel_dane(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float | None = None,
    random_state: int | None = None,
):
    """Dzieli dane z zachowaniem proporcji klas (stratify)."""
    konf = wczytaj_konfiguracje()["dane"]
    return train_test_split(
        X,
        y,
        test_size=konf["test_size"] if test_size is None else test_size,
        random_state=konf["random_state"] if random_state is None else random_state,
        stratify=y,
    )


def przygotuj_dane():
    """Wczytuje dane i zwraca krotke (X_train, X_test, y_train, y_test)."""
    X, y = wczytaj_dane()
    return podziel_dane(X, y)


def zapisz_csv(katalog: Path = KATALOG_DANYCH) -> Path:
    """Zapisuje surowy zbior do data/breast_cancer.csv (np. do wersjonowania DVC)."""
    X, y = wczytaj_dane()
    katalog.mkdir(parents=True, exist_ok=True)
    sciezka = katalog / "breast_cancer.csv"
    X.assign(target=y).to_csv(sciezka, index=False)
    return sciezka


if __name__ == "__main__":
    print(f"Zapisano: {zapisz_csv()}")
