"""Testy danych, treningu i ewaluacji - bez serwera MLflow."""

import json

import pytest

from src.config import model_uri, wczytaj_konfiguracje
from src.data import podziel_dane, przygotuj_dane, wczytaj_dane
from src.evaluate import oblicz_metryki, zapisz_metryki
from src.train import trenuj_model
from src.tune import zaproponuj_parametry

KONF = wczytaj_konfiguracje()


@pytest.fixture(scope="module")
def dane():
    return przygotuj_dane()


@pytest.fixture(scope="module")
def model(dane):
    X_train, _, y_train, _ = dane
    return trenuj_model(X_train, y_train, {"n_estimators": 50, "max_depth": 5})


def test_konfiguracja():
    assert KONF["model"]["nazwa"] == "klasyfikator-raka-piersi"
    assert KONF["model"]["liczba_cech"] == 30
    assert KONF["dane"]["test_size"] == 0.2
    assert KONF["tuning"]["n_trials"] == 5
    assert model_uri() == "models:/klasyfikator-raka-piersi@champion"


def test_ksztalt_danych():
    X, y = wczytaj_dane()
    assert X.shape == (569, KONF["model"]["liczba_cech"])
    assert set(y.unique()) == {0, 1}
    assert not X.isna().any().any()


def test_podzial_danych(dane):
    X_train, X_test, y_train, y_test = dane
    assert len(X_train) + len(X_test) == 569
    assert len(X_test) == pytest.approx(569 * 0.2, abs=1)
    # Stratyfikacja: proporcje klas zblizone w obu zbiorach
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.02)


def test_podzial_jest_powtarzalny():
    X, y = wczytaj_dane()
    a = podziel_dane(X, y)[1].index.tolist()
    b = podziel_dane(X, y)[1].index.tolist()
    assert a == b


def test_trening_i_jakosc_modelu(model, dane):
    _, X_test, _, y_test = dane
    metryki = oblicz_metryki(model, X_test, y_test)
    assert set(metryki) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert metryki["accuracy"] > 0.9
    assert metryki["roc_auc"] > 0.95


def test_predykcja_ma_poprawny_ksztalt(model, dane):
    _, X_test, _, _ = dane
    predykcje = model.predict(X_test.iloc[:5])
    assert len(predykcje) == 5
    assert set(predykcje) <= {0, 1}


def test_zapis_metryk(tmp_path):
    sciezka = zapisz_metryki({"accuracy": 0.95}, tmp_path / "metrics.json")
    assert json.loads(sciezka.read_text()) == {"accuracy": 0.95}


def test_przestrzen_tuningu():
    import optuna

    proba = optuna.trial.FixedTrial(
        {"n_estimators": 100, "max_depth": 5, "min_samples_split": 2}
    )
    assert zaproponuj_parametry(proba) == {
        "n_estimators": 100,
        "max_depth": 5,
        "min_samples_split": 2,
    }
