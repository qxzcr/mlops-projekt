"""Trening klasyfikatora, logowanie w MLflow i rejestracja modelu z aliasem."""

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier

from src.config import mlflow_uri, wczytaj_konfiguracje
from src.data import przygotuj_dane
from src.evaluate import oblicz_metryki


def zbuduj_model(parametry: dict, random_state: int) -> RandomForestClassifier:
    """Tworzy klasyfikator z podanymi hiperparametrami."""
    return RandomForestClassifier(**parametry, random_state=random_state, n_jobs=-1)


def trenuj_model(X_train, y_train, parametry: dict, random_state: int = 42):
    """Trenuje model (bez MLflow) - funkcja uzywana takze w testach."""
    return zbuduj_model(parametry, random_state).fit(X_train, y_train)


def main(parametry: dict | None = None) -> str:
    """Pelny trening: zwraca numer wersji modelu zarejestrowanego w MLflow."""
    konf = wczytaj_konfiguracje()
    parametry = parametry or konf["trening"]
    random_state = konf["dane"]["random_state"]
    nazwa_modelu = konf["model"]["nazwa"]
    alias = konf["model"]["alias"]

    mlflow.set_tracking_uri(mlflow_uri())
    mlflow.set_experiment(konf["mlflow"]["eksperyment"])

    X_train, X_test, y_train, y_test = przygotuj_dane()

    with mlflow.start_run(run_name="trening") as przebieg:
        model = trenuj_model(X_train, y_train, parametry, random_state)
        metryki = oblicz_metryki(model, X_test, y_test)

        mlflow.log_params({**parametry, "model": "RandomForestClassifier"})
        mlflow.log_metrics(metryki)
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=nazwa_modelu,
            signature=infer_signature(X_test, model.predict(X_test)),
            input_example=X_test.iloc[:2],
            # MLflow 3.x zapisuje modele sklearn w bezpiecznym formacie skops;
            # wezly drzew RandomForest trzeba jawnie oznaczyc jako zaufane.
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        print(f"Przebieg {przebieg.info.run_id}: {metryki}")

    # Alias "champion" wskazuje wersje serwowana przez API
    wersja = str(info.registered_model_version)
    MlflowClient().set_registered_model_alias(nazwa_modelu, alias, wersja)
    print(f"Zarejestrowano {nazwa_modelu} v{wersja} z aliasem @{alias}")
    return wersja


if __name__ == "__main__":
    main()
