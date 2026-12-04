"""Optymalizacja hiperparametrow (Optuna) z logowaniem prob w MLflow.

Kazda proba to zagniezdzony przebieg MLflow; najlepsze parametry trafiaja
do przebiegu nadrzednego oraz do pliku best_params.json.
Po strojeniu mozna wytrenowac model: python -m src.train (lub make train).
"""

import json
from pathlib import Path

import mlflow
import optuna
from sklearn.model_selection import cross_val_score

from src.config import mlflow_uri, wczytaj_konfiguracje
from src.data import przygotuj_dane
from src.train import zbuduj_model

KATALOG_GLOWNY = Path(__file__).resolve().parent.parent


def zaproponuj_parametry(proba: optuna.Trial) -> dict:
    """Przestrzen poszukiwan hiperparametrow RandomForestClassifier."""
    return {
        "n_estimators": proba.suggest_int("n_estimators", 50, 300, step=50),
        "max_depth": proba.suggest_int("max_depth", 3, 15),
        "min_samples_split": proba.suggest_int("min_samples_split", 2, 10),
    }


def main(n_trials: int | None = None) -> dict:
    """Uruchamia badanie Optuna i zwraca najlepsze parametry."""
    konf = wczytaj_konfiguracje()
    konf_tuning = konf["tuning"]
    random_state = konf["dane"]["random_state"]
    n_trials = n_trials or konf_tuning["n_trials"]

    mlflow.set_tracking_uri(mlflow_uri())
    mlflow.set_experiment(konf["mlflow"]["eksperyment"])
    X_train, _, y_train, _ = przygotuj_dane()

    def cel(proba: optuna.Trial) -> float:
        parametry = zaproponuj_parametry(proba)
        with mlflow.start_run(run_name=f"proba-{proba.number}", nested=True):
            wynik = cross_val_score(
                zbuduj_model(parametry, random_state),
                X_train,
                y_train,
                cv=konf_tuning["cv_folds"],
                scoring=konf_tuning["metryka"],
            ).mean()
            mlflow.log_params(parametry)
            mlflow.log_metric(f"cv_{konf_tuning['metryka']}", wynik)
        return wynik

    with mlflow.start_run(run_name="tuning-optuna"):
        badanie = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=random_state),
        )
        badanie.optimize(cel, n_trials=n_trials)

        mlflow.log_params({f"best_{k}": v for k, v in badanie.best_params.items()})
        mlflow.log_metric(f"best_cv_{konf_tuning['metryka']}", badanie.best_value)

    sciezka = KATALOG_GLOWNY / "best_params.json"
    sciezka.write_text(json.dumps(badanie.best_params, indent=2), encoding="utf-8")
    print(f"Najlepsze parametry: {badanie.best_params} ({badanie.best_value:.4f})")
    return badanie.best_params


if __name__ == "__main__":
    main()
