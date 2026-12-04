# Cele projektu. Uzycie: make <cel>   (lista celow: make help)

-include .env
VERSION ?= 1.0
ifeq ($(strip $(DOCKERHUB_USER)),)
DOCKERHUB_USER := student
endif
IMAGE := $(DOCKERHUB_USER)/projekt-api
API ?= http://127.0.0.1:8000

.PHONY: help install lint format test train tune evaluate serve \
        build up down ps logs predict history tag push pull-test

help:  ## Lista dostepnych celow
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "}; {printf "  %-10s %s\n", $$1, $$2}'

install:  ## Instalacja zaleznosci deweloperskich
	pip install -r requirements.txt

# --- Jakosc kodu ---------------------------------------------------------------
lint:  ## Analiza statyczna (Ruff)
	ruff check .

format:  ## Formatowanie kodu (Ruff)
	ruff format .

test:  ## Testy jednostkowe (Pytest)
	pytest

# --- Uczenie maszynowe (wymaga dzialajacego serwera MLflow) ---------------------
train:  ## Trening i rejestracja modelu z aliasem champion
	python -m src.train

tune:  ## Strojenie hiperparametrow (Optuna)
	python -m src.tune

evaluate:  ## Ocena modelu champion i zapis metrics.json
	python -m src.evaluate

serve:  ## Lokalne API (bez DATABASE_URL historia nie jest zapisywana)
	uvicorn src.api:app --reload --host 127.0.0.1 --port 8000

# --- Docker Compose ------------------------------------------------------------
build:  ## Budowa obrazow
	docker compose build

up:  ## Uruchomienie ukladu z przebudowa
	docker compose up -d --build

down:  ## Zatrzymanie ukladu (wolumeny zostaja)
	docker compose down

ps:  ## Stan uslug
	docker compose ps

logs:  ## Logi uslug
	docker compose logs -f --tail=100

predict:  ## Przykladowa predykcja (30 cech)
	curl -s -X POST $(API)/predict -H "Content-Type: application/json" \
		-d '{"cechy": [17.99,10.38,122.8,1001.0,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019.0,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189]}'; echo

history:  ## Ostatnie 5 predykcji
	curl -s "$(API)/history?limit=5"; echo

# --- Rejestr obrazow Docker Hub (laboratorium 7) -------------------------------
tag:  ## Nadanie nazw rejestrowych: wersja i latest
	docker tag projekt-api:0.2 $(IMAGE):$(VERSION)
	docker tag projekt-api:0.2 $(IMAGE):latest

push:  ## Publikacja obu znacznikow (wymaga docker login)
	docker push $(IMAGE):$(VERSION)
	docker push $(IMAGE):latest

pull-test:  ## Test pobrania obrazu z rejestru "na czysto"
	docker rmi $(IMAGE):$(VERSION)
	docker pull $(IMAGE):$(VERSION)
