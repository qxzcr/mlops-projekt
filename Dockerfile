# Etap 1: budowanie - instalacja zaleznosci do wydzielonego katalogu
FROM python:3.12-slim AS builder
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements-api.txt

# Etap 2: finalny obraz uruchomieniowy
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

# Uzytkownik nieuprzywilejowany zamiast root
RUN useradd --create-home --uid 1000 appuser

# Przeniesienie gotowych pakietow z etapu budowania
COPY --from=builder /install /usr/local

# Konfiguracja i kod aplikacji (najczesciej zmieniane - na koncu)
COPY config.yaml .
COPY src/ ./src/

USER appuser
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
