# API image for FastAPI + scikit-learn pipeline
FROM python:3.10-slim

# создаём пользователя (не root) — good practice
RUN groupadd -r app && useradd -r -g app app

WORKDIR /app

# установить системные зависимости (минимально)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc && rm -rf /var/lib/apt/lists/*

# копируем requirements и ставим пакеты
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# копируем код (без моделей — модели монтируются volume'ом)
COPY main.py /app/main.py

# создаём папку для моделей (будет примонтирована)
RUN mkdir -p /app/models && chown -R app:app /app/models

USER app

EXPOSE 8000

# запускаем uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
