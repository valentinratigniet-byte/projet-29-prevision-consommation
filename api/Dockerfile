# Image de l'API (VPS) : uvicorn sert les prévisions ; la tâche quotidienne tourne dans le même conteneur (docker exec, cron de l'hôte).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt
COPY modele/features.py modele/features.py
COPY ingestion/ingest.py ingestion/ingest.py
COPY data/calendrier.parquet data/calendrier.parquet
COPY api/ api/
ENV TZ=Europe/Paris
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
