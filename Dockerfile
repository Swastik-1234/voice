# Cloud voice path (Deepgram STT, Sarvam LLM + TTS, Groq fallback). Runs on Hugging Face Spaces (Docker SDK),
# Render, Koyeb or any container host. Keys come from the host's secret settings, never from the image.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 app
WORKDIR /home/app/code
COPY --chown=app requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt boto3   # boto3: S3/MinIO recordings (docker-compose.yml)
COPY --chown=app . .
USER app
RUN mkdir -p data/store          # deploy/compose.yml mounts the persistent volume here (database, calls, gold labels)
# public host defaults: recordings never served; set ACCESS_CODE as a secret
ENV CALL_LIBRARY=off PORT=7860
EXPOSE 7860
CMD uvicorn app.server:app --host 0.0.0.0 --port ${PORT}
