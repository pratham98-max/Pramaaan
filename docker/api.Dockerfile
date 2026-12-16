FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY apps ./apps
COPY config ./config
COPY ml ./ml
COPY retrieval ./retrieval
# The text baseline trains on these at startup.
COPY data/samples ./data/samples
COPY tests/fixtures/text_50_sample.jsonl ./tests/fixtures/text_50_sample.jsonl

EXPOSE 8000

CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
