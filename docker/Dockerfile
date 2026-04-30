FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY findb ./findb
COPY api ./api

RUN pip install --no-cache-dir . \
    fastapi==0.116.1 \
    python-multipart==0.0.20 \
    uvicorn==0.34.0

EXPOSE 8945

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8945"]
