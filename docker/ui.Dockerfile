FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends curl unzip \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app/ui
COPY ui/requirements.txt ./
RUN pip install -r requirements.txt
COPY ui/ ./
EXPOSE 3000 8001
CMD ["reflex", "run", "--env", "prod"]
