FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    FEATURE_ENGINE=spark OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    default-jre-headless libgomp1 \
 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY dags ./dags
ENTRYPOINT ["python", "-m", "src.telekom_churn.run"]
CMD ["--archive", "data/raw.zip", "--output-dir", "artifacts"]
