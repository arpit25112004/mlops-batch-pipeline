# Minimal MLOps Batch Job

This project implements a deterministic batch-processing pipeline for an ML/MLOps internship assessment.

## Features

- YAML configuration support
- Deterministic execution using random seed
- Rolling mean computation on OHLCV close prices
- Binary signal generation
- Structured metrics JSON output
- Detailed logging
- Dockerized deployment

---

## Project Structure

```bash
.
├── run.py
├── config.yaml
├── data.csv
├── requirements.txt
├── Dockerfile
├── metrics.json
├── run.log
└── README.md
```

---

## Local Run Instructions

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

---

## Docker Instructions

### Build Docker Image

```bash
docker build -t mlops-task .
```

### Run Docker Container

```bash
docker run --rm mlops-task
```

---

## Example metrics.json

```json
{
    "version": "v1",
    "rows_processed": 10000,
    "metric": "signal_rate",
    "value": 0.499,
    "latency_ms": 127,
    "seed": 42,
    "status": "success"
}
```

---

## Deployment Suggestion

You can deploy this container easily on:

- Render
- Railway
- Hugging Face Spaces (Docker)
- AWS ECS
- Google Cloud Run

Recommended quick deployment: Render using Dockerfile.

