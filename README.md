# Dataset Preparation – FastAPI

## Requirements

Install the required packages:

```bash
pip install fastapi uvicorn transformers torch scikit-learn pandas joblib
```

## Run the API

Start the FastAPI server:

```bash
uvicorn app:app --reload
```

API URL:

```text
http://127.0.0.1:8000/docs
```

## Health Check

GET request:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{"status":"healthy"}
```

## Predict Ticket

POST request:

```bash
curl -X POST "http://127.0.0.1:8000/docs predict" -H "Content-Type: application/json" -d "{\"text\":\"I have a problem with login\"}"
```

The response contains:
- category
- priority
- confidence

## Run Tests
python -m pytest test_app.py -v

All 4 tests should pass.