import pandas as pd
import joblib
import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from contextlib import asynccontextmanager
import torch.nn.functional as F
@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, category_model, priority_model, labels
    labels = sorted(pd.read_csv("data/tickets.csv")["category"].unique())
    tokenizer = AutoTokenizer.from_pretrained("distilbert_model")
    category_model = AutoModelForSequenceClassification.from_pretrained("distilbert_model")
    priority_model = joblib.load("priority_model.pkl")
    category_model.eval()
    yield
app = FastAPI(lifespan=lifespan)
class Ticket(BaseModel):
    text: str = Field(min_length=1)
@app.get("/health")
def health():
    return {"status": "healthy"}
@app.post("/predict")
def predict(ticket: Ticket):
    inputs = tokenizer(
        ticket.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    with torch.no_grad():
        outputs = category_model(**inputs)
        probabilities = F.softmax(outputs.logits, dim=1)
        confidence, prediction = torch.max(probabilities, dim=1)
    category = labels[prediction.item()]
    priority = priority_model.predict([ticket.text])[0]
    return {
        "category": category,
        "priority": priority,
        "confidence": round(confidence.item(), 2)
    }
