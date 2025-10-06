from fastapi import FastAPI
from pydantic import BaseModel
from app.model import predict_emotion

app = FastAPI(title="Emotion Prediction API")

# Input schema
class HRVRequest(BaseModel):
    mean_hr: float
    rmssd: float
    hf: float
    lf: float

@app.post("/predict")
def predict(request: HRVRequest):
    cluster, confidence, emotion = predict_emotion(
        request.mean_hr, request.rmssd, request.hf, request.lf
    )
    return {
        "emotion": emotion,
        "confidence": round(float(confidence), 3)
    }