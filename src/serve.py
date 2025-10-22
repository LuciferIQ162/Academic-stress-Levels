from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from prometheus_client import start_http_server, Summary, Counter, Gauge


class InputData(BaseModel):
    features: list

app = FastAPI()
model = joblib.load("src/models/model.joblib")

#prometheus metrics
REQUEST_COUNT = Counter('api_requests_total', 'Total Number of API requests')
PREDICTION_LATENCY = Summary('prediction_latency_seconds', 'Time spent processing Predictions')
LAST_PREDICTION = Gauge('last_prediction_value', 'LAST predicted stress LEVEL')

@app.get("/health")
def health():
    return {"status": "ok"}

@PREDICTION_LATENCY.time()
@app.post("/predict")
def predict(data: InputData):
    REQUEST_COUNT.inc()
    features = np.array(data.features).reshape(1, -1)
    prediction = model.predict(features)[0]
    LAST_PREDICTION.set(prediction)
    return {"predicted_stress_level": float (prediction)}

start_http_server(8001)