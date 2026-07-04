from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(
    title="Smart City Disaster Response API",
    version="1.0"
)

# -----------------------------
# Enable CORS
# -----------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Input Models
# -----------------------------
class DisasterInput(BaseModel):
    temperature: float
    humidity: float
    rainfall: float
    wind_speed: float


class NLPInput(BaseModel):
    text: str


class SLMInput(BaseModel):
    question: str


# -----------------------------
# Home API
# -----------------------------
@app.get("/")
def home():
    return {
        "message": "Smart City Disaster Response API is Running 🚀"
    }


# -----------------------------
# Dashboard API
# -----------------------------
@app.get("/dashboard")
def dashboard():
    return {
        "total_incidents": 127,
        "flood_alerts": 21,
        "fire_alerts": 14,
        "chemical_spills": 9,
        "emergency_teams": 37,
        "safe_zones": 52
    }


# -----------------------------
# ML Prediction API
# -----------------------------
@app.post("/predict")
def predict(data: DisasterInput):

    risk = "Low"

    if (
        data.temperature > 34
        or data.rainfall > 100
        or data.wind_speed > 15
    ):
        risk = "High"

    return {
        "predicted_risk": risk
    }


# -----------------------------
# NLP API
# -----------------------------
@app.post("/nlp")
def nlp(data: NLPInput):

    text = data.text.lower()

    if "flood" in text:
        disaster = "🌊 Flood"

    elif "fire" in text:
        disaster = "🔥 Fire"

    elif "earthquake" in text:
        disaster = "🌍 Earthquake"

    elif "cyclone" in text:
        disaster = "🌀 Cyclone"

    elif "chemical" in text:
        disaster = "☣ Chemical Leak"

    else:
        disaster = "Unknown"

    return {
        "disaster_type": disaster
    }


# -----------------------------
# SLM AI Assistant API
# -----------------------------
@app.post("/slm")
def slm(data: SLMInput):

    question = data.question.lower()

    if "flood" in question:
        answer = "Move to higher ground immediately. Avoid walking or driving through flood water."

    elif "fire" in question:
        answer = "Use the nearest exit. Do not use elevators. Call the fire department."

    elif "earthquake" in question:
        answer = "Drop, Cover and Hold. Stay away from windows."

    elif "cyclone" in question:
        answer = "Stay indoors. Keep emergency supplies ready and follow official warnings."

    elif "chemical" in question:
        answer = "Leave the contaminated area immediately and wear a mask if available."

    else:
        answer = "Please contact your local disaster management authority for assistance."

    return {
        "answer": answer
    }


# -----------------------------
# Health Check API
# -----------------------------
@app.get("/health")
def health():
    return {
        "status": "OK"
    }