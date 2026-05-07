from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
import asyncio
import os
import json
from contextlib import asynccontextmanager
from pymongo import MongoClient
from bson.objectid import ObjectId

from services import get_coordinates, get_aqi_and_weather, calculate_esg_score
from models import (
    PredictionInput, AqiInput, SellerRegistration,
    PersonalInput, ChatInput, PurchaseRequest,
    TargetEmissionInput, ActivityInput
)
import nlp_service

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Database
MONGO_URI = os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017/")
client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
db = client["carbondb"]
sellers_collection = db["carbon_offset_sellers"]

# Model globals
model = None
label_encoder = None
feature_importances = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, label_encoder, feature_importances
    # Load ML model
    try:
        model_path = os.path.join(BASE_DIR, "carbon_model.pkl")
        model_data = joblib.load(model_path)
        model = model_data["model"]
        label_encoder = model_data["label_encoder"]
        feature_importances = model_data["feature_importances"]
        print("✅ Model loaded.")
    except Exception as e:
        print(f"❌ Model load failed: {e}")

    # Load NLP model
    try:
        nlp_service.load_nlp_model()
    except Exception as e:
        print(f"❌ NLP model load failed: {e}")

    # Verify MongoDB
    try:
        client.admin.command("ismaster")
        print("✅ MongoDB connected.")
    except Exception as e:
        print(f"❌ MongoDB failed: {e}")

    yield
    print("🛑 Shutting down...")


app = FastAPI(title="Carbon Emission Predictor API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")


# ─── PAGES ────────────────────────────────────────────────────────────────────

@app.get("/")
async def home():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


# ─── PREDICTION ───────────────────────────────────────────────────────────────

@app.post("/predict")
async def predict_emission(data: PredictionInput):
    if model is None or label_encoder is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        ind_encoded = label_encoder.transform([data.industry_type])[0]
    except Exception:
        ind_encoded = 0

    input_df = pd.DataFrame([[
        data.electricity_kwh,
        data.company_size,
        data.fuel_consumption,
        data.transportation_distance,
        data.renewable_energy_percentage,
        data.number_of_employees,
        ind_encoded,
    ]], columns=[
        "electricity_kwh", "company_size", "fuel_consumption",
        "transportation_distance", "renewable_energy_percentage",
        "number_of_employees", "industry_type_encoded",
    ])

    prediction = float(model.predict(input_df)[0])
    carbon_credits = prediction / 1000
    esg_score = calculate_esg_score(data)
    forecast_next_year = round(prediction * 1.05, 2)

    recommendations = []
    if data.electricity_kwh > 1000:
        recommendations.append(f"Reduce electricity by 15% → save ~{round(prediction * 0.1, 2)} kg CO₂")
    if data.renewable_energy_percentage < 50:
        recommendations.append("Switch to a higher renewable energy mix to cut electricity emissions.")
    if data.fuel_consumption > 500:
        recommendations.append("Electrify vehicle fleet to reduce direct fuel combustion emissions.")

    return {
        "predicted_co2_kg": round(prediction, 2),
        "carbon_credits_required": round(carbon_credits, 3),
        "recommendations": recommendations,
        "feature_importances": feature_importances,
        "esg_score": esg_score,
        "forecast_next_year_kg": forecast_next_year,
    }


# ─── PERSONAL CALCULATOR ──────────────────────────────────────────────────────

@app.post("/calculate_personal")
async def calculate_personal(data: PersonalInput):
    commute_emissions = data.commute_km * 0.2 * 365
    diet_map = {"vegan": 1000, "vegetarian": 1500, "average": 2500, "meat_heavy": 3500, "meat": 3500}
    diet_emissions = diet_map.get(data.diet_type.lower(), 2500)
    flight_emissions = data.flights_year * 500
    yearly_kg = commute_emissions + diet_emissions + flight_emissions

    recommendations = []
    if data.commute_km > 20:
        recommendations.append("Consider carpooling or public transit for your commute.")
    if data.diet_type.lower() in ("average", "meat_heavy", "meat"):
        recommendations.append("A plant-rich diet can significantly reduce your footprint.")
    if data.flights_year > 2:
        recommendations.append("Minimize air travel; use virtual meetings when possible.")
    if not recommendations:
        recommendations.append("Great job keeping your carbon footprint low!")

    return {
        "monthly_co2_kg": round(yearly_kg / 12, 2),
        "yearly_co2_kg": round(yearly_kg, 2),
        "credits_required": round(yearly_kg / 1000, 2),
        "recommendations": recommendations,
    }


# ─── AI NLP RECOMMENDER ───────────────────────────────────────────────────────

@app.post("/recommend_ef")
async def recommend_emission_factor(data: ActivityInput):
    try:
        recommendations = nlp_service.recommend_emission_factor(data.description, top_k=3)
        return {"recommendations": recommendations}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"NLP error: {e}")


# ─── ENVIRONMENTAL DATA ───────────────────────────────────────────────────────

@app.post("/aqi")
async def get_aqi(data: AqiInput):
    lat, lon = await get_coordinates(data.city)
    if lat is None:
        raise HTTPException(status_code=404, detail="City not found")

    aqi, weather = await get_aqi_and_weather(lat, lon)
    if aqi is None:
        raise HTTPException(status_code=500, detail="Could not fetch AQI data")

    aqi_value = int(aqi)
    if aqi_value <= 50:
        status = "Good"
    elif aqi_value <= 100:
        status = "Moderate"
    else:
        status = "Unhealthy"

    return {"city": data.city, "aqi": aqi_value, "status": status, "weather": weather}


@app.get("/industry_stats")
async def get_industry_stats():
    try:
        with open(os.path.join(BASE_DIR, "global_emissions_source.json")) as f:
            stats = json.load(f)
        total = sum(stats.values())
        if total > 0:
            return {k: round((v / total) * 100, 1) for k, v in stats.items()}
        return stats
    except Exception:
        return {"Coal": 42.0, "Oil": 31.0, "Gas": 20.0, "Cement": 5.0, "Flaring": 2.0}


# ─── CHATBOT ──────────────────────────────────────────────────────────────────

@app.post("/chat")
async def chat_bot(data: ChatInput):
    msg = data.message.lower()
    if "reduce" in msg:
        reply = "You can reduce emissions by switching to renewable energy, reducing fuel consumption, and minimizing business travel."
    elif "offset" in msg or "credit" in msg:
        reply = "Carbon offsets let you compensate for emissions by funding environmental projects. Check the Marketplace to buy verified credits!"
    elif "pollution" in msg or "aqi" in msg:
        reply = "You can view real-time AQI and weather data in the AQI section by entering your city."
    else:
        reply = "I'm EcoBot! Ask me about reducing emissions, buying offsets, or checking pollution levels."
    return {"response": reply}


# ─── MARKETPLACE ──────────────────────────────────────────────────────────────

@app.post("/register_seller")
async def register_seller(data: SellerRegistration):
    seller_doc = data.dict()
    seller_doc["is_sold"] = 0
    loop = asyncio.get_running_loop()
    seller_id = await loop.run_in_executor(None, lambda: str(sellers_collection.insert_one(seller_doc).inserted_id))
    return {"message": "Seller registered successfully", "id": seller_id}


@app.get("/offsets")
async def get_offsets():
    loop = asyncio.get_running_loop()
    sellers = await loop.run_in_executor(None, lambda: list(sellers_collection.find().sort("_id", -1)))
    for s in sellers:
        s["id"] = str(s.pop("_id"))
    return sellers


@app.post("/buy_credits")
async def buy_credits(data: PurchaseRequest):
    if data.tons <= 0:
        raise HTTPException(status_code=400, detail="Amount must be positive")
    try:
        oid = ObjectId(data.project_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid project ID")

    seller = sellers_collection.find_one({"_id": oid})
    if not seller:
        raise HTTPException(status_code=404, detail="Project not found")
    if seller.get("is_sold", 0) == 1 or seller.get("quantity_tons", 0) < data.tons:
        raise HTTPException(status_code=400, detail="Not enough credits or already sold out")

    new_qty = seller["quantity_tons"] - data.tons
    sellers_collection.update_one(
        {"_id": oid},
        {"$set": {"quantity_tons": new_qty, "is_sold": 1 if new_qty <= 0 else 0}},
    )

    import time
    return {
        "status": "success",
        "message": f"Purchased {data.tons} tons of carbon credits.",
        "transaction_id": f"TXN-{int(time.time() * 1000)}",
        "total_cost": data.tons * seller.get("price_per_ton", 15),
        "project": data.project_id,
    }
