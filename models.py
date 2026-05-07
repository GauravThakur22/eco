from pydantic import BaseModel
from typing import Optional

class PredictionInput(BaseModel):
    electricity_kwh: float
    company_size: int               # 0 = SME, 1 = Large
    fuel_consumption: float = 0.0
    transportation_distance: float = 0.0
    renewable_energy_percentage: float = 0.0
    industry_type: str = "Technology"
    number_of_employees: int = 10

class AqiInput(BaseModel):
    city: str

class SellerRegistration(BaseModel):
    name: str
    city: str
    price_per_ton: float
    project_type: str
    rating: float
    quantity_tons: float = 1.0

class PersonalInput(BaseModel):
    commute_km: float
    diet_type: str
    flights_year: int

class ChatInput(BaseModel):
    message: str

class PurchaseRequest(BaseModel):
    project_id: str
    tons: float

class TargetEmissionInput(BaseModel):
    current_prediction: PredictionInput
    target_co2_kg: float

class ActivityInput(BaseModel):
    description: str
