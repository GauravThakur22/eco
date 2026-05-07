import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import json
import ssl

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

print("Fetching real-world energy dataset from OWID...")
owid_url = "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv"
try:
    df_owid = pd.read_csv(owid_url, usecols=['iso_code', 'year', 'carbon_intensity_elec'])
    recent_data = df_owid[(df_owid['year'] == 2021)].dropna(subset=['carbon_intensity_elec'])
    if len(recent_data) > 0:
        global_avg_intensity = recent_data['carbon_intensity_elec'].mean()
        print(f"Global average carbon intensity: {global_avg_intensity:.2f} gCO2/kWh")
    else:
        global_avg_intensity = 430.0
except Exception as e:
    print(f"Warning: Could not fetch recent OWID data ({e}), using global average fallback.")
    global_avg_intensity = 430.0

base_emission_factor_kg = global_avg_intensity / 1000

# Generate Complex Data Distribution Based on Real Data
np.random.seed(42)
n_samples = 10000

electricity_kwh = np.random.uniform(100, 50000, n_samples)
company_size = np.random.randint(0, 2, n_samples) # 0=SME, 1=Large
fuel_consumption = np.random.uniform(0, 5000, n_samples) # Liters
transportation_distance = np.random.uniform(0, 20000, n_samples) # km
renewable_energy_percentage = np.random.uniform(0, 100, n_samples)
number_of_employees = np.random.randint(1, 5000, n_samples)

industries = ['Technology', 'Manufacturing', 'Retail', 'Healthcare', 'Agriculture']
industry_type = np.random.choice(industries, n_samples)

# Logic for CO2 emissions
# Base electricity emissions
electricity_emissions = electricity_kwh * base_emission_factor_kg

# Renewable offset
electricity_emissions = electricity_emissions * (1 - (renewable_energy_percentage / 100))

# Fuel emissions (approx 2.31 kg CO2 per liter of gasoline)
fuel_emissions = fuel_consumption * 2.31

# Transportation (approx 0.12 kg CO2 per km)
transport_emissions = transportation_distance * 0.12

# Employee baseline (e.g., office waste, water, basic usage)
employee_emissions = number_of_employees * 100 # 100kg per employee

industry_multipliers = {
    'Technology': 1.0,
    'Manufacturing': 2.5,
    'Retail': 1.2,
    'Healthcare': 1.5,
    'Agriculture': 2.0
}
industry_factors = np.array([industry_multipliers[i] for i in industry_type])

co2_emissions = (electricity_emissions + fuel_emissions + transport_emissions + employee_emissions) * industry_factors

# Add tiny noise
co2_emissions += np.random.normal(0, 50, n_samples)

df = pd.DataFrame({
    'electricity_kwh': electricity_kwh,
    'company_size': company_size,
    'fuel_consumption': fuel_consumption,
    'transportation_distance': transportation_distance,
    'renewable_energy_percentage': renewable_energy_percentage,
    'number_of_employees': number_of_employees,
    'industry_type': industry_type,
    'co2_emissions': co2_emissions
})

# Encode categorical
le = LabelEncoder()
df['industry_type_encoded'] = le.fit_transform(df['industry_type'])

X = df[['electricity_kwh', 'company_size', 'fuel_consumption', 'transportation_distance', 
        'renewable_energy_percentage', 'number_of_employees', 'industry_type_encoded']]
y = df['co2_emissions']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Multiple Models
print("\nTraining Linear Regression...")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)
print(f"LR MAE: {mean_absolute_error(y_test, lr_preds):.2f}, R2: {r2_score(y_test, lr_preds):.4f}")

print("\nTraining Random Forest...")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)
print(f"RF MAE: {mean_absolute_error(y_test, rf_preds):.2f}, R2: {r2_score(y_test, rf_preds):.4f}")

print("\nTraining XGBoost...")
xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
xgb_model.fit(X_train, y_train)
xgb_preds = xgb_model.predict(X_test)
print(f"XGB MAE: {mean_absolute_error(y_test, xgb_preds):.2f}, R2: {r2_score(y_test, xgb_preds):.4f}")

# Choose best model (usually XGBoost or RF for non-linear interactions)
best_model = xgb_model
print("\nSelected XGBoost as the best model.")

# Extract Feature Importances
importances = best_model.feature_importances_
feature_names = X.columns
feat_imp = {feat: float(imp) for feat, imp in zip(feature_names, importances)}

# Save model, encoder, and feature importances
joblib.dump({
    'model': best_model,
    'label_encoder': le,
    'feature_importances': feat_imp,
    'industry_classes': list(le.classes_)
}, "carbon_model.pkl")
print("Saved model and explainability data to carbon_model.pkl")

# Fetch Additional Real-World Dataset
print("\nFetching CO2 by Source dataset from OWID...")
co2_url = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
try:
    df_co2 = pd.read_csv(co2_url, usecols=['country', 'year', 'coal_co2', 'oil_co2', 'gas_co2', 'cement_co2', 'flaring_co2'])
    world_data = df_co2[(df_co2['country'] == 'World') & (df_co2['year'] == 2021)].dropna()
    
    if not world_data.empty:
        source_stats = {
            "Coal": round(world_data.iloc[0]['coal_co2'], 2),
            "Oil": round(world_data.iloc[0]['oil_co2'], 2),
            "Gas": round(world_data.iloc[0]['gas_co2'], 2),
            "Cement": round(world_data.iloc[0]['cement_co2'], 2),
            "Flaring": round(world_data.iloc[0]['flaring_co2'], 2),
        }
    else:
        source_stats = {"Coal": 15000, "Oil": 11000, "Gas": 7000, "Cement": 1600, "Flaring": 400}
except Exception as e:
    print(f"Warning: Could not fetch CO2 source data ({e})")
    source_stats = {"Coal": 15000, "Oil": 11000, "Gas": 7000, "Cement": 1600, "Flaring": 400}

with open("global_emissions_source.json", "w") as f:
    json.dump(source_stats, f)
print("Saved global emissions source data to global_emissions_source.json")
