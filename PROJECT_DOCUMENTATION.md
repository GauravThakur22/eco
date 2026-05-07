# Carbon Decision Support System & Predictor

## 1. Project Overview
The Carbon Emission Project is an enterprise-grade Decision Support System designed to track, predict, and offset carbon emissions. With advanced machine learning analytics (XGBoost), live environmental tracking (AQI/Weather), and dynamic UI built with Streamlit, the platform provides businesses with highly customized recommendations and ESG (Environmental, Social, and Governance) scores to aid in achieving Net Zero goals. It includes an interactive dashboard and a carbon offset marketplace.

## 2. Technology Stack
- **Backend:** Python, FastAPI, Uvicorn
- **Database:** MongoDB (Local/Cloud, DB: `carbondb`)
- **Machine Learning:** XGBoost, Scikit-learn, Pandas, Joblib
- **Frontend Dashboard:** Streamlit, Plotly, HTML/CSS (Legacy support)
- **External APIs:** HTTPX for async data fetching (Open-Meteo)
- **Security:** JWT Authentication (OAuth2, Passlib, Bcrypt)
- **Report Generation:** FPDF for dynamic PDF reports

## 3. Project Structure
- **`main.py`**: The core FastAPI application containing all API routes, MongoDB connections, authentication, and machine learning inference.
- **`services.py`**: Helper functions for external API calls, ESG score calculation, password hashing, JWT generation, and PDF report creation.
- **`models.py`**: Pydantic data validation models for APIs (including new `UserCreate`, `Token`, and complex inputs).
- **`train_model.py`**: Advanced machine learning script that trains Linear Regression, Random Forest, and XGBoost models on a synthesized global dataset, selecting the best model and exporting feature importances.
- **`dashboard/app.py`**: The dynamic Streamlit frontend application providing the user interface, analytics visualization, and marketplace.
- **`render.yaml`**: Configuration file for deploying the backend and frontend to Render/AWS.
- **`requirements.txt`**: List of Python dependencies.
- **`carbon_model.pkl`**: Serialized XGBoost model, label encoder, and feature importance dictionary.

## 4. Machine Learning Engine
- **Purpose:** Predicts comprehensive CO2 emissions and provides Explainable AI (XAI) feature importances.
- **Data Inputs:** Electricity (kWh), company size, fuel consumption, transportation distance, renewable energy %, number of employees, and industry type.
- **Algorithm:** XGBoost Regressor (selected automatically over Linear Regression and Random Forest due to high R2 Score).
- **Explainability:** Feature importance arrays are generated to show users exactly which business activities drive the most emissions.
- **Artifacts:** `carbon_model.pkl` contains the `XGBRegressor` instance along with mapping objects.

## 5. Key Features & Endpoints
- **Authentication:** Secure `/register` and `/login` (JWT Bearer) flow.
- **Advanced Prediction (`/predict`):** Analyzes 7 parameters, returns predicted emissions, required offset credits, an ESG Score (0-100), forecasting data, explainability features, and highly targeted strategic recommendations.
- **Report Generation (`/generate_report`):** Compiles the analysis into a downloadable PDF document using FPDF.
- **Optimization (`/optimize`):** Calculates minimal reductions required to meet target goals.
- **Live Environmental Data (`/aqi`):** Fetches real-time AQI and live weather via Open-Meteo.
- **Marketplace (`/offsets`, `/buy_credits`, `/register_seller`):** Endpoints to list eco-projects and simulate purchasing credits.

## 6. External APIs Used
- **Open-Meteo Geocoding API:** `https://geocoding-api.open-meteo.com/v1/search`
- **Open-Meteo Air Quality & Weather API:** `https://air-quality-api.open-meteo.com/v1/air-quality` and `v1/forecast`
- **OWID Datasets:** For base carbon intensity validation.

## 7. Database Architecture (MongoDB)
- **Database:** `carbondb`
- **Collections:**
  - `users`: Stores registered users with bcrypt hashed passwords.
  - `carbon_offset_sellers`: Stores marketplace projects with ratings, pricing, and availability.

## 8. Deployment and Execution
### Running Locally
1. **Prerequisites:** Python 3.10+ and MongoDB running on `localhost:27017`.
2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Train the Advanced Model:**
   ```bash
   python train_model.py
   ```
4. **Start the FastAPI Backend:**
   ```bash
   uvicorn main:app --reload --port 8000
   ```
5. **Start the Streamlit Dashboard (In a new terminal):**
   ```bash
   streamlit run dashboard/app.py
   ```

### Cloud Deployment (Render/AWS)
The project includes a `render.yaml` file defining two separate web services:
- **carbon-backend:** Runs `uvicorn` on port `$PORT`.
- **carbon-frontend:** Runs `streamlit run` communicating with the backend.

## 9. Appendices
### Appendix A: Explainable AI
Feature importance maps directly to Streamlit visualizations, helping faculty and stakeholders understand the model's transparency.
### Appendix B: Recommendation Logic
The system's recommendation engine acts dynamically based on specific input parameters (e.g., if renewable % is < 50, it triggers specific transition advice).
