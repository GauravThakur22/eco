import asyncio
import httpx

# Shared async HTTP client — reused across all external API calls
_http_client: httpx.AsyncClient | None = None

def get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(timeout=10.0)
    return _http_client

async def get_coordinates(city_name: str):
    try:
        client = get_http_client()
        params = {"name": city_name, "count": 1, "language": "en", "format": "json"}
        response = await client.get("https://geocoding-api.open-meteo.com/v1/search", params=params)
        data = response.json()
        if "results" in data and data["results"]:
            r = data["results"][0]
            return r["latitude"], r["longitude"]
    except Exception as e:
        print(f"Error fetching coordinates: {e}")
    return None, None

async def get_aqi_data(lat: float, lon: float):
    try:
        client = get_http_client()
        params = {"latitude": lat, "longitude": lon, "current": "us_aqi", "timezone": "auto"}
        response = await client.get("https://air-quality-api.open-meteo.com/v1/air-quality", params=params)
        data = response.json()
        if "current" in data:
            return data["current"]["us_aqi"]
    except Exception as e:
        print(f"Error fetching AQI: {e}")
    return None

async def get_weather_data(lat: float, lon: float):
    try:
        client = get_http_client()
        params = {"latitude": lat, "longitude": lon, "current_weather": True}
        response = await client.get("https://api.open-meteo.com/v1/forecast", params=params)
        data = response.json()
        if "current_weather" in data:
            return data["current_weather"]
    except Exception as e:
        print(f"Error fetching weather: {e}")
    return None

async def get_aqi_and_weather(lat: float, lon: float):
    """Fetch AQI and weather concurrently instead of sequentially."""
    aqi, weather = await asyncio.gather(
        get_aqi_data(lat, lon),
        get_weather_data(lat, lon)
    )
    return aqi, weather

def calculate_esg_score(data) -> int:
    score = 100
    if data.renewable_energy_percentage < 20:
        score -= 20
    elif data.renewable_energy_percentage < 50:
        score -= 10
    if data.fuel_consumption > 1000:
        score -= 15
    if data.electricity_kwh > 5000:
        score -= 10
    return max(0, min(100, score))
