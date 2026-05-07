
import httpx
import asyncio
import sys

BASE_URL = "http://127.0.0.1:8000"

async def test_endpoints():
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=10.0) as client:
        print(f"🚀 Starting Feature Check on {BASE_URL}...\n")

        # 1. Health/Home
        print("1. Checking Home Page (GET /)...")
        resp = await client.get("/")
        print(f"   Status: {resp.status_code}")
        assert resp.status_code == 200, "Home page failed"

        # 2. Industry Stats
        print("\n2. Checking Industry Stats (GET /industry_stats)...")
        resp = await client.get("/industry_stats")
        print(f"   Status: {resp.status_code}")
        assert resp.status_code == 200
        print(f"   Response: {resp.json()}")

        # 3. Offsets List
        print("\n3. Checking Offsets (GET /offsets)...")
        resp = await client.get("/offsets")
        print(f"   Status: {resp.status_code}")
        assert resp.status_code == 200
        offsets = resp.json()
        print(f"   Found {len(offsets)} offsets")

        # 4. Predict Emission
        print("\n4. Checking Prediction (POST /predict)...")
        payload = {"electricity_kwh": 300.5, "company_size": 1}
        resp = await client.post("/predict", json=payload)
        print(f"   Status: {resp.status_code}")
        assert resp.status_code == 200
        print(f"   Response: {resp.json()}")

        # 5. AQI (Mock or Real)
        print("\n5. Checking AQI (POST /aqi)...")
        payload = {"city": "Berlin"}
        resp = await client.post("/aqi", json=payload)
        print(f"   Status: {resp.status_code}")
        if resp.status_code == 200:
            print(f"   Response: {resp.json()}")
        else:
            print(f"   Failed (might be external API issue): {resp.text}")

        # 6. Personal Calculator
        print("\n6. Checking Personal Calculator (POST /calculate_personal)...")
        payload = {
            "commute_km": 20,
            "diet_type": "average",
            "flights_year": 2
        }
        resp = await client.post("/calculate_personal", json=payload)
        print(f"   Status: {resp.status_code}")
        assert resp.status_code == 200
        print(f"   Response: {resp.json()}")

        # 7. Chat Bot
        print("\n7. Checking Chat Bot (POST /chat)...")
        payloads = [
            {"message": "How do I reduce emissions?"},
            {"message": "Tell me about offset"},
            {"message": "Show pollution map"}
        ]
        for p in payloads:
            resp = await client.post("/chat", json=p)
            print(f"   Input: '{p['message']}' -> Status: {resp.status_code}")
            assert resp.status_code == 200
            print(f"   Bot: {resp.json().get('response')}")

        # 8. Register Seller (DB Write)
        print("\n8. Checking Seller Registration (POST /register_seller)...")
        seller_payload = {
            "name": "Automated Test Seller",
            "city": "Test City",
            "price_per_ton": 15.0,
            "project_type": "Wind",
            "rating": 4.5,
            "quantity_tons": 100
        }
        resp = await client.post("/register_seller", json=seller_payload)
        print(f"   Status: {resp.status_code}")
        assert resp.status_code == 200
        seller_response = resp.json()
        print(f"   Response: {seller_response}")
        test_project_id = seller_response.get("id")

        # 9. Buy Credits
        print("\n9. Checking Purchase (POST /buy_credits)...")
        payload = {"project_id": test_project_id, "tons": 5.5}
        resp = await client.post("/buy_credits", json=payload)
        print(f"   Status: {resp.status_code}")
        assert resp.status_code == 200
        print(f"   Response: {resp.json()}")
        
    print("\n✅ All Features Checked Successfully!")

if __name__ == "__main__":
    try:
        asyncio.run(test_endpoints())
    except Exception as e:
        print(f"\n❌ Test Failed: {e}")
        sys.exit(1)
