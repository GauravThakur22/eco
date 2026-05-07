import json
import os
# Initialize the embedding model (lightweight and runs locally)
model = None
index = None
dataset = []

# Generate a realistic synthetic dataset of Emission Factors
EMISSION_FACTORS = [
    {"id": "EF001", "category": "Stationary Combustion", "description": "Natural gas combustion for office heating or industrial boilers", "factor": 2.02, "unit": "kg CO2e per m3"},
    {"id": "EF002", "category": "Stationary Combustion", "description": "Diesel fuel combustion for backup generators", "factor": 2.68, "unit": "kg CO2e per liter"},
    {"id": "EF003", "category": "Mobile Combustion", "description": "Gasoline used in company-owned passenger vehicles (cars)", "factor": 2.31, "unit": "kg CO2e per liter"},
    {"id": "EF004", "category": "Mobile Combustion", "description": "Diesel used in heavy-duty delivery trucks", "factor": 2.68, "unit": "kg CO2e per liter"},
    {"id": "EF005", "category": "Purchased Electricity", "description": "Grid electricity consumption in the US (average)", "factor": 0.38, "unit": "kg CO2e per kWh"},
    {"id": "EF006", "category": "Purchased Electricity", "description": "Grid electricity consumption in Europe (average)", "factor": 0.23, "unit": "kg CO2e per kWh"},
    {"id": "EF007", "category": "Business Travel", "description": "Short-haul domestic flights (economy class)", "factor": 0.15, "unit": "kg CO2e per passenger-km"},
    {"id": "EF008", "category": "Business Travel", "description": "Long-haul international flights (economy class)", "factor": 0.11, "unit": "kg CO2e per passenger-km"},
    {"id": "EF009", "category": "Business Travel", "description": "Hotel stays per night for business trips", "factor": 15.2, "unit": "kg CO2e per night"},
    {"id": "EF010", "category": "Employee Commuting", "description": "Commuting via public transit (bus or train)", "factor": 0.05, "unit": "kg CO2e per passenger-km"},
    {"id": "EF011", "category": "Capital Goods", "description": "Purchased laptops, computers, and IT equipment", "factor": 350.0, "unit": "kg CO2e per unit"},
    {"id": "EF012", "category": "Waste", "description": "General office waste sent to landfill", "factor": 0.45, "unit": "kg CO2e per kg of waste"},
    {"id": "EF013", "category": "Waste", "description": "Recycled paper and cardboard waste", "factor": 0.02, "unit": "kg CO2e per kg of waste"},
    {"id": "EF014", "category": "Upstream Transport", "description": "Ocean freight shipping of goods", "factor": 0.01, "unit": "kg CO2e per ton-km"},
    {"id": "EF015", "category": "Upstream Transport", "description": "Air freight shipping of goods", "factor": 1.25, "unit": "kg CO2e per ton-km"},
    {"id": "EF016", "category": "Cloud Computing", "description": "AWS/Azure/GCP cloud server hosting and data storage", "factor": 0.003, "unit": "kg CO2e per GB stored/processed"},
    {"id": "EF017", "category": "Purchased Goods", "description": "Office supplies, paper, and stationary", "factor": 0.95, "unit": "kg CO2e per kg purchased"},
    {"id": "EF018", "category": "Water Supply", "description": "Municipal water supply and treatment", "factor": 0.34, "unit": "kg CO2e per cubic meter"}
]

def load_nlp_model():
    global model, index, dataset
    import faiss
    from sentence_transformers import SentenceTransformer
    
    print("Loading Sentence Transformer model for EF Recommender...")
    # all-MiniLM-L6-v2 is fast and highly effective for semantic search
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Prepare data for vectorization
    dataset = EMISSION_FACTORS
    texts = [f"{item['category']}: {item['description']}" for item in dataset]
    
    # Generate embeddings
    print("Vectorizing emission factors database...")
    embeddings = model.encode(texts, convert_to_numpy=True)
    
    # Create FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    print(f"FAISS index created with {index.ntotal} emission factors.")

def recommend_emission_factor(user_query: str, top_k: int = 3):
    global model, index, dataset
    import faiss
    
    if model is None or index is None:
        raise RuntimeError("NLP model is not loaded yet.")
        
    # Vectorize user query
    query_vector = model.encode([user_query], convert_to_numpy=True)
    
    # Search the index
    distances, indices = index.search(query_vector, top_k)
    
    results = []
    for i in range(top_k):
        idx = indices[0][i]
        dist = float(distances[0][i])
        
        # We can calculate a confidence score (heuristic based on distance)
        # For L2 distance in MiniLM, smaller is better (usually 0 to 2 for normalized)
        # We'll just provide a qualitative match percentage
        confidence = max(0.0, min(100.0, 100 - (dist * 50)))
        
        match = dataset[idx].copy()
        match["confidence_score"] = round(confidence, 1)
        results.append(match)
        
    return results
