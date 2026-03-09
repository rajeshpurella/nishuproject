import json
import os
import math

# Load Database
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, 'data', 'nutrition_database.json')

def load_nutrition_data():
    try:
        with open(DB_PATH, 'r') as f:
            raw = json.load(f)
    except FileNotFoundError:
        print(f"Error: {DB_PATH} not found.")
        return {}, {}

    # Build normalized (lowercase, underscores) key -> original key mapping for lookup
    normalized_to_original = {}
    for key in raw:
        clean = (key or "").strip().lower().replace(" ", "_")
        normalized_to_original[clean] = key
    return raw, normalized_to_original


NUTRITION_DB, NUTRITION_DB_NORMALIZED = load_nutrition_data()

# Degradation Rules (Daily Loss %)
DEGRADATION_RATES = {
    "vitamin_c": 0.05,      # 4-5%
    "vitamin_a": 0.02,      # 1-2%
    "vitamin_b": 0.02,      # 1-2%
    "protein": 0.005,       # <1%
    "carbohydrates": 0.005, # <1%
    "fiber": 0.0,
    "calcium": 0.0,
    "iron": 0.0,
    "potassium": 0.0
}

def calculate_nutrition(food_name, days_stored):
    """
    Calculates current nutrition based on food name and degradation rules.
    Lookup is case-insensitive; keys are normalized to lowercase with underscores.
    Returns dict with status/data. Safe fallback: "Data not available" when no match.
    """
    if not food_name or not NUTRITION_DB:
        return {
            "status": "no_data",
            "message": "Nutrition data not available for this class."
        }

    predicted_class_clean = (food_name or "").strip().lower().replace(" ", "_")
    original_key = NUTRITION_DB_NORMALIZED.get(predicted_class_clean)
    if original_key is None:
        return {
            "status": "no_data",
            "message": "Nutrition data not available for this class."
        }

    original_nutrients = NUTRITION_DB[original_key]
    current_nutrients = {}

    for nutrient, value in original_nutrients.items():
        # Normalize key for rate lookup
        key = nutrient.lower().replace(" ", "_")
        
        # Determine rate
        rate = DEGRADATION_RATES.get(key, 0.0)
        
        # Calculate degradation: V_t = V_0 * (1 - r)^t
        degraded_value = value * ((1 - rate) ** days_stored)
        current_nutrients[nutrient] = round(degraded_value, 2)

    # Determine Freshness
    initial_vit_c = original_nutrients.get("vitamin_c", 1)
    current_vit_c = current_nutrients.get("vitamin_c", 0)
    
    if days_stored > 12: # Slightly relaxed for demo
        freshness = ("Spoiled", "danger")
    elif days_stored > 5:
        freshness = ("Edible", "warning")
    else:
        freshness = ("Fresh", "success")

    return {
        "status": "success",
        "original": original_nutrients,
        "remaining": current_nutrients,
        "freshness": freshness,
        "shelf_life": 12
    }
