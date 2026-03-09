import numpy as np
import os
import cv2
import json
from tensorflow.keras.models import load_model

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "food_classifier.h5")
INDICES_PATH = os.path.join(BASE_DIR, "model", "class_indices.json")
IMG_SIZE = (224, 224)

# Load Class Names Dynamically
CLASS_NAMES = []

model = None

def load_nutrition_model():
    """Loads the model and class indices if not already loaded."""
    global model, CLASS_NAMES
    
    # Load Class Indices only from class_indices.json (source of truth); do not hardcode
    if not CLASS_NAMES:
        if os.path.exists(INDICES_PATH):
            try:
                with open(INDICES_PATH, 'r') as f:
                    indices = json.load(f)
                sorted_indices = sorted(indices.items(), key=lambda item: item[1])
                CLASS_NAMES = [item[0] for item in sorted_indices]
                print(f"Loaded {len(CLASS_NAMES)} classes from {INDICES_PATH}")
            except Exception as e:
                print(f"Error loading class indices: {e}")
        else:
            print(f"Warning: {INDICES_PATH} not found. CLASS_NAMES will be empty; predictions will be Unknown.")

    if model is None:
        if not os.path.exists(MODEL_PATH):
            print(f"Warning: Model not found at {MODEL_PATH}.")
            return None
        print(f"Loading model from {MODEL_PATH}...")
        try:
            model = load_model(MODEL_PATH)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            return None
    return model

def predict_frame(img_array):
    """
    Predicts class from a raw image frame (numpy array from OpenCV).
    Args:
        img_array: Numpy array (BGR from OpenCV)
    Returns:
        (class_name, confidence_score)
    """
    model = load_nutrition_model()
    if model is None:
        return None, 0.0

    try:
        # 1. Preprocessing: EXACTLY MATCH train_cnn.py
        # Convert BGR (OpenCV default) to RGB
        img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
        
        # Resize to Target Size (224, 224)
        img_resized = cv2.resize(img_rgb, IMG_SIZE)
        
        # Rescale Normalization (1./255)
        img_batch = np.expand_dims(img_resized, axis=0)
        img_batch = img_batch.astype('float32') / 255.0
        
        # 2. Model Prediction
        predictions = model.predict(img_batch, verbose=0)
        probs = np.array(predictions).flatten()

        predicted_index = int(np.argmax(probs))
        confidence = float(np.max(probs))

        # Confidence threshold: treat low confidence as Unknown
        if confidence < 0.60:
            print(f"[INFO] Low confidence ({confidence:.2f}). Returning Unknown.")
            return "Unknown", confidence

        # Validate index range (CLASS_NAMES from class_indices.json sorted by index)
        if 0 <= predicted_index < len(CLASS_NAMES):
            predicted_class = CLASS_NAMES[predicted_index]
        else:
            print(f"[INFO] predicted_index {predicted_index} out of range [0, {len(CLASS_NAMES)}).")
            predicted_class = "Unknown"

        return predicted_class, confidence

    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        return None, 0.0
