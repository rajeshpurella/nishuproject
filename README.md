# 🥗 Real-Time Camera-Based Image Nutrition Analysis System

**A Computer Vision Project for Freshness & Nutrition Estimation using MobileNetV2**

---

## 🚀 Project Overview
This system uses a **Live Webcam Feed** to identify 15 types of fresh vegetables and estimate their nutritional content in real-time. It leverages **Deep Learning (CNN)** for classification and a **Scientific Rule-Based Engine** for nutrition estimation.

### 🔑 Key Features
- **Live Camera Input**: No file uploads. Real-time scanning.
- **Deep Learning Core**: Uses **MobileNetV2** (Transfer Learning) to identify 15 distinct vegetables.
- **Scientific Estimation**: Calculates Vitamin C, A, B, and Protein loss over time using degradation formulas.
- **Graceful Handling**: Provides nutrition data for supported vegetables and informative warnings for others.

---

## 🛠️ Technology Stack
- **Backend**: Python, Flask
- **Computer Vision**: OpenCV (`cv2`) for video streaming
- **AI/ML**: TensorFlow/Keras (MobileNetV2), NumPy
- **Frontend**: HTML5, Bootstrap 5, Jinja2
- **Data**: JSON Database

---

## 🥬 Supported Classes (15) for Detection
The model is trained to recognize:
1. Bean
2. Bitter_Gourd
3. Bottle_Gourd
4. Brinjal
5. Broccoli
6. Cabbage
7. Capsicum
8. Carrot
9. Cauliflower
10. Cucumber
11. Papaya
12. Potato
13. Pumpkin
14. Radish
15. Tomato

> **Note**: Nutrition data is currently available for: **Tomato, Potato, Carrot, Brinjal, Capsicum, Cabbage, Onion, Okra**. Other vegetables will show a "Data not available" message.

---

## 🧪 How It Works (Viva Explanations)

### 1. Why use a CNN (MobileNetV2)?
> **Q: Why not use simple image processing?**
> **A:** Simple processing (color/shape) fails with varying lighting. CNNs learn complex features (textures, patterns) to robustly identify vegetables. **MobileNetV2** is lightweight and fast, making it ideal for real-time applications.

### 2. Why Camera Input?
> **Q: Why not upload files?**
> **A:** Real-world applications (supermarkets, smart fridges) require instant scanning. This system simulates that environment using OpenCV.

### 3. How is Nutrition Calculated?
> **Q: Is this a chemical lab test?**
> **A:** No. This is an **Estimation System**. We use a known database of initial values and apply scientific degradation rates (e.g., Vitamin C loses 4-5% per day). It provides a *guideline* rather than a lab result.

---

## ⚙️ Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model**:
   *Ensure you have images in `dataset/train` for all 15 classes!*
   ```bash
   python train_cnn.py
   ```
   *This creates `model/food_classifier.h5` and `model/class_indices.json`.*

3. **Run the Application**:
   ```bash
   python -m app.app
   ```

4. **Access**:
   Open browser at `http://localhost:5000`

---

## 📂 Folder Structure
```
Nishu project/
├── app/
│   ├── app.py                # Main Flask Server
│   ├── camera.py             # OpenCV Video Capture
│   ├── cnn_model.py          # AI Prediction Logic
│   ├── nutrition_engine.py   # Nutrition Math Logic
│   └── templates/            # HTML UI
├── data/
│   └── nutrition_database.json # Nutrient Data
├── dataset/
│   └── train/                # Training Images (15 Classes)
├── model/                    # Saved .h5 Model & Indices
├── train_cnn.py              # Training Script
└── requirements.txt
```
