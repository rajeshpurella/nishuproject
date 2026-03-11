import os
import sys
import cv2
import numpy as np
from PIL import Image

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, render_template, Response, request, redirect, url_for, flash
from app.camera import VideoCamera
from app.cnn_model import predict_frame, load_nutrition_model
from app.nutrition_engine import calculate_nutrition

app = Flask(__name__)
app.secret_key = "super_secret_key_viva_project"

# Global Camera Instance
camera = None

# Configure Uploads
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_camera():
    global camera
    if camera is None:
        try:
            camera = VideoCamera()
        except RuntimeError:
            print("Error: Could not start camera.")
            return None
    return camera

@app.route('/')
def index():
    return render_template('index.html')

def gen_frames(camera_obj):
    """Video streaming generator function."""
    while True:
        try:
            frame_bytes, _ = camera_obj.get_frame()
            if frame_bytes:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        except Exception as e:
            print(f"Error in video stream: {e}")
            break

@app.route('/video_feed')
def video_feed():
    """Video streaming route. Put this in the src attribute of an img tag."""
    cam = get_camera()
    if not cam:
        return "Camera Error", 500
    return Response(gen_frames(cam), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/capture', methods=['POST'])
def capture():
    """Captures the current frame and processes it."""
    cam = get_camera()
    if not cam:
        flash("Camera not available.")
        return redirect(url_for('index'))

    # Get Single Frame
    image_array = cam.get_image()
    
    if image_array is None:
        flash("Failed to capture image.")
        return redirect(url_for('index'))

    # Get Days (simulated input)
    try:
        days = int(request.form.get('days', 1))
    except ValueError:
        days = 1

    # Predict
    predicted_class, confidence = predict_frame(image_array)
    
    if not predicted_class:
        flash("Detection failed. Is the model trained?")
        return redirect(url_for('index'))

    # Save the captured image for display on the result page
    filename = "capture_latest.jpg"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    cv2.imwrite(filepath, image_array)

    # Calculate Nutrition
    nutrition_report = calculate_nutrition(predicted_class, days)
    
    # Render Result (use empty dicts when no nutrition data to avoid template errors)
    return render_template(
        'result.html',
        food_name=predicted_class,
        confidence=round(confidence * 100, 2),
        nutrition_available=(nutrition_report.get('status') == 'success'),
        nutrients=nutrition_report.get('remaining') or {},
        original_nutrients=nutrition_report.get('original') or {},
        freshness_status=nutrition_report.get('freshness', ("N/A", "secondary"))[0],
        freshness_color=nutrition_report.get('freshness', ("N/A", "secondary"))[1],
        days_stored=days,
        image_path=url_for('static', filename='uploads/' + filename)
    )

@app.route('/predict_upload', methods=['POST'])
def predict_upload():
    """Predicts nutrition from an uploaded image."""
    if 'file' not in request.files:
        flash("No file part")
        return redirect(url_for('index'))
    
    file = request.files['file']
    if file.filename == '':
        flash("No selected file")
        return redirect(url_for('index'))

    if file and allowed_file(file.filename):
        filename = "upload_latest.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Read image using Pillow to avoid cv2.imread issues
        try:
            pil_img = Image.open(filepath).convert("RGB")
            image_array = np.array(pil_img)[:, :, ::-1]  # convert RGB -> BGR for model consistency
        except Exception:
            image_array = None
        if image_array is None:
            flash("Failed to read image.")
            return redirect(url_for('index'))

        # Get Days
        try:
            days = int(request.form.get('days', 1))
        except ValueError:
            days = 1

        # Predict
        predicted_class, confidence = predict_frame(image_array)

        if not predicted_class:
            flash("Detection failed.")
            return redirect(url_for('index'))

        # Calculate Nutrition
        nutrition_report = calculate_nutrition(predicted_class, days)

        return render_template(
            'result.html',
            food_name=predicted_class,
            confidence=round(confidence * 100, 2),
            nutrition_available=(nutrition_report.get('status') == 'success'),
            nutrients=nutrition_report.get('remaining') or {},
            original_nutrients=nutrition_report.get('original') or {},
            freshness_status=nutrition_report.get('freshness', ("N/A", "secondary"))[0],
            freshness_color=nutrition_report.get('freshness', ("N/A", "secondary"))[1],
            days_stored=days,
            image_path=url_for('static', filename='uploads/' + filename)
        )

    flash("Invalid file type.")
    return redirect(url_for('index'))

@app.route('/close_camera')
def close_camera():
    global camera
    if camera:
        del camera
        camera = None
    return redirect(url_for('index'))

if __name__ == '__main__':
    print("Starting AI Nutrition System...")
    load_nutrition_model()
    app.run(host='0.0.0.0', port=5000, debug=True)
