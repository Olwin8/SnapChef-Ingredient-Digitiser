import os
import cv2
import numpy as np
from ultralytics import YOLO
from flask import Flask, request, jsonify
from flask_cors import CORS
import traceback

# ============================================================
# INIT FLASK
# ============================================================
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# ============================================================
# LOAD MODEL (ONCE)
# ============================================================
# Look for model in the same directory, or use environment variable
MODEL_PATH = os.getenv('MODEL_PATH', 'best.pt')

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

model = YOLO(MODEL_PATH)
print(f"✅ YOLO model loaded from {MODEL_PATH}")

# ============================================================
# API ENDPOINTS
# ============================================================
@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'message': 'SnapChef model is running'})

@app.route('/api/predict/fridge', methods=['POST'])
def fridge_predict():
    """Endpoint for fridge photo detection."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    try:
        # Read image bytes
        image_bytes = file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({'error': 'Could not decode image'}), 400

        # Run inference
        results = model(img)

        # Parse detections
        detections = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                detections.append({
                    'class': model.names[cls_id],
                    'confidence': round(conf, 3),
                    'bbox': [round(x, 1) for x in [x1, y1, x2, y2]]
                })

        return jsonify({
            'detections': detections,
            'count': len(detections)
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# ============================================================
# SERVE REACT FRONTEND (OPTIONAL – IF YOU WANT ALL-IN-ONE)
# ============================================================
# If you want to serve a built React frontend from a 'dist' folder,
# uncomment the lines below. Otherwise, the backend API only runs here.

# from flask import send_from_directory
# @app.route('/', defaults={'path': ''})
# @app.route('/<path:path>')
# def serve_react(path):
#     static_dir = os.path.join(os.path.dirname(__file__), 'dist')
#     if path and os.path.exists(os.path.join(static_dir, path)):
#         return send_from_directory(static_dir, path)
#     return send_from_directory(static_dir, 'index.html')

# ============================================================
# RUN THE APP
# ============================================================
if __name__ == '__main__':
    # Use PORT environment variable (Render sets this automatically)
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)