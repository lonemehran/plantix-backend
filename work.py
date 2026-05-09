from flask import Flask, request, jsonify, render_template
import os
import numpy as np
from PIL import Image
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# --- CONFIG ---
UPLOAD_FOLDER = "uploads"
MODEL_PATH_H5 = "best_model.h5"
MODEL_PATH_ONNX = "best_model.onnx"
IMAGE_SIZE_H5 = (256, 256)
IMAGE_SIZE_ONNX = (224, 224)
CLASS_NAMES_H5 = ['APPLE ROT LEAVES', 'HEALTHY LEAVES', 'LEAF BLOTCH', 'SCAB LEAVES']
CLASS_NAMES_ONNX = ["Apple Scab", "Apple Rot", "Healthy", "Leaf Blotch"]

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- LOAD MODEL (or run in demo mode) ---
model_type = None
model_tf = None
session_onnx = None
input_name_onnx = None

if os.path.exists(MODEL_PATH_H5):
    import tensorflow as tf
    print(f"Loading TensorFlow model from {MODEL_PATH_H5}...")
    model_tf = tf.keras.models.load_model(MODEL_PATH_H5)
    model_type = "h5"
    print("TensorFlow model loaded successfully!")
elif os.path.exists(MODEL_PATH_ONNX):
    import onnxruntime as ort
    print(f"Loading ONNX model from {MODEL_PATH_ONNX}...")
    session_onnx = ort.InferenceSession(MODEL_PATH_ONNX)
    input_name_onnx = session_onnx.get_inputs()[0].name
    model_type = "onnx"
    print(f"ONNX model loaded! Input: {input_name_onnx}, Shape: {session_onnx.get_inputs()[0].shape}")
else:
    print("[WARNING] No model found (best_model.h5 or best_model.onnx) - running in DEMO MODE")
    print("   Drop best_model.h5 or best_model.onnx in this folder to enable real predictions")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    # Save uploaded file
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    try:
        if model_type == "h5":
            # --- TENSORFLOW MODEL PREDICTION ---
            img = Image.open(path).convert("RGB")
            img = img.resize(IMAGE_SIZE_H5)
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            prediction = model_tf.predict(img_array, verbose=0)
            predicted_index = int(np.argmax(prediction))
            confidence = round(float(np.max(prediction)) * 100, 2)
            disease = CLASS_NAMES_H5[predicted_index]

        elif model_type == "onnx":
            # --- ONNX MODEL PREDICTION ---
            img = Image.open(path).convert("RGB")
            img = img.resize(IMAGE_SIZE_ONNX)
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            predictions = session_onnx.run(None, {input_name_onnx: img_array})
            output = predictions[0][0]
            predicted_index = int(np.argmax(output))
            confidence = round(float(output[predicted_index]) * 100, 2)
            disease = CLASS_NAMES_ONNX[predicted_index]

        else:
            # --- DEMO MODE (fake prediction) ---
            predicted_index = np.random.randint(0, len(CLASS_NAMES_ONNX))
            disease = CLASS_NAMES_ONNX[predicted_index]
            confidence = round(np.random.uniform(75, 99), 2)

        return jsonify({
            "disease": disease,
            "confidence": confidence
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(port=5004, debug=True)