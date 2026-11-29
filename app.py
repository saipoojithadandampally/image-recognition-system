"""
Image Recognition System
-------------------------
Flask web app that lets users upload an image and get real-time
object/scene predictions using a pretrained Keras CNN (MobileNetV2),
with OpenCV used for image preprocessing.
"""

import os
import uuid

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
UPLOAD_FOLDER = os.path.join("static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp"}
IMG_SIZE = (224, 224)  # MobileNetV2's expected input size
TOP_K = 5  # how many predictions to return

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit

# ---------------------------------------------------------------------------
# Load model once at startup (not per-request — this is important for speed)
# ---------------------------------------------------------------------------
print("Loading MobileNetV2 model... (this may take a moment on first run)")
model = MobileNetV2(weights="imagenet")
print("Model loaded.")


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_path: str) -> np.ndarray:
    """Read an image from disk with OpenCV and prep it for MobileNetV2."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not read image file.")

    # OpenCV loads images as BGR; Keras/TensorFlow models expect RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)

    img_array = np.expand_dims(img, axis=0).astype(np.float32)
    img_array = preprocess_input(img_array)
    return img_array


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type."}), 400

    # Save with a unique name to avoid collisions
    ext = file.filename.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(save_path)

    try:
        img_array = preprocess_image(save_path)
        preds = model.predict(img_array)
        decoded = decode_predictions(preds, top=TOP_K)[0]

        results = [
            {"label": label.replace("_", " "), "confidence": round(float(prob) * 100, 2)}
            for (_, label, prob) in decoded
        ]

        return jsonify({
            "success": True,
            "image_url": f"/{save_path}",
            "predictions": results,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    app.run(debug=True, host="0.0.0.0", port=5000)
