"""Flask backend: loads the trained Keras model and serves the web page + /predict API."""
import io
import json
import traceback
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent

# ---- Paths: change these if your model is saved somewhere else -------------------------
MODEL_PATH = BASE_DIR / "outputs" / "skin_cancer_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "outputs" / "class_names.json"
# ----------------------------------------------------------------------------------------

IMG_SIZE = (224, 224)  # must match the size used during training

if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
    raise SystemExit(
        f"Model files not found.\nExpected:\n  {MODEL_PATH}\n  {CLASS_NAMES_PATH}\n"
        "Copy the 'outputs' folder created by the training notebook next to app.py "
        "(or edit MODEL_PATH / CLASS_NAMES_PATH above).")

import tensorflow as tf  # imported after the check so the error above shows up fast

model = tf.keras.models.load_model(MODEL_PATH)
class_names = json.loads(CLASS_NAMES_PATH.read_text())

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0           # never cache static files (always fresh JS/CSS)


@app.after_request
def add_cors(resp):
    # lets the page work even if it is opened from another port (e.g. VS Code Live Server)
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


@app.route("/predict", methods=["OPTIONS"])
def predict_options():
    return ("", 204)


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="No image was uploaded."), 400
    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    except (UnidentifiedImageError, OSError):
        return jsonify(error="The file is not a valid image."), 400

    try:
        # The model expects raw 0-255 pixels (preprocessing is built into the model).
        x = np.asarray(img, dtype=np.float32)[None]
        probs = model.predict(x, verbose=0)[0]
    except Exception as e:                      # show the real reason in the browser + terminal
        traceback.print_exc()
        return jsonify(error=f"Model error: {e}"), 500

    order = probs.argsort()[::-1]
    return jsonify(
        prediction=class_names[order[0]],
        confidence=float(probs[order[0]]),
        probabilities=[{"label": class_names[i], "probability": float(probs[i])} for i in order],
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image is too large (max 10 MB)."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5002, debug=False)
