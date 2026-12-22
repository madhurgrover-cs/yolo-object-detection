"""Real-time object detection: Flask backend that runs YOLO on images sent by the browser.

Three models are available in the app:
  all       YOLOE, which knows 4,585 object names (loaded the first time it is used)
  local     YOLO26, more reliable, 80 everyday COCO classes (or your own best.pt)
  roboflow  hand gesture model trained on Roboflow, called through its cloud API
"""
import base64
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from ultralytics import YOLO

BASE = Path(__file__).parent
CUSTOM_WEIGHTS = BASE / "best.pt"  # your own trained model, if you add one
WEIGHTS = CUSTOM_WEIGHTS if CUSTOM_WEIGHTS.exists() else BASE / "yolo26s.pt"

load_dotenv(BASE / ".env")
ROBOFLOW_KEY = os.getenv("ROBOFLOW_API_KEY", "").strip()
ROBOFLOW_MODEL = os.getenv(
    "ROBOFLOW_MODEL_ID", "madhurrs-workspace/rockpaperscissors-szdkh-ipbu8-1-yolo26s-t1"
).strip()

ALL_WEIGHTS = BASE / "yoloe-11s-seg-pf.pt"  # "pf" = prompt-free: has its vocabulary built in

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
models = {"local": YOLO(str(WEIGHTS))}
model_lock = threading.Lock()  # the models handle one image at a time


class RoboflowError(Exception):
    """A problem with the Roboflow API, with a message that is safe to show the user."""


def detect_on_computer(name, image, conf):
    with model_lock:
        if name not in models:
            models[name] = YOLO(str(ALL_WEIGHTS))  # downloads the weights on first use
        model = models[name]
        result = model.predict(image, conf=conf, imgsz=480, verbose=False)[0]
    return [
        {
            "label": model.names[int(box.cls)],
            "class_id": int(box.cls),
            "confidence": round(float(box.conf), 3),
            "box": [round(v, 1) for v in box.xyxy[0].tolist()],  # x1, y1, x2, y2
        }
        for box in result.boxes
    ]


def detect_roboflow(image_bytes, conf):
    if not ROBOFLOW_KEY:
        raise RoboflowError("Add ROBOFLOW_API_KEY to the .env file and restart to use this model")
    try:
        response = requests.post(
            f"https://serverless.roboflow.com/{ROBOFLOW_MODEL}",
            params={"api_key": ROBOFLOW_KEY, "confidence": conf},
            data=base64.b64encode(image_bytes),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30,
        )
    except requests.RequestException:
        # Not passing the original error on: its text contains the URL with the API key.
        raise RoboflowError("Could not reach Roboflow. Check your internet connection") from None
    if response.status_code in (401, 403):
        raise RoboflowError("Roboflow rejected the API key")
    if not response.ok:
        raise RoboflowError(f"Roboflow returned an error ({response.status_code})")
    return [
        {
            "label": p["class"],
            "class_id": p.get("class_id", 0),
            "confidence": round(p["confidence"], 3),
            # Roboflow gives the box centre and size, the page needs the corners.
            "box": [
                round(p["x"] - p["width"] / 2, 1),
                round(p["y"] - p["height"] / 2, 1),
                round(p["x"] + p["width"] / 2, 1),
                round(p["y"] + p["height"] / 2, 1),
            ],
        }
        for p in response.json().get("predictions", [])
        if p["confidence"] >= conf
    ]


@app.get("/")
def index():
    return render_template("index.html", classes=len(models["local"].names))


@app.post("/detect")
def detect():
    """Take one image, return the boxes found in it (pixel coordinates)."""
    file = request.files.get("image")
    if file is None:
        return jsonify(error="No image was sent"), 400
    data = file.read()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        return jsonify(error="That file is not a readable image"), 400
    try:
        conf = min(max(float(request.form.get("conf", 0.4)), 0.05), 0.95)
    except ValueError:
        return jsonify(error="conf must be a number"), 400

    start = time.perf_counter()
    try:
        choice = request.form.get("model", "local")
        if choice == "roboflow":
            detections = detect_roboflow(data, conf)
        elif choice in ("all", "local"):
            detections = detect_on_computer(choice, image, conf)
        else:
            return jsonify(error="Unknown model"), 400
    except RoboflowError as err:
        return jsonify(error=str(err)), 502
    elapsed_ms = (time.perf_counter() - start) * 1000

    height, width = image.shape[:2]
    return jsonify(detections=detections, width=width, height=height, ms=round(elapsed_ms, 1))


if __name__ == "__main__":
    if "--open" in sys.argv:
        threading.Timer(1.5, webbrowser.open, ["http://127.0.0.1:5000"]).start()
    app.run(host="127.0.0.1", port=5000, threaded=True)
