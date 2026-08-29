"""
Flask backend for PartSeg Studio (car-parts-segmentation-studio.html)

Loads your trained Ultralytics segmentation model (best.pt) and exposes
a single POST /segment endpoint that the front-end calls.

Setup
-----
pip install flask flask-cors ultralytics opencv-python-headless numpy

Put best.pt in the same folder as this script (or update MODEL_PATH),
then run:
    python app.py

The front end defaults to http://localhost:5000/segment — change the
"Endpoint" field in the page if you run this elsewhere.
"""

import base64

import cv2
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from ultralytics import YOLO

MODEL_PATH = "carparts.pt"

app = Flask(__name__)
CORS(app)  # allow the HTML page (served from disk / a different origin) to call this API

model = YOLO(MODEL_PATH)


@app.route("/", methods=["GET"])
def health():
    # Visiting this in a browser just confirms the server is up.
    # The front end talks to POST /segment, not this route.
    return jsonify({"status": "ok", "model_classes": model.names})


@app.route("/segment", methods=["POST"])
def segment():
    if "image" not in request.files:
        return jsonify({"error": "expected a multipart field named 'image'"}), 400

    file = request.files["image"]
    img_bytes = np.frombuffer(file.read(), np.uint8)
    image = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

    if image is None:
        return jsonify({"error": "could not decode image"}), 400

    height, width = image.shape[:2]

    # retina_masks=True makes Ultralytics remap masks back to the ORIGINAL
    # image resolution itself (undoing its internal letterbox/resize).
    # Without this, results.masks.data is in the model's internal input
    # resolution (e.g. 640x640) and a plain cv2.resize() to (width, height)
    # distorts/stretches every mask — which is what makes them look like
    # one blob covering the whole image.
    results = model.predict(image, verbose=False, retina_masks=True)[0]
    detections = []

    if results.masks is not None and results.boxes is not None:
        masks = results.masks.data.cpu().numpy()  # (N, height, width), values 0..1 — already original-image-sized
        boxes = results.boxes

        for i in range(len(masks)):
            class_id = int(boxes.cls[i].item())
            confidence = float(boxes.conf[i].item())
            class_name = model.names[class_id]

            # safety net: seg masks can bleed slightly past their box —
            # zero out anything outside this instance's own bbox
            x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
            clipped = np.zeros_like(masks[i])
            y1c, y2c = max(0, y1), min(height, y2)
            x1c, x2c = max(0, x1), min(width, x2)
            clipped[y1c:y2c, x1c:x2c] = masks[i][y1c:y2c, x1c:x2c]

            mask_uint8 = (clipped > 0.5).astype(np.uint8) * 255

            # Encode as a real RGBA PNG where the ALPHA channel carries the
            # mask shape (255 = part, 0 = background). A plain grayscale
            # PNG has no transparency — every pixel is fully opaque
            # regardless of brightness — which is why the front end's
            # source-in compositing was filling the whole canvas instead
            # of just the masked region.
            mask_rgba = np.zeros((height, width, 4), dtype=np.uint8)
            mask_rgba[..., :3] = 255  # RGB is irrelevant, the front end tints it
            mask_rgba[..., 3] = mask_uint8  # alpha = the actual mask

            ok, buffer = cv2.imencode(".png", mask_rgba)
            if not ok:
                continue
            mask_b64 = base64.b64encode(buffer).decode("utf-8")

            detections.append(
                {
                    "instance_id": i,
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                    "mask": mask_b64,
                }
            )

    return jsonify({"width": width, "height": height, "detections": detections})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
