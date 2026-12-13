"""Toronto Bicycle Recovery: Flask API (+ serves the built React app).

Local:   python app.py                      -> http://127.0.0.1:5001
Vercel:  detected automatically (Flask instance named `app` in app.py)

API routes
  GET  /api/health    status, features, threshold
  GET  /api/schema    form fields + dropdown options (used by React)
  POST /api/predict   JSON features -> prediction
  GET  /api/sample    random held-out test record (?recovered=1 for a recovered one)
"""
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "model"
PUBLIC = BASE / "public"  # React build output (npm run build in frontend/)

# --- Load the trained pipeline (deserialization) ------------------------------
# Only load pickle files you created yourself.
MODEL_PATH = MODEL_DIR / "bicycle_recovery.pkl"
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "model/bicycle_recovery.pkl is missing. Copy it from the bike_api.zip "
        "that the Colab notebook (Section 8) downloads."
    )
with open(MODEL_PATH, "rb") as f:
    artifact = pickle.load(f)

model = artifact["model"]
threshold = float(artifact["threshold"])
selected_features = list(artifact["features"])
options = artifact.get("options", {})

# Held-out test records (never used in training), for the demo buttons
SAMPLES_PATH = MODEL_DIR / "heldout_samples.json"
samples = json.loads(SAMPLES_PATH.read_text()) if SAMPLES_PATH.exists() else []

# --- Same cleaning rules as the notebook (Section 5.1) ------------------------
numeric_all = ["BIKE_COST", "BIKE_SPEED", "OCC_HOUR"]
category_all = ["BIKE_TYPE", "BIKE_MAKE", "BIKE_COLOUR", "PREMISES_TYPE",
                "LOCATION_TYPE", "OCC_MONTH", "OCC_DOW", "DIVISION"]


def clean_features(frame):
    frame = frame.copy()
    for col in category_all:
        if col in frame:
            s = (frame[col].astype("string").str.strip().str.upper()
                 .replace({"": pd.NA, "UK": pd.NA, "UNKNOWN": pd.NA,
                           "UNKNOWN MAKE": pd.NA}))
            frame[col] = s.astype(object).where(s.notna(), np.nan)
    for col in numeric_all:
        if col in frame:
            frame[col] = (pd.to_numeric(frame[col], errors="coerce")
                          .replace([np.inf, -np.inf], np.nan))
    if "BIKE_SPEED" in frame:
        frame.loc[frame.BIKE_SPEED <= 0, "BIKE_SPEED"] = np.nan
    if "BIKE_COST" in frame:
        frame.loc[frame.BIKE_COST < 0, "BIKE_COST"] = np.nan
    if "OCC_HOUR" in frame:
        frame.loc[~frame.OCC_HOUR.between(0, 23), "OCC_HOUR"] = np.nan
    return frame


# (key, label, kind, min, max, step)
ALL_FIELDS = [
    ("BIKE_COST", "Bike value (CAD)", "number", 0, None, "0.01"),
    ("BIKE_SPEED", "Number of gears", "number", 0, None, "1"),
    ("OCC_HOUR", "Hour of theft (0-23)", "number", 0, 23, "1"),
    ("BIKE_TYPE", "Bike type code", "text", None, None, None),
    ("BIKE_MAKE", "Bike make", "text", None, None, None),
    ("BIKE_COLOUR", "Bike colour code", "text", None, None, None),
    ("PREMISES_TYPE", "Premises type", "text", None, None, None),
    ("LOCATION_TYPE", "Location type", "text", None, None, None),
    ("OCC_MONTH", "Month of theft", "text", None, None, None),
    ("OCC_DOW", "Day of week", "text", None, None, None),
    ("DIVISION", "Police division", "text", None, None, None),
]
fields = [f for f in ALL_FIELDS if f[0] in selected_features]

app = Flask(__name__, static_folder=None)


# --- API ----------------------------------------------------------------------
@app.get("/api/health")
def health():
    return jsonify(status="ok", features=selected_features, threshold=threshold,
                   heldout_samples=len(samples))


@app.get("/api/schema")
def schema():
    return jsonify(
        fields=[{"key": k, "label": l, "kind": kind, "min": lo, "max": hi,
                 "step": st, "options": list(options.get(k, []))}
                for k, l, kind, lo, hi, st in fields],
        threshold=threshold,
        has_samples=bool(samples),
    )


@app.get("/api/sample")
def sample():
    pool = samples
    if request.args.get("recovered") == "1":
        pool = [r for r in samples if r.get("recovered") == 1]
    if not pool:
        return jsonify(error="No held-out samples available (model/heldout_samples.json missing)."), 404
    rec = dict(random.choice(pool))
    actual = rec.pop("recovered")
    return jsonify(features=rec, recovered=actual)


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not payload.keys() & set(selected_features):
        return jsonify(error="Send a JSON object with at least one project feature.",
                       features=selected_features), 400

    row = {}
    for key, label, kind, low, high, step in fields:
        value = payload.get(key)
        if kind == "text":
            if value is not None and not isinstance(value, str):
                return jsonify(error=f"{label} must be text."), 400
            normalized = (value or "").strip().upper()
            row[key] = "UNKNOWN" if normalized in {"", "UK"} else normalized
            continue
        if value is None or value == "":
            row[key] = np.nan
            continue
        try:
            number = float(value) if not isinstance(value, bool) else np.nan
        except (TypeError, ValueError, OverflowError):
            number = np.nan
        if (not np.isfinite(number) or number < low
                or (high is not None and number > high)
                or (step == "1" and not number.is_integer())):
            return jsonify(error=f"Enter a valid value for {label}."), 400
        row[key] = number

    frame = clean_features(pd.DataFrame([row], columns=selected_features))
    recovered_index = list(model.classes_).index(1)
    score = float(model.predict_proba(frame)[0, recovered_index])
    prediction = int(score >= threshold)
    return jsonify(
        prediction=prediction,
        label="Predicted recovered" if prediction else "Predicted not recovered",
        recovery_score=score,
        threshold=threshold,
    )


@app.errorhandler(404)
def not_found(_):
    if request.path.startswith("/api/"):
        return jsonify(error="Not found"), 404
    return frontend("")


# --- React front end (built files in public/) ---------------------------------
# On Vercel, files in public/ are served by the CDN; this route is the fallback
# and also lets `python app.py` serve the built app locally.
@app.get("/")
@app.get("/<path:path>")
def frontend(path=""):
    if path.startswith("api/"):
        return jsonify(error="Not found"), 404
    if path and (PUBLIC / path).is_file():
        return send_from_directory(PUBLIC, path)
    if (PUBLIC / "index.html").is_file():
        return send_from_directory(PUBLIC, "index.html")
    return ("React app not built yet. Run `npm run build` inside frontend/, "
            "or use `npm run dev` there during development."), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5001)), debug=False)
