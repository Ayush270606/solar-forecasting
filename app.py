from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import pandas as pd
import json
import os

app = Flask(__name__)

# Load model once at startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), "solar_xgb_model.pkl")
with open(MODEL_PATH, "rb") as f:
    MODEL = pickle.load(f)

SAMPLE_PATH = os.path.join(os.path.dirname(__file__), "sample_data.json")
with open(SAMPLE_PATH) as f:
    SAMPLE = json.load(f)

FEATURE_COLS = [
    "GHI (W/m2)", "Ambient_Temperature (C)",
    "block_idx", "sin_time", "cos_time", "sin_doy", "cos_doy", "dayofweek",
    "ghi_sq", "ghi_sqrt", "temp_ghi",
    "ghi_roll3", "ghi_roll6", "ghi_roll12",
    "gen_lag96",
    "day_ghi_sum", "day_ghi_max", "day_ghi_mean",
]


def build_inference_features(ghi_96, temp_96, prev_gen_96, target_date_str):
    ts = pd.date_range(start=target_date_str, periods=96, freq="15min")
    d = pd.DataFrame({
        "GHI (W/m2)": ghi_96,
        "Ambient_Temperature (C)": temp_96,
    })
    d["block_idx"] = np.arange(96)
    d["hour"] = ts.hour
    d["minute"] = ts.minute
    d["time_frac"] = d["hour"] + d["minute"] / 60
    d["sin_time"] = np.sin(2 * np.pi * d["time_frac"] / 24)
    d["cos_time"] = np.cos(2 * np.pi * d["time_frac"] / 24)
    doy = ts.dayofyear
    d["sin_doy"] = np.sin(2 * np.pi * doy / 365)
    d["cos_doy"] = np.cos(2 * np.pi * doy / 365)
    d["dayofweek"] = ts.dayofweek

    d["ghi_sq"] = d["GHI (W/m2)"] ** 2
    d["ghi_sqrt"] = np.sqrt(np.clip(d["GHI (W/m2)"], 0, None))
    d["temp_ghi"] = d["GHI (W/m2)"] * d["Ambient_Temperature (C)"]

    ghi_s = pd.Series(ghi_96)
    d["ghi_roll3"]  = ghi_s.shift(1).rolling(3,  min_periods=1).mean().values
    d["ghi_roll6"]  = ghi_s.shift(1).rolling(6,  min_periods=1).mean().values
    d["ghi_roll12"] = ghi_s.shift(1).rolling(12, min_periods=1).mean().values

    d["gen_lag96"] = prev_gen_96
    d["day_ghi_sum"]  = float(np.sum(ghi_96))
    d["day_ghi_max"]  = float(np.max(ghi_96))
    d["day_ghi_mean"] = float(np.mean(ghi_96))

    return d[FEATURE_COLS].values


@app.route("/")
def index():
    return render_template("index.html", sample=SAMPLE)


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json()
    ghi_96       = [float(x) for x in body["ghi"]]
    temp_96      = [float(x) for x in body["temp"]]
    prev_gen_96  = [float(x) for x in body["prev_gen"]]
    target_date  = body.get("target_date", "2026-06-17")

    if len(ghi_96) != 96 or len(temp_96) != 96 or len(prev_gen_96) != 96:
        return jsonify({"error": "Each array must have exactly 96 values"}), 400

    X = build_inference_features(ghi_96, temp_96, prev_gen_96, target_date)
    preds = np.clip(MODEL.predict(X), 0, None).tolist()

    total_kwh = sum(p * 0.25 for p in preds) * 1000  # MWh → kWh
    peak_mw   = max(preds)

    return jsonify({
        "predictions": [round(p, 4) for p in preds],
        "total_energy_mwh": round(sum(p * 0.25 for p in preds), 3),
        "peak_mw": round(peak_mw, 4),
    })


@app.route("/sample")
def sample():
    return jsonify(SAMPLE)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=False)
