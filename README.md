# SolarCast — NTPC Dadri Day-Ahead Forecast

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5050 in your browser.

## Usage
1. Enter tomorrow's date
2. Paste 96 GHI forecast values (W/m²)
3. Paste 96 Temperature forecast values (°C)
4. Paste today's 96 actual generation values (MW)  ← needed as lag feature
5. Click **Run Forecast**

## Files
- `app.py`              — Flask web server + inference API
- `solar_xgb_model.pkl` — Trained XGBoost model
- `sample_data.json`    — Sample values from June 2026 data
- `train_model.py`      — Full training script (re-train with new data)
- `templates/index.html`— Web UI

## Re-training
To retrain on new data, update the Excel path in `train_model.py` and run:
```bash
python train_model.py
```
This overwrites `solar_xgb_model.pkl`.

## Model Performance
| Metric | CV Mean | Test (last 10 days) |
|--------|---------|---------------------|
| MAE    | 0.103 MW | 0.143 MW           |
| RMSE   | 0.217 MW | 0.302 MW           |
| R²     | 0.947   | 0.900              |
