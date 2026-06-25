"""
Day-Ahead Solar Generation Forecasting — NTPC Dadri
Model: XGBoost with engineered temporal + lag features
Input:  Forecasted GHI (W/m2) and Ambient Temperature (C) for next day (96 blocks)
Output: Predicted Actual_Generation (MW) for each 15-min block
"""

import pandas as pd
import numpy as np
import pickle
import json
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ── 1. LOAD DATA ─────────────────────────────────────────────────────────────
print("=" * 60)
print("NTPC DADRI — Day-Ahead Solar Generation Forecast")
print("=" * 60)

df = pd.read_excel(
    "/mnt/user-data/uploads/NTPC_Dadri_May_June_2026.xlsx",
    sheet_name="15min_Data",
)
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df = df.sort_values("Timestamp").reset_index(drop=True)

print(f"\nLoaded {len(df)} rows | {df['Timestamp'].min().date()} → {df['Timestamp'].max().date()}")
print(f"Unique dates: {df['Timestamp'].dt.date.nunique()} | Blocks/day: 96")

# ── 2. FEATURE ENGINEERING ──────────────────────────────────────────────────
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["block_idx"]  = d.groupby(d["Timestamp"].dt.date).cumcount()   # 0–95
    d["hour"]       = d["Timestamp"].dt.hour
    d["minute"]     = d["Timestamp"].dt.minute
    d["time_frac"]  = d["hour"] + d["minute"] / 60                   # 0–23.75
    d["sin_time"]   = np.sin(2 * np.pi * d["time_frac"] / 24)
    d["cos_time"]   = np.cos(2 * np.pi * d["time_frac"] / 24)
    d["dayofyear"]  = d["Timestamp"].dt.dayofyear
    d["sin_doy"]    = np.sin(2 * np.pi * d["dayofyear"] / 365)
    d["cos_doy"]    = np.cos(2 * np.pi * d["dayofyear"] / 365)
    d["dayofweek"]  = d["Timestamp"].dt.dayofweek

    # GHI-derived
    d["ghi_sq"]     = d["GHI (W/m2)"] ** 2
    d["ghi_sqrt"]   = np.sqrt(d["GHI (W/m2)"].clip(0))
    d["temp_ghi"]   = d["GHI (W/m2)"] * d["Ambient_Temperature (C)"]

    # Rolling within-day GHI context (shift so no data leakage within day)
    d["ghi_roll3"]  = d["GHI (W/m2)"].shift(1).rolling(3,  min_periods=1).mean()
    d["ghi_roll6"]  = d["GHI (W/m2)"].shift(1).rolling(6,  min_periods=1).mean()
    d["ghi_roll12"] = d["GHI (W/m2)"].shift(1).rolling(12, min_periods=1).mean()

    # Previous-day same-block generation (lag 96)
    d["gen_lag96"]  = d["Actual_Generation (MW)"].shift(96)

    # Day-level GHI aggregates as context (same-day totals from forecast)
    day_agg = (
        d.groupby(d["Timestamp"].dt.date)["GHI (W/m2)"]
        .agg(day_ghi_sum="sum", day_ghi_max="max", day_ghi_mean="mean")
        .reset_index()
    )
    day_agg.columns = ["date", "day_ghi_sum", "day_ghi_max", "day_ghi_mean"]
    d["date"] = d["Timestamp"].dt.date
    d = d.merge(day_agg, on="date", how="left").drop(columns="date")

    return d


df = build_features(df)

FEATURE_COLS = [
    "GHI (W/m2)", "Ambient_Temperature (C)",
    "block_idx", "sin_time", "cos_time", "sin_doy", "cos_doy", "dayofweek",
    "ghi_sq", "ghi_sqrt", "temp_ghi",
    "ghi_roll3", "ghi_roll6", "ghi_roll12",
    "gen_lag96",
    "day_ghi_sum", "day_ghi_max", "day_ghi_mean",
]
TARGET = "Actual_Generation (MW)"

# Drop rows where lag features are NaN (first day)
df_model = df.dropna(subset=FEATURE_COLS + [TARGET]).reset_index(drop=True)
print(f"\nModel dataset: {len(df_model)} rows after dropping NaN lag rows")

X = df_model[FEATURE_COLS].values
y = df_model[TARGET].values
dates = df_model["Timestamp"].dt.date.values

# ── 3. TIME-SERIES CROSS-VALIDATION ─────────────────────────────────────────
print("\n── Time-Series Cross-Validation (5-fold) ──")

tscv   = TimeSeriesSplit(n_splits=5)
cv_mae, cv_rmse, cv_r2 = [], [], []

for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
    Xtr, Xv = X[train_idx], X[val_idx]
    ytr, yv = y[train_idx], y[val_idx]

    model_cv = xgb.XGBRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
        reg_lambda=1.0, min_child_weight=5, random_state=42,
        n_jobs=-1, verbosity=0,
    )
    model_cv.fit(Xtr, ytr, eval_set=[(Xv, yv)],
                 verbose=False)

    yhat = np.clip(model_cv.predict(Xv), 0, None)
    cv_mae.append(mean_absolute_error(yv, yhat))
    cv_rmse.append(np.sqrt(mean_squared_error(yv, yhat)))
    cv_r2.append(r2_score(yv, yhat))
    print(f"  Fold {fold+1}: MAE={cv_mae[-1]:.4f} MW | RMSE={cv_rmse[-1]:.4f} MW | R²={cv_r2[-1]:.4f}")

print(f"\n  Mean  : MAE={np.mean(cv_mae):.4f} MW | RMSE={np.mean(cv_rmse):.4f} MW | R²={np.mean(cv_r2):.4f}")

# ── 4. TRAIN FINAL MODEL (80% train / 20% test, time-ordered) ───────────────
unique_dates = sorted(set(dates))
n_train_days = int(len(unique_dates) * 0.80)
train_dates  = set(unique_dates[:n_train_days])
test_dates   = set(unique_dates[n_train_days:])

train_mask = np.array([d in train_dates for d in dates])
test_mask  = np.array([d in test_dates  for d in dates])

Xtr, Xte = X[train_mask], X[test_mask]
ytr, yte = y[train_mask], y[test_mask]

print(f"\n── Final Model ──")
print(f"  Train: {train_mask.sum()} blocks ({n_train_days} days)")
print(f"  Test : {test_mask.sum()} blocks ({len(unique_dates)-n_train_days} days)")

final_model = xgb.XGBRegressor(
    n_estimators=700, learning_rate=0.04, max_depth=6,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
    reg_lambda=1.0, min_child_weight=5, random_state=42,
    n_jobs=-1, verbosity=0,
)
final_model.fit(Xtr, ytr, eval_set=[(Xte, yte)], verbose=False)

ypred = np.clip(final_model.predict(Xte), 0, None)
mae   = mean_absolute_error(yte, ypred)
rmse  = np.sqrt(mean_squared_error(yte, ypred))
r2    = r2_score(yte, ypred)
mape  = np.mean(np.abs((yte - ypred) / (yte + 1e-6))) * 100   # avoid /0

print(f"\n  Test MAE  : {mae:.4f} MW")
print(f"  Test RMSE : {rmse:.4f} MW")
print(f"  Test R²   : {r2:.4f}")
print(f"  Test MAPE : {mape:.2f}%")

# ── 5. FEATURE IMPORTANCE ────────────────────────────────────────────────────
importance = pd.DataFrame({
    "Feature":    FEATURE_COLS,
    "Importance": final_model.feature_importances_,
}).sort_values("Importance", ascending=False)
print("\n── Feature Importance (Top 10) ──")
print(importance.head(10).to_string(index=False))

# ── 6. SAVE MODEL & ARTIFACTS ────────────────────────────────────────────────
with open("/home/claude/solar_xgb_model.pkl", "wb") as f:
    pickle.dump(final_model, f)

meta = {
    "feature_cols": FEATURE_COLS,
    "target": TARGET,
    "test_metrics": {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)},
    "cv_metrics":   {"MAE": round(float(np.mean(cv_mae)), 4),
                     "RMSE": round(float(np.mean(cv_rmse)), 4),
                     "R2":   round(float(np.mean(cv_r2)), 4)},
}
with open("/home/claude/model_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

# ── 7. INFERENCE HELPER ──────────────────────────────────────────────────────
def predict_day_ahead(
    forecast_ghi_96: list,
    forecast_temp_96: list,
    prev_day_gen_96: list,
    target_date: str,
    model=final_model,
    feature_cols=FEATURE_COLS,
) -> pd.DataFrame:
    """
    Predict 96-block generation for a future day.

    Args:
        forecast_ghi_96   : list of 96 GHI values (W/m2) for the target day
        forecast_temp_96  : list of 96 temperature values (°C)
        prev_day_gen_96   : list of 96 generation values (MW) from D-1
        target_date       : 'YYYY-MM-DD'

    Returns:
        DataFrame with Timestamp, GHI, Temp, Predicted_Generation columns
    """
    assert len(forecast_ghi_96) == 96
    assert len(forecast_temp_96) == 96
    assert len(prev_day_gen_96) == 96

    ts = pd.date_range(start=target_date, periods=96, freq="15min")
    row = pd.DataFrame({
        "Timestamp": ts,
        "GHI (W/m2)": forecast_ghi_96,
        "Ambient_Temperature (C)": forecast_temp_96,
        "Actual_Generation (MW)": [0.0] * 96,  # placeholder
    })

    row["block_idx"] = np.arange(96)
    row["hour"]      = row["Timestamp"].dt.hour
    row["minute"]    = row["Timestamp"].dt.minute
    row["time_frac"] = row["hour"] + row["minute"] / 60
    row["sin_time"]  = np.sin(2 * np.pi * row["time_frac"] / 24)
    row["cos_time"]  = np.cos(2 * np.pi * row["time_frac"] / 24)
    row["dayofyear"] = row["Timestamp"].dt.dayofyear
    row["sin_doy"]   = np.sin(2 * np.pi * row["dayofyear"] / 365)
    row["cos_doy"]   = np.cos(2 * np.pi * row["dayofyear"] / 365)
    row["dayofweek"] = row["Timestamp"].dt.dayofweek
    row["ghi_sq"]    = row["GHI (W/m2)"] ** 2
    row["ghi_sqrt"]  = np.sqrt(row["GHI (W/m2)"].clip(0))
    row["temp_ghi"]  = row["GHI (W/m2)"] * row["Ambient_Temperature (C)"]

    ghi_ser = pd.Series(forecast_ghi_96)
    row["ghi_roll3"]  = ghi_ser.shift(1).rolling(3,  min_periods=1).mean().values
    row["ghi_roll6"]  = ghi_ser.shift(1).rolling(6,  min_periods=1).mean().values
    row["ghi_roll12"] = ghi_ser.shift(1).rolling(12, min_periods=1).mean().values
    row["gen_lag96"]  = prev_day_gen_96

    row["day_ghi_sum"]  = np.sum(forecast_ghi_96)
    row["day_ghi_max"]  = np.max(forecast_ghi_96)
    row["day_ghi_mean"] = np.mean(forecast_ghi_96)

    X_inf = row[feature_cols].values
    preds = np.clip(model.predict(X_inf), 0, None)

    return pd.DataFrame({
        "Timestamp": ts,
        "Block": np.arange(1, 97),
        "GHI_Forecast (W/m2)": forecast_ghi_96,
        "Temp_Forecast (C)": forecast_temp_96,
        "Predicted_Generation (MW)": np.round(preds, 4),
    })


# ── 8. DEMO INFERENCE: predict last day in dataset ────────────────────────────
last_day   = unique_dates[-1]
second_last = unique_dates[-2]

last_day_df   = df[df["Timestamp"].dt.date == last_day].reset_index(drop=True)
prev_day_df   = df[df["Timestamp"].dt.date == second_last].reset_index(drop=True)

demo_result = predict_day_ahead(
    forecast_ghi_96  = last_day_df["GHI (W/m2)"].tolist(),
    forecast_temp_96 = last_day_df["Ambient_Temperature (C)"].tolist(),
    prev_day_gen_96  = prev_day_df["Actual_Generation (MW)"].tolist(),
    target_date      = str(last_day),
)
print(f"\n── Demo Forecast for {last_day} (96 blocks) ──")
print(demo_result[demo_result["GHI_Forecast (W/m2)"] > 0].head(15).to_string(index=False))

demo_result.to_csv("/home/claude/demo_forecast.csv", index=False)

# ── 9. PLOTS ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(14, 14))
fig.suptitle("NTPC Dadri — Day-Ahead Solar Generation Forecast Model", fontsize=14, fontweight="bold")

# Plot 1: Test set actual vs predicted
test_ts = df_model["Timestamp"].values[test_mask]
ax = axes[0]
ax.plot(test_ts, yte,   label="Actual",    color="#1f77b4", linewidth=0.8, alpha=0.9)
ax.plot(test_ts, ypred, label="Predicted", color="#ff7f0e", linewidth=0.8, alpha=0.8, linestyle="--")
ax.set_title(f"Test Set: Actual vs Predicted  |  MAE={mae:.3f} MW  RMSE={rmse:.3f} MW  R²={r2:.4f}")
ax.set_ylabel("Generation (MW)")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
ax.grid(alpha=0.3)

# Plot 2: Feature importance
ax2 = axes[1]
top10 = importance.head(10)
ax2.barh(top10["Feature"][::-1], top10["Importance"][::-1], color="#2196F3")
ax2.set_title("Top 10 Feature Importances (XGBoost)")
ax2.set_xlabel("Importance Score")
ax2.grid(alpha=0.3, axis="x")

# Plot 3: Demo forecast for last day
ax3 = axes[2]
actual_last = last_day_df["Actual_Generation (MW)"].values
pred_last   = demo_result["Predicted_Generation (MW)"].values
ts_last     = demo_result["Timestamp"].values
ax3.plot(ts_last, actual_last, label="Actual",    color="#1f77b4", linewidth=1.5)
ax3.plot(ts_last, pred_last,   label="Predicted", color="#ff7f0e", linewidth=1.5, linestyle="--")
mae_day = mean_absolute_error(actual_last, pred_last)
ax3.set_title(f"Demo Forecast — {last_day}  |  Day MAE={mae_day:.4f} MW")
ax3.set_ylabel("Generation (MW)")
ax3.set_xlabel("Time")
ax3.legend()
ax3.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax3.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("/home/claude/forecast_results.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 10. EXPORT FULL TEST PREDICTIONS ─────────────────────────────────────────
test_results = df_model[test_mask][["Timestamp"] + FEATURE_COLS[:3]].copy()
test_results["Actual_Generation (MW)"]    = yte
test_results["Predicted_Generation (MW)"] = np.round(ypred, 4)
test_results["Error (MW)"]                = np.round(yte - ypred, 4)
test_results.to_csv("/home/claude/test_predictions.csv", index=False)

print("\n✅ Done!")
print("   solar_xgb_model.pkl   — trained model")
print("   model_meta.json        — feature list + metrics")
print("   test_predictions.csv   — full test-set results")
print("   demo_forecast.csv      — 96-block forecast for last day")
print("   forecast_results.png   — diagnostic charts")
