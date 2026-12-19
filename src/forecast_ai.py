"""
Eskişehir GES açık gökyüzü indeksi (k_t) tahmin motoru:
- Kronolojik split: 2021-2023 Eğitim, 2024 Doğrulama, 2025 Test
- Model kıyası: Persistence (Lag-24h) vs Random Forest vs XGBoost vs LightGBM
- Olasılıksal tahmin: LightGBM Quantile Regression (P10 / P50 / P90)
- Açıklanabilirlik: SHAP TreeExplainer (arayüz için yerel önbellekli)

Çalıştırma (proje ana klasöründen):
    python -m src.forecast_ai
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.pv_physics import kt_to_ac_mw, load_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

METRICS_CSV_PATH = PROCESSED_DIR / "ai_metrics.csv"
TEST_PREDS_PATH = PROCESSED_DIR / "ai_test_predictions_2025.parquet"
SHAP_DATA_PATH = PROCESSED_DIR / "shap_bundle.joblib"
SUMMARY_JSON_PATH = MODELS_DIR / "ai_summary.json"
FEATURE_COLS_PATH = MODELS_DIR / "feature_cols.json"
SITE_MAP_PATH = MODELS_DIR / "site_mapping.json"

FEATURE_COLS: List[str] = [
    "site_id",
    "lat",
    "lon",
    "elevation",
    "solar_elevation",
    "solar_zenith",
    "solar_azimuth",
    "temp_air",
    "humidity",
    "cloud_cover",
    "wind_speed",
    "precipitation",
    "dry_days",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    "temp_lag24",
    "cloud_lag24",
    "humidity_lag24",
    "kt_lag24",
    "kt_lag48",
    "kt_roll_prev24h",
    "rain_prev24h",
]


def calc_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def calc_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def calc_pinball(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def convert_kt_batch_to_ac(df_sub: pd.DataFrame, kt_vals: np.ndarray) -> np.ndarray:
    times_mid = pd.DatetimeIndex(df_sub["time"]) - pd.Timedelta(minutes=30)
    return kt_to_ac_mw(
        kt=kt_vals,
        ghi_clear=df_sub["ghi_clear"],
        solar_zenith=df_sub["solar_zenith"],
        solar_azimuth=df_sub["solar_azimuth"],
        temp_air=df_sub["temp_air"],
        wind_speed=df_sub["wind_speed"],
        dry_days=df_sub["dry_days"],
        times=times_mid,
        pdc_mw=1.0,
    )


def evaluate_predictions(
    name: str,
    y_kt_true: np.ndarray,
    y_kt_pred: np.ndarray,
    y_ac_true: np.ndarray,
    y_ac_pred: np.ndarray,
    base_rmse_kt: float,
    base_rmse_ac: float,
) -> Dict[str, float | str]:
    rmse_kt = calc_rmse(y_kt_true, y_kt_pred)
    mae_kt = calc_mae(y_kt_true, y_kt_pred)
    nrmse_kt_pct = (rmse_kt / np.mean(y_kt_true)) * 100.0
    ss_kt = 1.0 - (rmse_kt / base_rmse_kt) if base_rmse_kt > 0 else 0.0

    rmse_ac = calc_rmse(y_ac_true, y_ac_pred)
    mae_ac = calc_mae(y_ac_true, y_ac_pred)
    nrmse_ac_cap_pct = (rmse_ac / 1.0) * 100.0  # 1 MWp referans kapasiteye göre %
    ss_ac = 1.0 - (rmse_ac / base_rmse_ac) if base_rmse_ac > 0 else 0.0

    return {
        "model": name,
        "kt_MAE": round(mae_kt, 4),
        "kt_RMSE": round(rmse_kt, 4),
        "kt_nRMSE_mean_%": round(nrmse_kt_pct, 2),
        "kt_SkillScore": round(ss_kt, 4),
        "AC_MAE_MW": round(mae_ac, 4),
        "AC_RMSE_MW": round(rmse_ac, 4),
        "AC_nRMSE_cap_%": round(nrmse_ac_cap_pct, 2),
        "AC_SkillScore": round(ss_ac, 4),
    }


def train_and_evaluate() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("1/6 İşlenmiş veri okunuyor...")
    df = load_features(force_rebuild=False).copy()

    # Deterministik saha kodlaması
    sites_sorted = sorted(df["site"].unique())
    site_map = {s: i for i, s in enumerate(sites_sorted)}
    df["site_id"] = df["site"].map(site_map).astype(int)

    # Sadece gündüz saatlerini modelle (gece sıfırlarının metrikleri şişirmesini önler)
    day_df = df[df["is_daytime"] & df["kt"].notna()].copy()
    day_df["year"] = day_df["time"].dt.year

    train_df = day_df[day_df["year"].isin([2021, 2022, 2023])].copy()
    val_df = day_df[day_df["year"] == 2024].copy()
    test_df = day_df[day_df["year"] == 2025].copy().reset_index(drop=True)

    print(
        f"Kronolojik bölme -> Eğitim (2021-2023): {len(train_df):,} | "
        f"Doğrulama (2024): {len(val_df):,} | Test (2025): {len(test_df):,}"
    )

    # Random Forest için NaN değerleri yalnızca EĞİTİM medyanlarıyla doldur (sızıntı yok)
    train_medians = train_df[FEATURE_COLS].median()

    X_train_raw = train_df[FEATURE_COLS]
    y_train = train_df["kt"].to_numpy(dtype=float)

    X_val_raw = val_df[FEATURE_COLS]
    y_val = val_df["kt"].to_numpy(dtype=float)

    X_test_raw = test_df[FEATURE_COLS]
    y_test = test_df["kt"].to_numpy(dtype=float)
    y_test_ac = test_df["ac_mw_1mwp"].to_numpy(dtype=float)

    X_train_rf = X_train_raw.fillna(train_medians)
    X_test_rf = X_test_raw.fillna(train_medians)

    # --- 1) Persistence Baseline (Lag-24h) ---
    print("2/6 Referans taban (Persistence Lag-24h) hesaplanıyor...")
    kt_med_fallback = float(np.nanmedian(y_train))
    pred_kt_persist = (
        test_df["kt_lag24"]
        .fillna(test_df["kt_roll_prev24h"])
        .fillna(kt_med_fallback)
        .clip(0.0, 1.15)
        .to_numpy(dtype=float)
    )
    pred_ac_persist = convert_kt_batch_to_ac(test_df, pred_kt_persist)
    base_rmse_kt = calc_rmse(y_test, pred_kt_persist)
    base_rmse_ac = calc_rmse(y_test_ac, pred_ac_persist)

    # --- 2) Random Forest ---
    print("3/6 Random Forest eğitiliyor...")
    rf_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train_rf, y_train)
    pred_kt_rf = np.clip(rf_model.predict(X_test_rf), 0.0, 1.15)
    pred_ac_rf = convert_kt_batch_to_ac(test_df, pred_kt_rf)

    # --- 3) XGBoost ---
    print("4/6 XGBoost eğitiliyor...")
    xgb_model = XGBRegressor(
        n_estimators=800,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="rmse",
        early_stopping_rounds=50,
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(
        X_train_raw,
        y_train,
        eval_set=[(X_val_raw, y_val)],
        verbose=False,
    )
    pred_kt_xgb = np.clip(xgb_model.predict(X_test_raw), 0.0, 1.15)
    pred_ac_xgb = convert_kt_batch_to_ac(test_df, pred_kt_xgb)

    # --- 4) LightGBM Quantile Regression (P10 / P50 / P90) ---
    print("5/6 LightGBM Quantile (P10 / P50 / P90) eğitiliyor...")
    lgb_models: Dict[str, lgb.LGBMRegressor] = {}
    q_preds_raw: Dict[str, np.ndarray] = {}

    for label, alpha in [("p10", 0.1), ("p50", 0.5), ("p90", 0.9)]:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=1000,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            min_child_samples=40,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(
            X_train_raw,
            y_train,
            eval_set=[(X_val_raw, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        lgb_models[label] = model
        q_preds_raw[label] = np.clip(model.predict(X_test_raw), 0.0, 1.15)
        joblib.dump(model, MODELS_DIR / f"lgbm_{label}.joblib")

    # Quantile kesişmesini (crossing) engelle: P10 <= P50 <= P90
    q_sorted = np.sort(
        np.column_stack([q_preds_raw["p10"], q_preds_raw["p50"], q_preds_raw["p90"]]),
        axis=1,
    )
    pred_kt_p10, pred_kt_p50, pred_kt_p90 = q_sorted[:, 0], q_sorted[:, 1], q_sorted[:, 2]

    pred_ac_p10 = convert_kt_batch_to_ac(test_df, pred_kt_p10)
    pred_ac_p50 = convert_kt_batch_to_ac(test_df, pred_kt_p50)
    pred_ac_p90 = convert_kt_batch_to_ac(test_df, pred_kt_p90)

    # Ek modelleri de sakla
    joblib.dump(rf_model, MODELS_DIR / "rf_kt.joblib")
    joblib.dump(xgb_model, MODELS_DIR / "xgb_kt.joblib")

    # --- Metrik Tablosu ---
    metrics_rows = [
        evaluate_predictions("Persistence (Lag-24h)", y_test, pred_kt_persist, y_test_ac, pred_ac_persist, base_rmse_kt, base_rmse_ac),
        evaluate_predictions("Random Forest", y_test, pred_kt_rf, y_test_ac, pred_ac_rf, base_rmse_kt, base_rmse_ac),
        evaluate_predictions("XGBoost", y_test, pred_kt_xgb, y_test_ac, pred_ac_xgb, base_rmse_kt, base_rmse_ac),
        evaluate_predictions("LightGBM (P50)", y_test, pred_kt_p50, y_test_ac, pred_ac_p50, base_rmse_kt, base_rmse_ac),
    ]
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(METRICS_CSV_PATH, index=False)

    # Güven bandı kalibrasyon (PICP_80) ve Pinball Loss
    picp_80 = float(np.mean((y_test >= pred_kt_p10) & (y_test <= pred_kt_p90)) * 100.0)
    mean_band_width_mw = float(np.mean(pred_ac_p90 - pred_ac_p10))
    pinball_summary = {
        "p10": round(calc_pinball(y_test, pred_kt_p10, 0.1), 5),
        "p50": round(calc_pinball(y_test, pred_kt_p50, 0.5), 5),
        "p90": round(calc_pinball(y_test, pred_kt_p90, 0.9), 5),
    }

    # --- Test Tahmin Çıktıları (Streamlit Sekme 2, 3, 4 için) ---
    preds_out = test_df[
        [
            "time",
            "site",
            "profile",
            "ghi",
            "ghi_clear",
            "temp_air",
            "cloud_cover",
            "precipitation",
            "dry_days",
            "soiling_loss",
        ]
    ].copy()
    preds_out["actual_kt"] = y_test
    preds_out["actual_ac_mw"] = y_test_ac
    preds_out["pred_kt_persist"] = pred_kt_persist
    preds_out["pred_ac_mw_persist"] = pred_ac_persist
    preds_out["pred_kt_rf"] = pred_kt_rf
    preds_out["pred_ac_mw_rf"] = pred_ac_rf
    preds_out["pred_kt_xgb"] = pred_kt_xgb
    preds_out["pred_ac_mw_xgb"] = pred_ac_xgb
    preds_out["p10_kt"] = pred_kt_p10
    preds_out["p50_kt"] = pred_kt_p50
    preds_out["p90_kt"] = pred_kt_p90
    preds_out["p10_ac_mw"] = pred_ac_p10
    preds_out["p50_ac_mw"] = pred_ac_p50
    preds_out["p90_ac_mw"] = pred_ac_p90
    preds_out.to_parquet(TEST_PREDS_PATH, index=False)

    # --- 6) SHAP Açıklanabilirlik Önbelleği ---
    print("6/6 SHAP değerleri hesaplanıyor (1.000 örneklem)...")
    rng = np.random.default_rng(42)
    n_shap = min(1000, len(test_df))
    shap_idx = np.sort(rng.choice(len(test_df), size=n_shap, replace=False))
    X_shap = X_test_raw.iloc[shap_idx].reset_index(drop=True)
    meta_shap = (
    test_df.iloc[shap_idx][["time", "site", "kt", "temp_air", "cloud_cover", "dry_days"]]
    .rename(columns={"kt": "actual_kt"})
    .reset_index(drop=True)
    )
    
    explainer = shap.TreeExplainer(lgb_models["p50"])
    shap_values = np.asarray(explainer.shap_values(X_shap), dtype=float)
    base_value = float(np.atleast_1d(explainer.expected_value)[0])

    joblib.dump(
        {
            "feature_names": FEATURE_COLS,
            "X_shap": X_shap,
            "meta_shap": meta_shap,
            "shap_values": shap_values,
            "base_value": base_value,
            "pred_p50_sample": pred_kt_p50[shap_idx],
        },
        SHAP_DATA_PATH,
    )

    # Meta JSON dosyaları
    FEATURE_COLS_PATH.write_text(json.dumps(FEATURE_COLS, indent=2), encoding="utf-8")
    SITE_MAP_PATH.write_text(json.dumps(site_map, indent=2), encoding="utf-8")
    summary_payload = {
        "train_years": [2021, 2022, 2023],
        "val_year": 2024,
        "test_year": 2025,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "picp_80_pct": round(picp_80, 2),
        "mean_band_width_ac_mw": round(mean_band_width_mw, 4),
        "pinball_loss_kt": pinball_summary,
        "lgbm_best_iter_p50": int(lgb_models["p50"].best_iteration_),
        "xgb_best_iter": int(xgb_model.best_iteration),
    }
    SUMMARY_JSON_PATH.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("\n--- 2025 Test Seti Model Kıyaslama Tablosu (Yalnızca Gündüz) ---")
    print(metrics_df.to_string(index=False))
    print(f"\nP10-P90 Kapsama Oranı (hedef ~%80): %{picp_80:.2f}")
    print(f"Ortalama Güven Bandı Genişliği (1 MWp): {mean_band_width_mw:.4f} MW")
    print(f"Pinball Loss (k_t): {pinball_summary}")
    print(f"\nKaydedilen dosyalar:\n - {METRICS_CSV_PATH}\n - {TEST_PREDS_PATH}\n - {SHAP_DATA_PATH}\n - {SUMMARY_JSON_PATH}")


if __name__ == "__main__":
    train_and_evaluate()
