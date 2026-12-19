"""
Eskişehir temsili GES aday sahaları için çok yıllık saatlik meteoroloji
verisi indirme ve yerel önbellekleme modülü (Open-Meteo Archive API).

Çalıştırma (proje ana klasöründen):
    python -m src.data_loader
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
WEATHER_CACHE_PATH = RAW_DIR / "eskisehir_sites_hourly.parquet"
SITES_META_PATH = RAW_DIR / "eskisehir_sites_meta.csv"

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
TIMEZONE = "Europe/Istanbul"

# Temsili Eskişehir aday noktaları (kentsel çatı + kırsal/tarımsal arazi GES)
ESKISEHIR_SITES: List[Dict[str, object]] = [
    {"site": "Odunpazari", "lat": 39.7630, "lon": 30.5250, "profile": "kentsel_konut"},
    {"site": "Tepebasi", "lat": 39.7910, "lon": 30.5060, "profile": "kentsel_ticari"},
    {"site": "Alpu", "lat": 39.7692, "lon": 30.9600, "profile": "kirsal_tarimsal"},
    {"site": "Mahmudiye", "lat": 39.5008, "lon": 30.9853, "profile": "kirsal_tarimsal"},
    {"site": "Sivrihisar", "lat": 39.4508, "lon": 31.5378, "profile": "arazi_ges"},
    {"site": "Seyitgazi", "lat": 39.4422, "lon": 30.6947, "profile": "arazi_ges"},
]

HOURLY_VARS = [
    "shortwave_radiation",      # GHI (W/m²)
    "direct_normal_irradiance", # DNI (W/m²)
    "diffuse_radiation",        # DHI (W/m²)
    "temperature_2m",           # 2 m ortam sıcaklığı (°C)
    "relative_humidity_2m",     # Bağıl nem (%)
    "precipitation",            # Saatlik yağış (mm)
    "cloud_cover",              # Bulut örtüsü (%)
    "wind_speed_10m",           # 10 m rüzgar hızı (m/s)
]

RENAME_MAP = {
    "shortwave_radiation": "ghi",
    "direct_normal_irradiance": "dni",
    "diffuse_radiation": "dhi",
    "temperature_2m": "temp_air",
    "relative_humidity_2m": "humidity",
    "wind_speed_10m": "wind_speed",
}


def fetch_single_site(
    site_info: Dict[str, object],
    start_date: str = "2021-01-01",
    end_date: str = "2025-12-31",
    max_retries: int = 3,
) -> tuple[pd.DataFrame, dict]:
    """Tek bir saha için Open-Meteo Archive API'den saatlik veri çeker."""
    params = {
        "latitude": site_info["lat"],
        "longitude": site_info["lon"],
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": TIMEZONE,
        "wind_speed_unit": "ms",
    }

    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=60)
            if resp.status_code == 429:
                wait_sec = 5 * attempt
                print(f"  [429] Hız limiti algılandı ({site_info['site']}), {wait_sec} sn bekleniyor...")
                time.sleep(wait_sec)
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        except requests.RequestException as exc:
            last_error = exc
            wait_sec = 3 * attempt
            print(f"  [Hata] {site_info['site']} deneme {attempt}/{max_retries}: {exc}")
            time.sleep(wait_sec)
    else:
        raise RuntimeError(f"{site_info['site']} verisi indirilemedi: {last_error}")

    if "hourly" not in payload:
        raise ValueError(f"{site_info['site']} yanıtında 'hourly' anahtarı yok: {payload}")

    df = pd.DataFrame(payload["hourly"]).rename(columns=RENAME_MAP)
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(
        TIMEZONE, ambiguous="infer", nonexistent="shift_forward"
    )
    df["site"] = str(site_info["site"])
    df["lat"] = float(site_info["lat"])
    df["lon"] = float(site_info["lon"])

    meta = {
        "site": str(site_info["site"]),
        "lat": float(site_info["lat"]),
        "lon": float(site_info["lon"]),
        "elevation": float(payload.get("elevation", 800.0)),
        "profile": str(site_info["profile"]),
    }
    return df, meta


def download_and_cache_all(
    start_date: str = "2021-01-01",
    end_date: str = "2025-12-31",
    pause_sec: float = 1.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tüm Eskişehir aday noktalarını indirip yerel diske kaydeder."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frames: List[pd.DataFrame] = []
    meta_rows: List[dict] = []

    print(f"Eskişehir meteoroloji verisi indiriliyor ({start_date} -> {end_date})...")
    for idx, site_info in enumerate(ESKISEHIR_SITES, start=1):
        print(f"[{idx}/{len(ESKISEHIR_SITES)}] {site_info['site']} çekiliyor...")
        df_site, meta_site = fetch_single_site(site_info, start_date, end_date)
        frames.append(df_site)
        meta_rows.append(meta_site)
        if idx < len(ESKISEHIR_SITES):
            time.sleep(pause_sec)

    weather_df = pd.concat(frames, ignore_index=True)
    weather_df = weather_df.sort_values(["site", "time"]).reset_index(drop=True)
    meta_df = pd.DataFrame(meta_rows)

    weather_df.to_parquet(WEATHER_CACHE_PATH, index=False)
    meta_df.to_csv(SITES_META_PATH, index=False)

    print(f"\nKaydedildi: {WEATHER_CACHE_PATH}")
    print(f"Kaydedildi: {SITES_META_PATH}")
    return weather_df, meta_df


def load_weather_data(
    force_refresh: bool = False,
    start_date: str = "2021-01-01",
    end_date: str = "2025-12-31",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Yerel önbellek varsa internet kullanmadan okur; yoksa indirir."""
    if not force_refresh and WEATHER_CACHE_PATH.exists() and SITES_META_PATH.exists():
        weather_df = pd.read_parquet(WEATHER_CACHE_PATH)
        meta_df = pd.read_csv(SITES_META_PATH)
        if weather_df["time"].dt.tz is None:
            weather_df["time"] = weather_df["time"].dt.tz_localize(TIMEZONE)
        return weather_df, meta_df

    return download_and_cache_all(start_date=start_date, end_date=end_date)


def print_summary(weather_df: pd.DataFrame, meta_df: pd.DataFrame) -> None:
    """Veri kalitesi ve iklim özetini terminale basar."""
    print("\n--- Saha Meta Bilgisi ---")
    print(meta_df.to_string(index=False))

    print(f"\nToplam satır: {len(weather_df):,}")
    print(f"Tarih aralığı: {weather_df['time'].min()} -> {weather_df['time'].max()}")

    print("\n--- Eksik Değer (NaN) Sayıları ---")
    nan_counts = weather_df.isna().sum()
    print(nan_counts[nan_counts > 0] if (nan_counts > 0).any() else "Eksik değer yok.")

    summary = weather_df.groupby("site").agg(
        ort_sicaklik_C=("temp_air", "mean"),
        maks_sicaklik_C=("temp_air", "max"),
        ort_ghi_Wm2=("ghi", "mean"),
        yillik_ort_yagis_mm=("precipitation", lambda s: s.sum() / weather_df["time"].dt.year.nunique()),
        ort_ruzgar_ms=("wind_speed", "mean"),
    )
    print("\n--- İlçe Bazlı İklim Özeti ---")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    w_df, m_df = load_weather_data(force_refresh=False)
    print_summary(w_df, m_df)
