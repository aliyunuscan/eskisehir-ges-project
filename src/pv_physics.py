"""
Fiziksel GES modeli (pvlib), veri sızıntısız Linke bulanıklık (T_L) kalibrasyonu,
özellik mühendisliği ve k_t -> saatlik AC üretim (MW) dönüşüm modülü.

Çalıştırma (proje ana klasöründen):
    python -m src.pv_physics
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pvlib

from src.data_loader import TIMEZONE, load_weather_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURES_CACHE_PATH = PROCESSED_DIR / "eskisehir_features.parquet"
CALIB_TL_CSV_PATH = PROCESSED_DIR / "calibrated_linke_turbidity.csv"

# Referans GES fiziksel varsayımları (Eskişehir için güney cephe, sabit eğim)
DEFAULT_TILT_DEG = 33.0
DEFAULT_AZIMUTH_DEG = 180.0
DEFAULT_GAMMA_PDC = -0.0038          # Tipik c-Si sıcaklık katsayısı (-%0.38 / °C)
DEFAULT_DC_AC_RATIO = 1.15
DEFAULT_ETA_INV_NOM = 0.96
DEFAULT_SYSTEM_DERATE = 0.92         # %8 BOS kaybı (kablo, mismatch, gölgeleme, duruş)
DEFAULT_SOILING_RATE_PER_DAY = 0.0015  # Yağışsız her gün +%0.15 kirlenme kaybı
DEFAULT_SOILING_MAX_LOSS = 0.10        # Maksimum %10 kirlenme kaybı
DEFAULT_RAIN_CLEAN_THRESHOLD_MM = 2.0  # Doğal yıkama için bir önceki gün eşiği

CALIB_END_YEAR = 2023  # Veri sızıntısını önlemek için T_L sadece eğitim yıllarında kalibre edilir
TL_GRID = np.linspace(1.8, 6.0, 85)
SUBSTEP_OFFSETS_MIN = (-50, -30, -10)  # Open-Meteo 1 saatlik pencere ortalaması için


def compute_dry_days_no_leak(
    site_df: pd.DataFrame,
    rain_threshold_mm: float = DEFAULT_RAIN_CLEAN_THRESHOLD_MM,
) -> np.ndarray:
    """
    Veri sızıntısı (intraday leakage) oluşturmadan ardışık yağışsız gün sayacı üretir.
    Bir günün sayacı yalnızca bir ÖNCEKİ tamamlanmış günün toplam yağışına bakar.
    """
    dates = site_df["time"].dt.normalize()
    daily_rain = site_df.groupby(dates)["precipitation"].sum().sort_index()
    prev_day_rain = daily_rain.shift(1)

    streak = 0
    date_to_streak = {}
    for dt_val, rain_prev in prev_day_rain.items():
        if pd.isna(rain_prev) or rain_prev >= rain_threshold_mm:
            streak = 0
        else:
            streak += 1
        date_to_streak[dt_val] = streak

    return dates.map(date_to_streak).to_numpy(dtype=float)


def soiling_loss_from_dry_days(
    dry_days: np.ndarray | pd.Series,
    daily_rate: float = DEFAULT_SOILING_RATE_PER_DAY,
    max_loss: float = DEFAULT_SOILING_MAX_LOSS,
) -> np.ndarray:
    """Doğrusal kurak-gün kirlenme yaklaşımı ile verim kaybı oranı (0..max_loss)."""
    return np.clip(np.asarray(dry_days, dtype=float) * daily_rate, 0.0, max_loss)


def _ineichen_arrays(
    times: pd.DatetimeIndex,
    lat: float,
    lon: float,
    elev: float,
    tl_values: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """NumPy dizileriyle güvenli ve hızlı Ineichen açık gökyüzü hesabı."""
    loc = pvlib.location.Location(latitude=lat, longitude=lon, tz=TIMEZONE, altitude=elev)
    solpos = loc.get_solarposition(times)

    zen = solpos["apparent_zenith"].to_numpy(dtype=float)
    alt = solpos["apparent_elevation"].to_numpy(dtype=float)
    azi = solpos["azimuth"].to_numpy(dtype=float)

    am_rel = pvlib.atmosphere.get_relative_airmass(zen)
    press = pvlib.atmosphere.alt2pres(elev)
    am_abs = pvlib.atmosphere.get_absolute_airmass(am_rel, pressure=press)
    dni_extra = pvlib.irradiance.get_extra_radiation(times).to_numpy(dtype=float)

    cs = pvlib.clearsky.ineichen(
        apparent_zenith=zen,
        airmass_absolute=am_abs,
        linke_turbidity=tl_values,
        altitude=elev,
        dni_extra=dni_extra,
    )
    ghi_cs = np.where(zen < 90.0, np.clip(np.nan_to_num(np.asarray(cs["ghi"], dtype=float), nan=0.0), 0.0, None), 0.0)
    dni_cs = np.where(zen < 90.0, np.clip(np.nan_to_num(np.asarray(cs["dni"], dtype=float), nan=0.0), 0.0, None), 0.0)
    dhi_cs = np.where(zen < 90.0, np.clip(np.nan_to_num(np.asarray(cs["dhi"], dtype=float), nan=0.0), 0.0, None), 0.0)

    return alt, zen, azi, ghi_cs, dni_cs, dhi_cs


def calibrate_monthly_linke_turbidity(
    site: str,
    s_df: pd.DataFrame,
    times_mid: pd.DatetimeIndex,
    lat: float,
    lon: float,
    elev: float,
    sol_zen_mid: np.ndarray,
    calib_end_year: int = CALIB_END_YEAR,
) -> tuple[Dict[int, float], List[dict]]:
    """
    Varsayılan Linke bulanıklık tablosunu, yalnızca eğitim yıllarındaki (<=2023)
    bulutsuz ve yüksek güneş açılı (zenith < 70° / elev > 20°) saatlerle kalibre eder.
    """
    # Tüm 12 ay için varsayılan pvlib değerlerini al
    ref_months = pd.DatetimeIndex([pd.Timestamp(2024, m, 15, tz=TIMEZONE) for m in range(1, 13)])
    default_tl_series = pvlib.clearsky.lookup_linke_turbidity(ref_months, lat, lon)
    default_tl_map = {m: float(default_tl_series.iloc[m - 1]) for m in range(1, 13)}

    press = pvlib.atmosphere.alt2pres(elev)
    am_rel_all = pvlib.atmosphere.get_relative_airmass(sol_zen_mid)
    am_abs_all = pvlib.atmosphere.get_absolute_airmass(am_rel_all, pressure=press)
    dni_extra_all = pvlib.irradiance.get_extra_radiation(times_mid).to_numpy(dtype=float)

    years = s_df["time"].dt.year.to_numpy()
    months = s_df["time"].dt.month.to_numpy()
    clouds = s_df["cloud_cover"].to_numpy(dtype=float)
    ghi_obs = s_df["ghi"].to_numpy(dtype=float)

    base_mask = (years <= calib_end_year) & (sol_zen_mid < 70.0) & (ghi_obs > 50.0)

    calib_map: Dict[int, float] = {}
    records: List[dict] = []

    for m in range(1, 13):
        m_mask = base_mask & (months == m)
        clear_mask = m_mask & (clouds == 0.0)
        source = "cloud==0"
        if clear_mask.sum() < 15:
            clear_mask = m_mask & (clouds <= 5.0)
            source = "cloud<=5"

        n_clear = int(clear_mask.sum())
        tl_def = default_tl_map[m]

        if n_clear >= 10:
            zen_c = sol_zen_mid[clear_mask]
            am_c = am_abs_all[clear_mask]
            dni_ex_c = dni_extra_all[clear_mask]
            ghi_c = ghi_obs[clear_mask]

            best_tl = tl_def
            best_mae = float("inf")
            for tl_cand in TL_GRID:
                cs_cand = pvlib.clearsky.ineichen(
                    apparent_zenith=zen_c,
                    airmass_absolute=am_c,
                    linke_turbidity=float(tl_cand),
                    altitude=elev,
                    dni_extra=dni_ex_c,
                )
                ghi_pred = np.nan_to_num(np.asarray(cs_cand["ghi"], dtype=float), nan=0.0)
                mae = float(np.mean(np.abs(ghi_pred - ghi_c)))
                if mae < best_mae:
                    best_mae = mae
                    best_tl = float(tl_cand)
            calib_map[m] = best_tl
        else:
            # Çok bulutlu ayda yeterli örnek yoksa varsayılanı güvenli aralığa kırp
            best_tl = float(np.clip(tl_def, 2.0, 4.5))
            best_mae = np.nan
            source = "fallback_default"
            calib_map[m] = best_tl

        records.append(
            {
                "site": site,
                "month": m,
                "tl_default": round(tl_def, 2),
                "tl_calibrated": round(best_tl, 2),
                "n_clear_hours_train": n_clear,
                "calib_source": source,
                "clear_mae_Wm2": round(best_mae, 2) if not np.isnan(best_mae) else np.nan,
            }
        )

    return calib_map, records


def kt_to_ac_mw(
    kt: np.ndarray | pd.Series,
    ghi_clear: np.ndarray | pd.Series,
    solar_zenith: np.ndarray | pd.Series,
    solar_azimuth: np.ndarray | pd.Series,
    temp_air: np.ndarray | pd.Series,
    wind_speed: np.ndarray | pd.Series,
    dry_days: np.ndarray | pd.Series,
    times: pd.DatetimeIndex | pd.Series,
    pdc_mw: float = 1.0,
    dc_ac_ratio: float = DEFAULT_DC_AC_RATIO,
    tilt: float = DEFAULT_TILT_DEG,
    azimuth: float = DEFAULT_AZIMUTH_DEG,
    gamma_pdc: float = DEFAULT_GAMMA_PDC,
    soiling_rate: float = DEFAULT_SOILING_RATE_PER_DAY,
    soiling_max: float = DEFAULT_SOILING_MAX_LOSS,
    eta_inv_nom: float = DEFAULT_ETA_INV_NOM,
    system_derate: float = DEFAULT_SYSTEM_DERATE,
    ghi_override: np.ndarray | pd.Series | None = None,
) -> np.ndarray:
    """
    Açık gökyüzü indeksi (k_t) veya doğrudan gözlenen GHI üzerinden:
    GHI -> Erbs ayrıştırma (DNI/DHI) -> Eğimli yüzey POA -> Kirlenme ->
    Faiman hücre sıcaklığı -> PVWatts DC/AC -> BOS sistem kaybı adımlarıyla AC MW üretir.
    """
    zen_arr = np.asarray(solar_zenith, dtype=float)
    azi_arr = np.asarray(solar_azimuth, dtype=float)
    tair_arr = np.nan_to_num(np.asarray(temp_air, dtype=float), nan=15.0)
    wind_arr = np.clip(np.nan_to_num(np.asarray(wind_speed, dtype=float), nan=1.5), 0.0, None)

    if ghi_override is not None:
        ghi_hat = np.clip(np.nan_to_num(np.asarray(ghi_override, dtype=float), nan=0.0), 0.0, 1300.0)
    else:
        kt_arr = np.clip(np.nan_to_num(np.asarray(kt, dtype=float), nan=0.0), 0.0, 1.15)
        ghi_clr_arr = np.clip(np.nan_to_num(np.asarray(ghi_clear, dtype=float), nan=0.0), 0.0, None)
        ghi_hat = kt_arr * ghi_clr_arr

    ghi_hat = np.where(zen_arr < 90.0, ghi_hat, 0.0)

    doy = pd.DatetimeIndex(times).dayofyear.to_numpy()
    erbs_out = pvlib.irradiance.erbs(ghi_hat, zen_arr, doy)
    dni_hat = np.clip(np.nan_to_num(np.asarray(erbs_out["dni"], dtype=float), nan=0.0), 0.0, 1300.0)
    dhi_hat = np.clip(np.nan_to_num(np.asarray(erbs_out["dhi"], dtype=float), nan=0.0), 0.0, 1000.0)

    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=tilt,
        surface_azimuth=azimuth,
        solar_zenith=zen_arr,
        solar_azimuth=azi_arr,
        dni=dni_hat,
        ghi=ghi_hat,
        dhi=dhi_hat,
    )
    poa_global = np.clip(np.nan_to_num(np.asarray(poa["poa_global"], dtype=float), nan=0.0), 0.0, None)
    poa_global = np.where(zen_arr < 90.0, poa_global, 0.0)

    loss_soil = soiling_loss_from_dry_days(dry_days, daily_rate=soiling_rate, max_loss=soiling_max)
    eff_irradiance = poa_global * (1.0 - loss_soil)

    temp_cell = pvlib.temperature.faiman(eff_irradiance, tair_arr, wind_arr)
    pdc_w = pvlib.pvsystem.pvwatts_dc(
        eff_irradiance,
        temp_cell,
        pdc0=pdc_mw * 1e6,
        gamma_pdc=gamma_pdc,
    )

    pac_nom_w = (pdc_mw / dc_ac_ratio) * 1e6
    inv_pdc0_w = pac_nom_w / eta_inv_nom
    pac_w = pvlib.inverter.pvwatts(pdc_w, pdc0=inv_pdc0_w, eta_inv_nom=eta_inv_nom) * system_derate

    # Gece bekleme (standby) negatif değerlerini temizle ve MW'ye çevir
    return np.clip(np.nan_to_num(np.asarray(pac_w, dtype=float), nan=0.0), 0.0, None) / 1e6


def build_features(
    weather_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    save: bool = True,
) -> pd.DataFrame:
    """Tüm sahalar için kalibre açık gökyüzü, k_t, kirlenme ve zaman özelliklerini üretir."""
    elev_map = dict(zip(meta_df["site"], meta_df["elevation"]))
    profile_map = dict(zip(meta_df["site"], meta_df["profile"]))
    processed_parts = []
    tl_records_all: List[dict] = []

    for site, grp in weather_df.groupby("site", sort=True):
        s_df = grp.sort_values("time").copy().reset_index(drop=True)
        times = pd.DatetimeIndex(s_df["time"])
        if times.tz is None:
            times = times.tz_localize(TIMEZONE)

        times_mid = times - pd.Timedelta(minutes=30)
        lat = float(s_df["lat"].iloc[0])
        lon = float(s_df["lon"].iloc[0])
        elev = float(elev_map.get(site, 800.0))

        # Orta nokta güneş konumu (POA ve YZ özellikleri için)
        loc = pvlib.location.Location(latitude=lat, longitude=lon, tz=TIMEZONE, altitude=elev, name=site)
        solpos_mid = loc.get_solarposition(times_mid)
        sol_alt_mid = solpos_mid["apparent_elevation"].to_numpy(dtype=float)
        sol_zen_mid = solpos_mid["apparent_zenith"].to_numpy(dtype=float)
        sol_azi_mid = solpos_mid["azimuth"].to_numpy(dtype=float)

        # Sızıntısız Linke bulanıklık kalibrasyonu (yalnızca <= 2023 eğitim yılları)
        calib_tl_map, site_tl_records = calibrate_monthly_linke_turbidity(
            site=site,
            s_df=s_df,
            times_mid=times_mid,
            lat=lat,
            lon=lon,
            elev=elev,
            sol_zen_mid=sol_zen_mid,
        )
        tl_records_all.extend(site_tl_records)
        tl_arr = s_df["time"].dt.month.map(calib_tl_map).to_numpy(dtype=float)

        # Saatlik pencere ortalamalı (3 alt adımlı) açık gökyüzü ışınımı
        ghi_sub_sum = np.zeros(len(s_df), dtype=float)
        dni_sub_sum = np.zeros(len(s_df), dtype=float)
        dhi_sub_sum = np.zeros(len(s_df), dtype=float)
        for off_min in SUBSTEP_OFFSETS_MIN:
            _, _, _, ghi_s, dni_s, dhi_s = _ineichen_arrays(
                times=times + pd.Timedelta(minutes=off_min),
                lat=lat,
                lon=lon,
                elev=elev,
                tl_values=tl_arr,
            )
            ghi_sub_sum += ghi_s
            dni_sub_sum += dni_s
            dhi_sub_sum += dhi_s

        n_steps = float(len(SUBSTEP_OFFSETS_MIN))
        s_df["profile"] = profile_map.get(site, "bilinmiyor")
        s_df["elevation"] = elev
        s_df["solar_elevation"] = sol_alt_mid
        s_df["solar_zenith"] = sol_zen_mid
        s_df["solar_azimuth"] = sol_azi_mid
        s_df["tl_calibrated"] = tl_arr
        s_df["ghi_clear"] = ghi_sub_sum / n_steps
        s_df["dni_clear"] = dni_sub_sum / n_steps
        s_df["dhi_clear"] = dhi_sub_sum / n_steps

        # YZ hedef/metrik maskesi: alçak güneş gürültüsünü önlemek için >=10° ve >=50 W/m²
        s_df["is_daytime"] = (s_df["solar_elevation"] >= 10.0) & (s_df["ghi_clear"] >= 50.0)

        kt_raw = np.divide(
            s_df["ghi"].to_numpy(dtype=float),
            s_df["ghi_clear"].to_numpy(dtype=float),
            out=np.zeros(len(s_df), dtype=float),
            where=s_df["ghi_clear"].to_numpy(dtype=float) > 0.0,
        )
        s_df["kt"] = np.where(s_df["is_daytime"], np.clip(kt_raw, 0.0, 1.15), np.nan)

        # Yağışsız ardışık gün (soiling) sayacı
        s_df["dry_days"] = compute_dry_days_no_leak(s_df)
        s_df["soiling_loss"] = soiling_loss_from_dry_days(s_df["dry_days"])

        # Döngüsel zaman kodlaması (23:00 ve 00:00 komşuluğu için)
        hour = s_df["time"].dt.hour.to_numpy(dtype=float)
        doy = s_df["time"].dt.dayofyear.to_numpy(dtype=float)
        s_df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        s_df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        s_df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
        s_df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

        # Sızıntısız gecikmeli (lag) ve geçmiş pencere özellikleri
        s_df["temp_lag24"] = s_df["temp_air"].shift(24)
        s_df["cloud_lag24"] = s_df["cloud_cover"].shift(24)
        s_df["humidity_lag24"] = s_df["humidity"].shift(24)
        s_df["kt_lag24"] = s_df["kt"].shift(24)
        s_df["kt_lag48"] = s_df["kt"].shift(48)
        s_df["kt_roll_prev24h"] = s_df["kt"].shift(1).rolling(window=24, min_periods=1).mean()
        s_df["rain_prev24h"] = s_df["precipitation"].shift(1).rolling(window=24, min_periods=1).sum()

        # Gerçek fiziksel AC üretim: doğrudan gözlenen GHI ile (sabah/akşam kaybı yok)
        s_df["ac_mw_1mwp"] = kt_to_ac_mw(
            kt=np.zeros(len(s_df)),
            ghi_clear=s_df["ghi_clear"],
            solar_zenith=s_df["solar_zenith"],
            solar_azimuth=s_df["solar_azimuth"],
            temp_air=s_df["temp_air"],
            wind_speed=s_df["wind_speed"],
            dry_days=s_df["dry_days"],
            times=times_mid,
            pdc_mw=1.0,
            ghi_override=s_df["ghi"],
        )

        # Teorik açık gökyüzü ve kirlenmesiz üretim referansı
        s_df["ac_mw_1mwp_clean_clear"] = kt_to_ac_mw(
            kt=np.where(s_df["solar_elevation"] > 0.0, 1.0, 0.0),
            ghi_clear=s_df["ghi_clear"],
            solar_zenith=s_df["solar_zenith"],
            solar_azimuth=s_df["solar_azimuth"],
            temp_air=s_df["temp_air"],
            wind_speed=s_df["wind_speed"],
            dry_days=np.zeros(len(s_df)),
            times=times_mid,
            pdc_mw=1.0,
        )

        processed_parts.append(s_df)

    features_df = pd.concat(processed_parts, ignore_index=True)

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        features_df.to_parquet(FEATURES_CACHE_PATH, index=False)
        tl_df = pd.DataFrame(tl_records_all)
        tl_df.to_csv(CALIB_TL_CSV_PATH, index=False)
        print(f"Kaydedildi: {FEATURES_CACHE_PATH} ({len(features_df):,} satır)")
        print(f"Kaydedildi: {CALIB_TL_CSV_PATH}")

    return features_df


def load_features(force_rebuild: bool = False) -> pd.DataFrame:
    """İşlenmiş özellik tablosunu yerelden okur; yoksa sıfırdan oluşturur."""
    if not force_rebuild and FEATURES_CACHE_PATH.exists():
        df = pd.read_parquet(FEATURES_CACHE_PATH)
        if df["time"].dt.tz is None:
            df["time"] = df["time"].dt.tz_localize(TIMEZONE)
        return df

    weather_df, meta_df = load_weather_data(force_refresh=False)
    return build_features(weather_df, meta_df, save=True)


def print_physics_check(df: pd.DataFrame) -> None:
    """Fiziksel tutarlılık ve k_t kalibrasyon kontrol özetini terminale basar."""
    day_df = df[df["is_daytime"]]
    years = df["time"].dt.year.nunique()

    summary = df.groupby("site").agg(
        yillik_mwh_per_mwp=("ac_mw_1mwp", lambda s: s.sum() / years),
        maks_kurak_gun=("dry_days", "max"),
        ort_kirlenme_yuzde=("soiling_loss", lambda s: s.mean() * 100.0),
    )
    summary["ort_kt_gunduz"] = day_df.groupby("site")["kt"].mean()

    print("\n--- Fiziksel GES Doğrulama Özeti (1 MWp, %8 BOS Kaybı Dahil) ---")
    print(summary.round(3).to_string())

    print("\n--- Kalibre Edilmiş k_t Dağılımı (Tüm Sahalar, Gündüz >=10°) ---")
    print(day_df[["ghi", "ghi_clear", "kt"]].describe().round(3).to_string())
    print(f"kt >= 1.00 oranı (%): {(day_df['kt'] >= 1.0).mean() * 100:.2f}")
    print(f"kt >= 1.14 (clipping) oranı (%): {(day_df['kt'] >= 1.14).mean() * 100:.2f}")

    if CALIB_TL_CSV_PATH.exists():
        tl_df = pd.read_csv(CALIB_TL_CSV_PATH)
        alpu_tl = tl_df[tl_df["site"] == "Alpu"]
        print("\n--- Alpu Varsayılan vs Kalibre Linke Turbidity (2021-2023) ---")
        print(alpu_tl.to_string(index=False))

    jul = df[(df["site"] == "Alpu") & (df["time"].dt.date.astype(str) == "2024-07-29")]
    if not jul.empty:
        print("\n--- Bulutsuz Gün Kontrolü: 2024-07-29 Alpu (Test Yılına Yakın) ---")
        cols = ["time", "solar_elevation", "ghi", "ghi_clear", "kt"]
        print(jul[(jul["time"].dt.hour >= 6) & (jul["time"].dt.hour <= 20)][cols].round(2).to_string(index=False))


if __name__ == "__main__":
    feat_df = load_features(force_rebuild=True)
    print_physics_check(feat_df)
