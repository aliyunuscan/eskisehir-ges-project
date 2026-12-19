"""
Eskişehir temsili 34.5 kV OG dağıtım fideri, AC yük akışı (pandapower),
yıllık kayıp/ters güç akışı analizi ve Hosting Capacity tarama modülü.

Not: Kurum (OEDAŞ/TEİAŞ) özel şebeke envanteri yerine akademik gösterim
amaçlı standart 34.5/0.4 kV ekipman ve ACSR hat parametreleri kullanılmıştır.

Çalıştırma (proje ana klasöründen):
    python -m src.grid_sim
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pandapower as pp

from src.data_loader import TIMEZONE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

FEATURES_PATH = PROCESSED_DIR / "eskisehir_features.parquet"
AI_PREDS_PATH = PROCESSED_DIR / "ai_test_predictions_2025.parquet"

GRID_INPUTS_PATH = PROCESSED_DIR / "grid_inputs_2025.parquet"
GRID_BASE_PATH = PROCESSED_DIR / "grid_hourly_base_2025.parquet"
GRID_REF_P10_PATH = PROCESSED_DIR / "grid_hourly_ref_p10_2025.parquet"
GRID_REF_P50_PATH = PROCESSED_DIR / "grid_hourly_ref_p50_2025.parquet"
GRID_REF_P90_PATH = PROCESSED_DIR / "grid_hourly_ref_p90_2025.parquet"
GRID_HC_CURVE_PATH = PROCESSED_DIR / "grid_loss_hc_curve.csv"
GRID_META_PATH = PROCESSED_DIR / "grid_topology_meta.json"

HAS_NUMBA = importlib.util.find_spec("numba") is not None

# Şebeke planlama ve çalışma sınırları (muhafazakar OG planlama kriteri)
VN_MV_KV = 34.5
VN_LV_KV = 0.4
SLACK_VM_PU = 1.01
V_MIN_LIMIT_PU = 0.95
V_MAX_LIMIT_PU = 1.05
LOADING_LIMIT_PCT = 100.0
LOAD_PF = 0.95
TAN_PHI_LOAD = math.tan(math.acos(LOAD_PF))  # ~0.3287

# Referans toplam kurulu GES gücü (2025 tam yıl senaryo ve trafo ömrü beslemesi için)
REF_PV_TOTAL_MWP = 6.0

# Ana Trafo Merkezi (TM) temsili konumu (Eskişehir doğu çıkış koridoru)
TM_INFO = {
    "id": "TM",
    "name": "Eskişehir TM (34.5 kV)",
    "lat": 39.7750,
    "lon": 30.5150,
}

# 6 dağıtım trafosu bölgesi (toplam kurulu trafo gücü = 8.10 MVA)
# Her bölge ilgili ilçenin gerçek 2025 meteoroloji/YZ serisiyle eşleşir.
NODES_CONFIG: List[Dict[str, object]] = [
    {
        "id": "T1",
        "name": "T1_Odunpazari_Konut",
        "site": "Odunpazari",
        "profile": "kentsel_konut",
        "sn_mva": 1.00,
        "peak_load_mw": 0.78,
        "pv_weight": 0.08,
        "lat": 39.7650,
        "lon": 30.5450,
        "vk_percent": 4.5,
        "vkr_percent": 1.10,
        "pfe_kw": 1.5,
    },
    {
        "id": "T2",
        "name": "T2_Tepebasi_Ticari",
        "site": "Tepebasi",
        "profile": "kentsel_ticari",
        "sn_mva": 1.25,
        "peak_load_mw": 0.95,
        "pv_weight": 0.12,
        "lat": 39.7820,
        "lon": 30.5800,
        "vk_percent": 4.5,
        "vkr_percent": 1.05,
        "pfe_kw": 1.8,
    },
    {
        "id": "T3",
        "name": "T3_Alpu_Tarimsal",
        "site": "Alpu",
        "profile": "kirsal_tarimsal",
        "sn_mva": 1.00,
        "peak_load_mw": 0.82,
        "pv_weight": 0.15,
        "lat": 39.7760,
        "lon": 30.6300,
        "vk_percent": 4.5,
        "vkr_percent": 1.10,
        "pfe_kw": 1.5,
    },
    {
        "id": "T4",
        "name": "T4_Seyitgazi_Arazi",
        "site": "Seyitgazi",
        "profile": "arazi_ges",
        "sn_mva": 1.60,
        "peak_load_mw": 1.05,
        "pv_weight": 0.20,
        "lat": 39.7400,
        "lon": 30.6050,
        "vk_percent": 5.0,
        "vkr_percent": 1.00,
        "pfe_kw": 2.2,
    },
    {
        "id": "T5",
        "name": "T5_Mahmudiye_Tarimsal",
        "site": "Mahmudiye",
        "profile": "kirsal_tarimsal",
        "sn_mva": 1.25,
        "peak_load_mw": 0.96,
        "pv_weight": 0.20,
        "lat": 39.7620,
        "lon": 30.6800,
        "vk_percent": 4.5,
        "vkr_percent": 1.05,
        "pfe_kw": 1.8,
    },
    {
        "id": "T6",
        "name": "T6_Sivrihisar_Arazi",
        "site": "Sivrihisar",
        "profile": "arazi_ges",
        "sn_mva": 2.00,
        "peak_load_mw": 1.15,
        "pv_weight": 0.25,
        "lat": 39.7720,
        "lon": 30.7350,
        "vk_percent": 5.5,
        "vkr_percent": 0.95,
        "pfe_kw": 2.6,
    },
]

# ACSR hat iletken parametreleri (temsili 34.5 kV havai hat)
CONDUCTORS: Dict[str, Dict[str, float]] = {
    "Pigeon_3_0": {"r_ohm_per_km": 0.34, "x_ohm_per_km": 0.38, "c_nf_per_km": 9.0, "max_i_ka": 0.30},
    "Raven_1_0": {"r_ohm_per_km": 0.54, "x_ohm_per_km": 0.39, "c_nf_per_km": 8.6, "max_i_ka": 0.22},
}

# Dallı radyal topoloji: ana omurga (TM->T1->T2->T3->T5->T6) + yan kol (T2->T4)
LINES_CONFIG: List[Dict[str, object]] = [
    {"id": "L1", "from": "TM", "to": "T1", "length_km": 3.0, "conductor": "Pigeon_3_0"},
    {"id": "L2", "from": "T1", "to": "T2", "length_km": 3.8, "conductor": "Pigeon_3_0"},
    {"id": "L3", "from": "T2", "to": "T3", "length_km": 4.6, "conductor": "Pigeon_3_0"},
    {"id": "L4", "from": "T2", "to": "T4", "length_km": 5.5, "conductor": "Raven_1_0"},
    {"id": "L5", "from": "T3", "to": "T5", "length_km": 4.8, "conductor": "Raven_1_0"},
    {"id": "L6", "from": "T5", "to": "T6", "length_km": 5.2, "conductor": "Raven_1_0"},
]

NODE_IDS: List[str] = [str(n["id"]) for n in NODES_CONFIG]
SITE_TO_NODE: Dict[str, str] = {str(n["site"]): str(n["id"]) for n in NODES_CONFIG}


def _profile_load_multiplier(profile: str, hour: np.ndarray, month: np.ndarray, dow: np.ndarray, temp: np.ndarray) -> np.ndarray:
    """
    Saha tipine ve Eskişehir sıcaklığına duyarlı saatlik normalize yük katsayısı (0.15..1.00).
    """
    is_weekend = (dow >= 5).astype(float)
    heat_boost = np.clip((temp - 25.0) / 15.0, 0.0, 1.0)
    cold_boost = np.clip((8.0 - temp) / 18.0, 0.0, 1.0)

    if profile == "kentsel_konut":
        diurnal = (
            0.38
            + 0.18 * np.exp(-0.5 * ((hour - 8.5) / 2.2) ** 2)
            + 0.44 * np.exp(-0.5 * ((hour - 20.0) / 2.6) ** 2)
        )
        season = 0.88 + 0.10 * heat_boost + 0.12 * cold_boost
        mult = diurnal * season * (1.0 + 0.04 * is_weekend)

    elif profile == "kentsel_ticari":
        diurnal = (
            0.28
            + 0.62 * np.exp(-0.5 * ((hour - 13.5) / 3.8) ** 2)
            + 0.12 * np.exp(-0.5 * ((hour - 19.0) / 2.0) ** 2)
        )
        wk_factor = 1.0 - 0.30 * is_weekend
        season = 0.86 + 0.18 * heat_boost + 0.07 * cold_boost
        mult = diurnal * wk_factor * season

    elif profile == "kirsal_tarimsal":
        is_irrig_season = np.isin(month, [5, 6, 7, 8, 9]).astype(float)
        base_diurnal = 0.28 + 0.22 * np.exp(-0.5 * ((hour - 19.5) / 3.0) ** 2)
        # Yaz sıcaklarında gündüz sulama pompası yükü
        irrig_bump = is_irrig_season * (0.48 * np.exp(-0.5 * ((hour - 12.5) / 4.0) ** 2))
        season = 0.78 + 0.24 * heat_boost + 0.08 * cold_boost
        mult = (base_diurnal + irrig_bump) * season

    else:  # arazi_ges / kırsal karma yük (görece daha düşük ama yaz-kış dengeli)
        is_irrig_season = np.isin(month, [5, 6, 7, 8, 9]).astype(float)
        base_diurnal = (
            0.30
            + 0.28 * np.exp(-0.5 * ((hour - 14.0) / 4.5) ** 2)
            + 0.22 * np.exp(-0.5 * ((hour - 20.0) / 2.8) ** 2)
        )
        irrig_bump = is_irrig_season * (0.22 * np.exp(-0.5 * ((hour - 13.0) / 3.5) ** 2))
        season = 0.82 + 0.16 * heat_boost + 0.10 * cold_boost
        mult = (base_diurnal + irrig_bump) * season

    p995 = float(np.percentile(mult, 99.5))
    return np.clip(mult / max(p995, 1e-6), 0.15, 1.00)


def build_aligned_grid_inputs_2025(save: bool = True) -> pd.DataFrame:
    """
    2025 yılı tam 8.760 saati için 6 bölgenin yük, sıcaklık ve
    1 MWp referans PV (actual / P10 / P50 / P90) serilerini tek tabloda birleştirir.
    """
    feat_df = pd.read_parquet(FEATURES_PATH)
    if feat_df["time"].dt.tz is None:
        feat_df["time"] = feat_df["time"].dt.tz_localize(TIMEZONE)
    feat_2025 = feat_df[feat_df["time"].dt.year == 2025][
        ["time", "site", "temp_air", "ghi", "precipitation", "dry_days", "ac_mw_1mwp"]
    ].copy()

    preds_df = pd.read_parquet(AI_PREDS_PATH)
    if preds_df["time"].dt.tz is None:
        preds_df["time"] = preds_df["time"].dt.tz_localize(TIMEZONE)
    preds_cols = preds_df[["time", "site", "p10_ac_mw", "p50_ac_mw", "p90_ac_mw"]].copy()

    merged = feat_2025.merge(preds_cols, on=["time", "site"], how="left")
    for c in ["p10_ac_mw", "p50_ac_mw", "p90_ac_mw"]:
        # Gece veya <=10° açılarda YZ tahmini yoksa fiziksel ac_mw_1mwp (≈0) kullan
        merged[c] = merged[c].fillna(merged["ac_mw_1mwp"]).clip(0.0, None)

    times_sorted = np.sort(merged["time"].unique())
    out = pd.DataFrame({"time": pd.DatetimeIndex(times_sorted)})
    if out["time"].dt.tz is None:
        out["time"] = out["time"].dt.tz_localize(TIMEZONE)

    hour = out["time"].dt.hour.to_numpy(dtype=float)
    month = out["time"].dt.month.to_numpy(dtype=int)
    dow = out["time"].dt.dayofweek.to_numpy(dtype=int)

    for node in NODES_CONFIG:
        nid = str(node["id"])
        site = str(node["site"])
        profile = str(node["profile"])
        peak_mw = float(node["peak_load_mw"])

        s_df = merged[merged["site"] == site].sort_values("time").reset_index(drop=True)
        temp_arr = s_df["temp_air"].to_numpy(dtype=float)
        mult = _profile_load_multiplier(profile, hour, month, dow, temp_arr)

        out[f"temp_{nid}"] = temp_arr
        out[f"load_mw_{nid}"] = np.round(mult * peak_mw, 5)
        out[f"pv_actual_{nid}"] = s_df["ac_mw_1mwp"].to_numpy(dtype=float)
        out[f"pv_p10_{nid}"] = s_df["p10_ac_mw"].to_numpy(dtype=float)
        out[f"pv_p50_{nid}"] = s_df["p50_ac_mw"].to_numpy(dtype=float)
        out[f"pv_p90_{nid}"] = s_df["p90_ac_mw"].to_numpy(dtype=float)

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out.to_parquet(GRID_INPUTS_PATH, index=False)
        print(f"Kaydedildi: {GRID_INPUTS_PATH} ({len(out):,} saat)")

    return out


def create_feeder_network() -> tuple[pp.pandapowerNet, Dict[str, int], Dict[str, int], Dict[str, int], Dict[str, int]]:
    """Dallı 34.5/0.4 kV Eskişehir temsili dağıtım fiderini pandapower'da kurar."""
    net = pp.create_empty_network(name="Eskisehir_34k5_OG_Fideri")

    mv_buses: Dict[str, int] = {}
    lv_buses: Dict[str, int] = {}
    trafo_idx: Dict[str, int] = {}
    line_idx: Dict[str, int] = {}

    mv_buses["TM"] = pp.create_bus(net, vn_kv=VN_MV_KV, name=str(TM_INFO["name"]))
    pp.create_ext_grid(net, bus=mv_buses["TM"], vm_pu=SLACK_VM_PU, name="TM_154_34k5")

    for node in NODES_CONFIG:
        nid = str(node["id"])
        mv_buses[nid] = pp.create_bus(net, vn_kv=VN_MV_KV, name=f"MV_{node['name']}")
        lv_buses[nid] = pp.create_bus(net, vn_kv=VN_LV_KV, name=f"LV_{node['name']}")

        trafo_idx[nid] = pp.create_transformer_from_parameters(
            net,
            hv_bus=mv_buses[nid],
            lv_bus=lv_buses[nid],
            sn_mva=float(node["sn_mva"]),
            vn_hv_kv=VN_MV_KV,
            vn_lv_kv=VN_LV_KV,
            vk_percent=float(node["vk_percent"]),
            vkr_percent=float(node["vkr_percent"]),
            pfe_kw=float(node["pfe_kw"]),
            i0_percent=0.30,
            shift_degree=0,
            name=str(node["name"]),
        )

        # Sıra deterministik olsun diye yük ve sgen aynı node döngüsünde oluşturulur
        pp.create_load(net, bus=lv_buses[nid], p_mw=0.1, q_mvar=0.03, name=f"Load_{nid}")
        pp.create_sgen(net, bus=lv_buses[nid], p_mw=0.0, q_mvar=0.0, name=f"PV_{nid}")

    for ln in LINES_CONFIG:
        lid = str(ln["id"])
        cond = CONDUCTORS[str(ln["conductor"])]
        line_idx[lid] = pp.create_line_from_parameters(
            net,
            from_bus=mv_buses[str(ln["from"])],
            to_bus=mv_buses[str(ln["to"])],
            length_km=float(ln["length_km"]),
            r_ohm_per_km=cond["r_ohm_per_km"],
            x_ohm_per_km=cond["x_ohm_per_km"],
            c_nf_per_km=cond["c_nf_per_km"],
            max_i_ka=cond["max_i_ka"],
            name=f"{lid}_{ln['from']}_{ln['to']}",
        )

    return net, mv_buses, lv_buses, trafo_idx, line_idx


def _run_pf_safe(net: pp.pandapowerNet, init_mode: str = "results") -> None:
    try:
        pp.runpp(
            net,
            algorithm="nr",
            init=init_mode,
            numba=HAS_NUMBA,
            check_connectivity=False,
            calculate_voltage_angles=False,
        )
    except Exception:
        pp.runpp(
            net,
            algorithm="nr",
            init="flat",
            numba=HAS_NUMBA,
            check_connectivity=False,
            calculate_voltage_angles=False,
        )


def get_pv_weights(allocation: str = "weighted") -> np.ndarray:
    if allocation == "uniform":
        return np.full(len(NODES_CONFIG), 1.0 / len(NODES_CONFIG), dtype=float)
    return np.array([float(n["pv_weight"]) for n in NODES_CONFIG], dtype=float)


def solve_snapshot(
    inputs_df: pd.DataFrame,
    timestamp: pd.Timestamp | int,
    total_pdc_mw: float,
    scenario: str = "p50",
    allocation: str = "weighted",
    slack_vm_pu: float = SLACK_VM_PU,
) -> dict:
    """
    Streamlit Sekme 3 canlı slider'ı için tek saatlik AC yük akışı çözer.
    timestamp: DatetimeIndex ile eşleşen Timestamp veya satır indeksi (0..8759).
    """
    if isinstance(timestamp, (int, np.integer)):
        row = inputs_df.iloc[int(timestamp)]
    else:
        ts = pd.Timestamp(timestamp)
        if ts.tzinfo is None:
            ts = ts.tz_localize(TIMEZONE)
        matches = inputs_df.index[inputs_df["time"] == ts]
        row = inputs_df.loc[matches[0]] if len(matches) > 0 else inputs_df.iloc[0]

    net, mv_buses, lv_buses, trafo_idx, line_idx = create_feeder_network()
    net.ext_grid.loc[0, "vm_pu"] = float(slack_vm_pu)

    weights = get_pv_weights(allocation)
    p_loads = np.array([float(row[f"load_mw_{nid}"]) for nid in NODE_IDS], dtype=float)
    q_loads = p_loads * TAN_PHI_LOAD
    pv_unit = np.array([float(row[f"pv_{scenario}_{nid}"]) for nid in NODE_IDS], dtype=float)
    p_pvs = pv_unit * float(total_pdc_mw) * weights

    net.load["p_mw"] = p_loads
    net.load["q_mvar"] = q_loads
    net.sgen["p_mw"] = p_pvs
    net.sgen["q_mvar"] = 0.0

    _run_pf_safe(net, init_mode="flat")

    buses_out = [
        {
            "id": "TM",
            "name": str(TM_INFO["name"]),
            "site": "TM",
            "lat": float(TM_INFO["lat"]),
            "lon": float(TM_INFO["lon"]),
            "v_mv_pu": float(net.res_bus.at[mv_buses["TM"], "vm_pu"]),
            "v_lv_pu": float(net.res_bus.at[mv_buses["TM"], "vm_pu"]),
            "trafo_loading_pct": 0.0,
            "load_mw": 0.0,
            "pv_mw": 0.0,
            "p_trafo_hv_mw": float(net.res_ext_grid.at[0, "p_mw"]),
        }
    ]
    for i, node in enumerate(NODES_CONFIG):
        nid = str(node["id"])
        buses_out.append(
            {
                "id": nid,
                "name": str(node["name"]),
                "site": str(node["site"]),
                "sn_mva": float(node["sn_mva"]),
                "lat": float(node["lat"]),
                "lon": float(node["lon"]),
                "v_mv_pu": float(net.res_bus.at[mv_buses[nid], "vm_pu"]),
                "v_lv_pu": float(net.res_bus.at[lv_buses[nid], "vm_pu"]),
                "trafo_loading_pct": float(net.res_trafo.at[trafo_idx[nid], "loading_percent"]),
                "load_mw": float(p_loads[i]),
                "pv_mw": float(p_pvs[i]),
                "p_trafo_hv_mw": float(net.res_trafo.at[trafo_idx[nid], "p_hv_mw"]),
            }
        )

    coord_map = {b["id"]: (b["lon"], b["lat"]) for b in buses_out}
    lines_out = []
    for ln in LINES_CONFIG:
        lid = str(ln["id"])
        idx = line_idx[lid]
        fr, to = str(ln["from"]), str(ln["to"])
        lines_out.append(
            {
                "id": lid,
                "from": fr,
                "to": to,
                "from_lon": coord_map[fr][0],
                "from_lat": coord_map[fr][1],
                "to_lon": coord_map[to][0],
                "to_lat": coord_map[to][1],
                "length_km": float(ln["length_km"]),
                "conductor": str(ln["conductor"]),
                "loading_pct": float(net.res_line.at[idx, "loading_percent"]),
                "pl_kw": float(net.res_line.at[idx, "pl_mw"]) * 1000.0,
                "p_from_mw": float(net.res_line.at[idx, "p_from_mw"]),
            }
        )

    ext_p = float(net.res_ext_grid.at[0, "p_mw"])
    line_loss = float(net.res_line["pl_mw"].sum())
    trafo_loss = float(net.res_trafo["pl_mw"].sum())
    v_all = np.array([b["v_mv_pu"] for b in buses_out[1:]] + [b["v_lv_pu"] for b in buses_out[1:]], dtype=float)

    return {
        "time": str(row["time"]),
        "scenario": scenario,
        "total_pdc_mw": float(total_pdc_mw),
        "ext_p_mw": ext_p,
        "reverse_flow": ext_p < -1e-6,
        "total_load_mw": float(p_loads.sum()),
        "total_pv_mw": float(p_pvs.sum()),
        "line_loss_mw": line_loss,
        "trafo_loss_mw": trafo_loss,
        "total_loss_mw": line_loss + trafo_loss,
        "v_min_pu": float(v_all.min()),
        "v_max_pu": float(v_all.max()),
        "line_max_loading_pct": float(net.res_line["loading_percent"].max()),
        "trafo_max_loading_pct": float(net.res_trafo["loading_percent"].max()),
        "buses": buses_out,
        "lines": lines_out,
    }


def simulate_year_scenario(
    inputs_df: pd.DataFrame,
    total_pdc_mw: float,
    scenario: str = "p50",
    allocation: str = "weighted",
    baseline_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    8.760 saatlik tam 2025 AC güç akışını çözer.
    baseline_df verilirse gece (PV=0) saatleri doğrudan kopyalanarak süre yarıya iner.
    """
    n_hours = len(inputs_df)
    n_nodes = len(NODE_IDS)
    weights = get_pv_weights(allocation)

    loads_mat = inputs_df[[f"load_mw_{nid}" for nid in NODE_IDS]].to_numpy(dtype=float)
    q_loads_mat = loads_mat * TAN_PHI_LOAD
    if total_pdc_mw > 0.0:
        pv_unit_mat = inputs_df[[f"pv_{scenario}_{nid}" for nid in NODE_IDS]].to_numpy(dtype=float)
        pv_mat = pv_unit_mat * float(total_pdc_mw) * weights[None, :]
    else:
        pv_mat = np.zeros_like(loads_mat)

    net, mv_buses, lv_buses, trafo_idx, _ = create_feeder_network()
    mv_bus_arr = np.array([mv_buses[nid] for nid in NODE_IDS], dtype=int)
    lv_bus_arr = np.array([lv_buses[nid] for nid in NODE_IDS], dtype=int)
    tr_arr = np.array([trafo_idx[nid] for nid in NODE_IDS], dtype=int)

    # Çıktı dizileri
    ext_p = np.zeros(n_hours, dtype=float)
    ext_q = np.zeros(n_hours, dtype=float)
    line_loss = np.zeros(n_hours, dtype=float)
    trafo_loss = np.zeros(n_hours, dtype=float)
    v_min = np.zeros(n_hours, dtype=float)
    v_max = np.zeros(n_hours, dtype=float)
    line_max_load = np.zeros(n_hours, dtype=float)
    trafo_max_load = np.zeros(n_hours, dtype=float)
    tr_load_pct_mat = np.zeros((n_hours, n_nodes), dtype=float)
    tr_p_hv_mat = np.zeros((n_hours, n_nodes), dtype=float)
    v_mv_mat = np.zeros((n_hours, n_nodes), dtype=float)
    v_lv_mat = np.zeros((n_hours, n_nodes), dtype=float)

    use_base = baseline_df is not None and len(baseline_df) == n_hours
    if use_base:
        ext_p[:] = baseline_df["ext_p_mw"].to_numpy(dtype=float)
        ext_q[:] = baseline_df["ext_q_mvar"].to_numpy(dtype=float)
        line_loss[:] = baseline_df["line_loss_mw"].to_numpy(dtype=float)
        trafo_loss[:] = baseline_df["trafo_loss_mw"].to_numpy(dtype=float)
        v_min[:] = baseline_df["v_min_pu"].to_numpy(dtype=float)
        v_max[:] = baseline_df["v_max_pu"].to_numpy(dtype=float)
        line_max_load[:] = baseline_df["line_max_loading_pct"].to_numpy(dtype=float)
        trafo_max_load[:] = baseline_df["trafo_max_loading_pct"].to_numpy(dtype=float)
        for j, nid in enumerate(NODE_IDS):
            tr_load_pct_mat[:, j] = baseline_df[f"load_pct_{nid}"].to_numpy(dtype=float)
            tr_p_hv_mat[:, j] = baseline_df[f"p_trafo_{nid}"].to_numpy(dtype=float)
            v_mv_mat[:, j] = baseline_df[f"v_mv_{nid}"].to_numpy(dtype=float)
            v_lv_mat[:, j] = baseline_df[f"v_lv_{nid}"].to_numpy(dtype=float)
        solve_indices = np.flatnonzero(pv_mat.sum(axis=1) > 1e-7)
    else:
        solve_indices = np.arange(n_hours)

    first_solve = True
    for i in solve_indices:
        net.load["p_mw"] = loads_mat[i]
        net.load["q_mvar"] = q_loads_mat[i]
        net.sgen["p_mw"] = pv_mat[i]
        _run_pf_safe(net, init_mode="flat" if first_solve else "results")
        first_solve = False

        ext_p[i] = float(net.res_ext_grid.at[0, "p_mw"])
        ext_q[i] = float(net.res_ext_grid.at[0, "q_mvar"])
        line_loss[i] = float(net.res_line["pl_mw"].to_numpy().sum())
        trafo_loss[i] = float(net.res_trafo["pl_mw"].to_numpy().sum())

        vm_mv = net.res_bus["vm_pu"].to_numpy()[mv_bus_arr]
        vm_lv = net.res_bus["vm_pu"].to_numpy()[lv_bus_arr]
        v_mv_mat[i] = vm_mv
        v_lv_mat[i] = vm_lv
        v_min[i] = float(min(vm_mv.min(), vm_lv.min()))
        v_max[i] = float(max(vm_mv.max(), vm_lv.max()))

        line_max_load[i] = float(net.res_line["loading_percent"].to_numpy().max())
        tl = net.res_trafo["loading_percent"].to_numpy()[tr_arr]
        tr_load_pct_mat[i] = tl
        trafo_max_load[i] = float(tl.max())
        tr_p_hv_mat[i] = net.res_trafo["p_hv_mw"].to_numpy()[tr_arr]

    res = pd.DataFrame(
        {
            "time": inputs_df["time"],
            "ext_p_mw": ext_p,
            "ext_q_mvar": ext_q,
            "line_loss_mw": line_loss,
            "trafo_loss_mw": trafo_loss,
            "total_loss_mw": line_loss + trafo_loss,
            "total_load_mw": loads_mat.sum(axis=1),
            "total_pv_mw": pv_mat.sum(axis=1),
            "v_min_pu": v_min,
            "v_max_pu": v_max,
            "line_max_loading_pct": line_max_load,
            "trafo_max_loading_pct": trafo_max_load,
            "reverse_flow": ext_p < -1e-6,
        }
    )
    for j, nid in enumerate(NODE_IDS):
        res[f"load_pct_{nid}"] = tr_load_pct_mat[:, j]
        res[f"p_trafo_{nid}"] = tr_p_hv_mat[:, j]
        res[f"v_mv_{nid}"] = v_mv_mat[:, j]
        res[f"v_lv_{nid}"] = v_lv_mat[:, j]

    return res


def run_loss_and_hosting_capacity_sweep(
    inputs_df: pd.DataFrame,
    mw_grid: np.ndarray | None = None,
    allocation: str = "weighted",
) -> Tuple[pd.DataFrame, dict]:
    """
    0..16 MWp aralığında:
    - Yıllık U-şekilli kayıp eğrisini (her 4. saat = 2.190 saat x4 ölçekli, hızlı ve hassas)
    - P50 ve P90 için en kritik 72 saatten Hosting Capacity gerilim/termal zarflarını hesaplar.
    """
    if mw_grid is None:
        mw_grid = np.arange(0.0, 16.5, 0.5)

    weights = get_pv_weights(allocation)
    loads_all = inputs_df[[f"load_mw_{nid}" for nid in NODE_IDS]].to_numpy(dtype=float)
    pv_p50_all = inputs_df[[f"pv_p50_{nid}" for nid in NODE_IDS]].to_numpy(dtype=float)
    pv_p90_all = inputs_df[[f"pv_p90_{nid}" for nid in NODE_IDS]].to_numpy(dtype=float)

    # Yıllık kayıp eğrisi için düzenli 4 saatte 1 örnekleme (2.190 saat, %0.5'in altında sapma)
    sample_idx = np.arange(0, len(inputs_df), 4)
    scale_factor = float(len(inputs_df)) / float(len(sample_idx))

    # Kritik stres saatleri (P90 yüksek PV - düşük yük oranı + en yüksek yük saatleri)
    total_load = loads_all.sum(axis=1)
    total_pv_p90_unit = (pv_p90_all * weights[None, :]).sum(axis=1)
    surplus_score = total_pv_p90_unit - 0.12 * total_load
    top_pv_idx = np.argsort(surplus_score)[-60:]
    top_load_idx = np.argsort(total_load)[-12:]
    crit_idx = np.unique(np.concatenate([top_pv_idx, top_load_idx]))

    net, mv_buses, lv_buses, _, _ = create_feeder_network()
    mv_bus_arr = np.array([mv_buses[nid] for nid in NODE_IDS], dtype=int)
    lv_bus_arr = np.array([lv_buses[nid] for nid in NODE_IDS], dtype=int)

    rows = []
    for cap in mw_grid:
        cap_f = float(cap)

        # 1) Yıllık enerji kaybı & ters güç tahmini (P50)
        line_loss_s = 0.0
        trafo_loss_s = 0.0
        rev_hours_s = 0.0
        first = True
        for i in sample_idx:
            net.load["p_mw"] = loads_all[i]
            net.load["q_mvar"] = loads_all[i] * TAN_PHI_LOAD
            net.sgen["p_mw"] = pv_p50_all[i] * cap_f * weights
            _run_pf_safe(net, init_mode="flat" if first else "results")
            first = False
            line_loss_s += float(net.res_line["pl_mw"].to_numpy().sum())
            trafo_loss_s += float(net.res_trafo["pl_mw"].to_numpy().sum())
            if float(net.res_ext_grid.at[0, "p_mw"]) < -1e-6:
                rev_hours_s += 1.0

        annual_line_mwh = line_loss_s * scale_factor
        annual_trafo_mwh = trafo_loss_s * scale_factor
        annual_rev_hours = rev_hours_s * scale_factor

        # 2) Kritik saatlerde P50 ve P90 en kötü gerilim & termal yüklenme
        p50_vmax, p50_vmin, p50_lmax, p50_tmax = 0.0, 2.0, 0.0, 0.0
        p90_vmax, p90_vmin, p90_lmax, p90_tmax = 0.0, 2.0, 0.0, 0.0
        for scen_name, pv_mat_ref in [("p50", pv_p50_all), ("p90", pv_p90_all)]:
            vmax, vmin, lmax, tmax = 0.0, 2.0, 0.0, 0.0
            first_c = True
            for i in crit_idx:
                net.load["p_mw"] = loads_all[i]
                net.load["q_mvar"] = loads_all[i] * TAN_PHI_LOAD
                net.sgen["p_mw"] = pv_mat_ref[i] * cap_f * weights
                _run_pf_safe(net, init_mode="flat" if first_c else "results")
                first_c = False
                vm_mv = net.res_bus["vm_pu"].to_numpy()[mv_bus_arr]
                vm_lv = net.res_bus["vm_pu"].to_numpy()[lv_bus_arr]
                vmax = max(vmax, float(vm_mv.max()), float(vm_lv.max()))
                vmin = min(vmin, float(vm_mv.min()), float(vm_lv.min()))
                lmax = max(lmax, float(net.res_line["loading_percent"].to_numpy().max()))
                tmax = max(tmax, float(net.res_trafo["loading_percent"].to_numpy().max()))
            if scen_name == "p50":
                p50_vmax, p50_vmin, p50_lmax, p50_tmax = vmax, vmin, lmax, tmax
            else:
                p90_vmax, p90_vmin, p90_lmax, p90_tmax = vmax, vmin, lmax, tmax

        rows.append(
            {
                "pv_cap_mwp": round(cap_f, 2),
                "annual_line_loss_mwh": round(annual_line_mwh, 2),
                "annual_trafo_loss_mwh": round(annual_trafo_mwh, 2),
                "annual_total_loss_mwh": round(annual_line_mwh + annual_trafo_mwh, 2),
                "reverse_flow_hours_est": round(annual_rev_hours, 0),
                "p50_vmax_pu": round(p50_vmax, 4),
                "p50_vmin_pu": round(p50_vmin, 4),
                "p50_line_max_pct": round(p50_lmax, 2),
                "p50_trafo_max_pct": round(p50_tmax, 2),
                "p90_vmax_pu": round(p90_vmax, 4),
                "p90_vmin_pu": round(p90_vmin, 4),
                "p90_line_max_pct": round(p90_lmax, 2),
                "p90_trafo_max_pct": round(p90_tmax, 2),
            }
        )

    curve_df = pd.DataFrame(rows)

    def _safe_hc(vmax_col: str, line_col: str, trafo_col: str) -> dict:
        v_viol = curve_df[curve_df[vmax_col] > V_MAX_LIMIT_PU]
        l_viol = curve_df[curve_df[line_col] > LOADING_LIMIT_PCT]
        t_viol = curve_df[curve_df[trafo_col] > LOADING_LIMIT_PCT]
        ok = curve_df[
            (curve_df[vmax_col] <= V_MAX_LIMIT_PU)
            & (curve_df[line_col] <= LOADING_LIMIT_PCT)
            & (curve_df[trafo_col] <= LOADING_LIMIT_PCT)
        ]
        hc_mw = float(ok["pv_cap_mwp"].max()) if len(ok) > 0 else 0.0
        first_limit = "limit_disi"
        candidates = []
        if len(v_viol) > 0:
            candidates.append((float(v_viol["pv_cap_mwp"].iloc[0]), "gerilim_ust_limit_1.05pu"))
        if len(l_viol) > 0:
            candidates.append((float(l_viol["pv_cap_mwp"].iloc[0]), "hat_termal_limit_100pct"))
        if len(t_viol) > 0:
            candidates.append((float(t_viol["pv_cap_mwp"].iloc[0]), "trafo_termal_limit_100pct"))
        if candidates:
            candidates.sort(key=lambda x: x[0])
            first_limit = candidates[0][1]
        return {
            "hosting_capacity_mwp": hc_mw,
            "binding_constraint": first_limit,
            "voltage_first_viol_mwp": float(v_viol["pv_cap_mwp"].iloc[0]) if len(v_viol) > 0 else None,
            "line_first_viol_mwp": float(l_viol["pv_cap_mwp"].iloc[0]) if len(l_viol) > 0 else None,
            "trafo_first_viol_mwp": float(t_viol["pv_cap_mwp"].iloc[0]) if len(t_viol) > 0 else None,
        }

    min_loss_row = curve_df.loc[curve_df["annual_total_loss_mwh"].idxmin()]
    hc_summary = {
        "p50": _safe_hc("p50_vmax_pu", "p50_line_max_pct", "p50_trafo_max_pct"),
        "p90": _safe_hc("p90_vmax_pu", "p90_line_max_pct", "p90_trafo_max_pct"),
        "min_loss_pv_mwp": float(min_loss_row["pv_cap_mwp"]),
        "min_total_loss_mwh": float(min_loss_row["annual_total_loss_mwh"]),
        "base_total_loss_mwh": float(curve_df.loc[0, "annual_total_loss_mwh"]),
    }
    return curve_df, hc_summary


def run_all_grid_simulations() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"pandapower hızlandırma (numba): {'AKTİF' if HAS_NUMBA else 'standart mod'}")

    print("1/6 2025 tam yıl (8.760 saat) yük + PV girdi tablosu oluşturuluyor...")
    inputs_df = build_aligned_grid_inputs_2025(save=True)

    print("2/6 0 MWp baz senaryosu (8.760 saat) çözülüyor...")
    base_df = simulate_year_scenario(inputs_df, total_pdc_mw=0.0, scenario="p50")
    base_df.to_parquet(GRID_BASE_PATH, index=False)

    print(f"3/6 Referans {REF_PV_TOTAL_MWP:.1f} MWp P50 senaryosu çözülüyor...")
    ref_p50 = simulate_year_scenario(inputs_df, total_pdc_mw=REF_PV_TOTAL_MWP, scenario="p50", baseline_df=base_df)
    ref_p50.to_parquet(GRID_REF_P50_PATH, index=False)

    print(f"4/6 Referans {REF_PV_TOTAL_MWP:.1f} MWp P90 ve P10 senaryoları çözülüyor...")
    ref_p90 = simulate_year_scenario(inputs_df, total_pdc_mw=REF_PV_TOTAL_MWP, scenario="p90", baseline_df=base_df)
    ref_p10 = simulate_year_scenario(inputs_df, total_pdc_mw=REF_PV_TOTAL_MWP, scenario="p10", baseline_df=base_df)
    ref_p90.to_parquet(GRID_REF_P90_PATH, index=False)
    ref_p10.to_parquet(GRID_REF_P10_PATH, index=False)

    print("5/6 U-şekilli kayıp eğrisi ve Hosting Capacity (0..16 MWp) taranıyor...")
    curve_df, hc_summary = run_loss_and_hosting_capacity_sweep(inputs_df)
    curve_df.to_csv(GRID_HC_CURVE_PATH, index=False)

    print("6/6 Topoloji ve özet metadata kaydediliyor...")
    meta_payload = {
        "vn_mv_kv": VN_MV_KV,
        "vn_lv_kv": VN_LV_KV,
        "slack_vm_pu": SLACK_VM_PU,
        "v_min_limit_pu": V_MIN_LIMIT_PU,
        "v_max_limit_pu": V_MAX_LIMIT_PU,
        "loading_limit_pct": LOADING_LIMIT_PCT,
        "ref_pv_total_mwp": REF_PV_TOTAL_MWP,
        "total_trafo_mva": round(sum(float(n["sn_mva"]) for n in NODES_CONFIG), 2),
        "total_line_km": round(sum(float(l["length_km"]) for l in LINES_CONFIG), 2),
        "tm": TM_INFO,
        "nodes": NODES_CONFIG,
        "lines": LINES_CONFIG,
        "conductors": CONDUCTORS,
        "hosting_capacity": hc_summary,
        "annual_summary_2025": {
            "total_load_mwh": round(float(base_df["total_load_mw"].sum()), 1),
            "peak_load_mw": round(float(base_df["total_load_mw"].max()), 3),
            "base_line_loss_mwh": round(float(base_df["line_loss_mw"].sum()), 1),
            "base_trafo_loss_mwh": round(float(base_df["trafo_loss_mw"].sum()), 1),
            "base_total_loss_mwh": round(float(base_df["total_loss_mw"].sum()), 1),
            "ref_p50_pv_mwh": round(float(ref_p50["total_pv_mw"].sum()), 1),
            "ref_p50_total_loss_mwh": round(float(ref_p50["total_loss_mw"].sum()), 1),
            "ref_p50_rev_hours": int(ref_p50["reverse_flow"].sum()),
            "ref_p90_rev_hours": int(ref_p90["reverse_flow"].sum()),
            "ref_p50_vmax_pu": round(float(ref_p50["v_max_pu"].max()), 4),
            "ref_p90_vmax_pu": round(float(ref_p90["v_max_pu"].max()), 4),
            "ref_p50_trafo_max_pct": round(float(ref_p50["trafo_max_loading_pct"].max()), 2),
            "ref_p90_trafo_max_pct": round(float(ref_p90["trafo_max_loading_pct"].max()), 2),
        },
    }
    GRID_META_PATH.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Terminal özeti
    s = meta_payload["annual_summary_2025"]
    print("\n--- 2025 Şebeke Simülasyon Özeti (0 MWp Baz vs 6.0 MWp GES) ---")
    print(f"Yıllık Toplam Yük: {s['total_load_mwh']:,.1f} MWh | Eşzamanlı Pik Yük: {s['peak_load_mw']:.3f} MW")
    print(f"Baz (0 MWp) Toplam Kayıp: {s['base_total_loss_mwh']:,.1f} MWh (Hat: {s['base_line_loss_mwh']:,.1f} | Trafo: {s['base_trafo_loss_mwh']:,.1f})")
    print(f"6.0 MWp P50 Üretim: {s['ref_p50_pv_mwh']:,.1f} MWh | Toplam Kayıp: {s['ref_p50_total_loss_mwh']:,.1f} MWh | Ters Akış: {s['ref_p50_rev_hours']} saat")
    print(f"6.0 MWp P50 -> V_max: {s['ref_p50_vmax_pu']:.4f} p.u. | Maks Trafo Yükü: %{s['ref_p50_trafo_max_pct']:.2f}")
    print(f"6.0 MWp P90 -> V_max: {s['ref_p90_vmax_pu']:.4f} p.u. | Maks Trafo Yükü: %{s['ref_p90_trafo_max_pct']:.2f} | Ters Akış: {s['ref_p90_rev_hours']} saat")

    print("\n--- Hosting Capacity & Minimum Kayıp Noktası ---")
    print(f"Minimum Toplam Kayıp: {hc_summary['min_loss_pv_mwp']:.1f} MWp -> {hc_summary['min_total_loss_mwh']:.1f} MWh (Baz: {hc_summary['base_total_loss_mwh']:.1f} MWh)")
    print(f"P50 Hosting Capacity: {hc_summary['p50']['hosting_capacity_mwp']:.1f} MWp (İlk limit: {hc_summary['p50']['binding_constraint']})")
    print(f"P90 Hosting Capacity: {hc_summary['p90']['hosting_capacity_mwp']:.1f} MWp (İlk limit: {hc_summary['p90']['binding_constraint']})")

    print("\n--- U-Şekilli Kayıp & Gerilim Taraması (Örnek Adımlar) ---")
    preview = curve_df[curve_df["pv_cap_mwp"].isin([0, 2, 4, 6, 8, 10, 12, 14, 16])]
    print(preview[["pv_cap_mwp", "annual_line_loss_mwh", "annual_total_loss_mwh", "reverse_flow_hours_est", "p50_vmax_pu", "p90_vmax_pu", "p90_trafo_max_pct"]].to_string(index=False))


if __name__ == "__main__":
    run_all_grid_simulations()
