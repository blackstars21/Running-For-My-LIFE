import base64
import hashlib
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from scipy import stats
from scipy.optimize import isotonic_regression

# ---------------------------------------------------------------------------
# Page Config & iPhone-First Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HR ↔ Pace Lab",
    page_icon="🫀",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    header[data-testid="stHeader"] {
        background: transparent;
    }
    .block-container {
        padding-top: 3.8rem;
        padding-bottom: 3.5rem;
        padding-left: 0.9rem;
        padding-right: 0.9rem;
        max-width: 760px;
    }
    .metric-card {
        background: linear-gradient(145deg, #141B29 0%, #192336 100%);
        border: 1px solid rgba(0, 229, 168, 0.22);
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #9AA8BE;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 2px;
    }
    .metric-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #00E5A8;
        line-height: 1.15;
    }
    .metric-sub {
        font-size: 0.82rem;
        color: #CBD5E1;
        margin-top: 3px;
    }
    div[data-testid="stFileUploader"] section {
        padding: 0.75rem;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Profiles & Per-Profile Storage Layer (Local + Optional GitHub Repo Sync)
# ---------------------------------------------------------------------------
PROFILES = {
    "Ian": {
        "slug": "ian",
        "default_hr_max": 196,
        "default_hr_rest": 52,
    },
    "Chee Yung": {
        "slug": "chee_yung",
        "default_hr_max": 195,
        "default_hr_rest": 60,
    },
}
SLUG_TO_NAME = {v["slug"]: k for k, v in PROFILES.items()}

DATA_ROOT = Path("data")
DATA_ROOT.mkdir(parents=True, exist_ok=True)


def get_default_settings(profile_name: str) -> dict:
    p = PROFILES[profile_name]
    return {
        "hr_max": p["default_hr_max"],
        "hr_rest": p["default_hr_rest"],
        "cutoff_pace_sec": 390,      # 6:30 /km
        "fastest_pace_sec": 150,     # 2:30 /km sanity cap
        "hr_lag_sec": 25,            # Cardiac kinetics lag
        "bin_sec": 15,               # Steady-state smoothing bin
        "window_days": 42,           # 6-week chronic fitness window
        "model_order": 1,            # 1 = linear HR(v), 2 = quadratic HR(v)
        "filter_dropouts": True,     # Reject sudden GPS speed crashes
        "min_cadence_spm": 130,      # Walking/stopped gate when cadence exists
    }


def get_profile_paths(slug: str) -> tuple[Path, Path, Path, Path]:
    pdir = DATA_ROOT / slug
    pdir.mkdir(parents=True, exist_ok=True)
    return (
        pdir,
        pdir / "trackpoints.parquet",
        pdir / "runs_meta.json",
        pdir / "user_settings.json",
    )


def github_sync_enabled() -> bool:
    try:
        return bool(st.secrets.get("GITHUB_TOKEN") and st.secrets.get("GITHUB_REPO"))
    except Exception:
        return False


def github_push_file(repo_path: str, raw_bytes: bytes, commit_msg: str) -> tuple[bool, str]:
    """Commits a file directly to GitHub Contents API so data survives Streamlit reboots."""
    if not github_sync_enabled():
        return False, "Local storage only"
    token = st.secrets["GITHUB_TOKEN"]
    repo = st.secrets["GITHUB_REPO"]
    branch = st.secrets.get("GITHUB_BRANCH", "main")
    url = f"https://api.github.com/repos/{repo}/contents/{repo_path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    sha = None
    get_resp = requests.get(url, headers=headers, params={"ref": branch}, timeout=12)
    if get_resp.status_code == 200:
        sha = get_resp.json().get("sha")

    payload = {
        "message": commit_msg,
        "content": base64.b64encode(raw_bytes).decode("utf-8"),
        "branch": branch,
    }
    if sha:
        payload["sha"] = sha

    put_resp = requests.put(url, headers=headers, json=payload, timeout=15)
    if put_resp.status_code in (200, 201):
        return True, "Synced to GitHub"
    return False, f"GitHub sync error ({put_resp.status_code})"


def load_settings(profile_name: str) -> dict:
    slug = PROFILES[profile_name]["slug"]
    defaults = get_default_settings(profile_name)
    _, _, _, settings_path = get_profile_paths(slug)

    candidate_paths = [settings_path]
    if slug == "ian":
        candidate_paths.append(DATA_ROOT / "user_settings.json")

    for path in candidate_paths:
        if path.exists():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                return {**defaults, **saved}
            except Exception:
                pass
    return defaults


def save_settings(profile_name: str, settings: dict, sync_github: bool = True) -> None:
    slug = PROFILES[profile_name]["slug"]
    _, _, _, settings_path = get_profile_paths(slug)
    raw = json.dumps(settings, indent=2).encode("utf-8")
    settings_path.write_bytes(raw)
    if sync_github and github_sync_enabled():
        github_push_file(
            f"data/{slug}/user_settings.json",
            raw,
            f"Auto-save settings ({profile_name})",
        )


def load_store(profile_name: str) -> tuple[pd.DataFrame, list[dict]]:
    slug = PROFILES[profile_name]["slug"]
    _, points_path, meta_path, _ = get_profile_paths(slug)

    pairs = [(points_path, meta_path)]
    # Backward-compatible fallback so Ian's existing uploaded runs stay intact
    if slug == "ian":
        pairs.append((DATA_ROOT / "trackpoints.parquet", DATA_ROOT / "runs_meta.json"))

    for pq_p, meta_p in pairs:
        if pq_p.exists() and meta_p.exists():
            try:
                df = pd.read_parquet(pq_p)
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if not df.empty:
                    df["time"] = pd.to_datetime(df["time"], utc=True)
                return df, meta
            except Exception:
                pass
    return pd.DataFrame(), []


def save_store(profile_name: str, df: pd.DataFrame, meta: list[dict], sync_github: bool = True) -> str:
    slug = PROFILES[profile_name]["slug"]
    _, points_path, meta_path, _ = get_profile_paths(slug)

    meta_bytes = json.dumps(meta, indent=2).encode("utf-8")
    meta_path.write_bytes(meta_bytes)

    buf = io.BytesIO()
    if df.empty:
        empty_df = pd.DataFrame(
            columns=[
                "run_id", "file_name", "run_date", "time", "elapsed_sec",
                "distance_m", "altitude_m", "hr", "speed_ms", "cadence_spm",
                "watts", "lat", "lon",
            ]
        )
        empty_df.to_parquet(buf, index=False)
    else:
        df.to_parquet(buf, index=False)
    pq_bytes = buf.getvalue()
    points_path.write_bytes(pq_bytes)

    if sync_github and github_sync_enabled():
        ok1, msg1 = github_push_file(
            f"data/{slug}/runs_meta.json",
            meta_bytes,
            f"Auto-save workout metadata ({profile_name})",
        )
        ok2, _ = github_push_file(
            f"data/{slug}/trackpoints.parquet",
            pq_bytes,
            f"Auto-save workout trackpoints ({profile_name})",
        )
        return (
            f"Auto-saved ({profile_name}) & synced to GitHub"
            if (ok1 and ok2)
            else f"Saved locally ({msg1})"
        )
    return f"Auto-saved ({profile_name}) to local storage"


# ---------------------------------------------------------------------------
# Unit & Formatting Helpers
# ---------------------------------------------------------------------------
def sec_to_pace_str(sec_per_km: float) -> str:
    if sec_per_km is None or not np.isfinite(sec_per_km) or sec_per_km <= 0:
        return "--:--"
    total_sec = int(round(sec_per_km))
    mins = total_sec // 60
    secs = total_sec % 60
    return f"{mins}:{secs:02d}"


def speed_kmh_to_pace_sec(speed_kmh: float) -> float:
    if speed_kmh is None or speed_kmh <= 0:
        return np.nan
    return 3600.0 / speed_kmh


def pace_sec_to_speed_kmh(pace_sec: float) -> float:
    if pace_sec is None or pace_sec <= 0:
        return np.nan
    return 3600.0 / pace_sec


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


# ---------------------------------------------------------------------------
# Unified TCX & GPX Parser (Apple Watch / Garmin / Strava / HealthFit / WorkOutDoors)
# ---------------------------------------------------------------------------
def parse_workout_bytes(raw_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, dict]:
    text = raw_bytes.decode("utf-8", errors="ignore")
    text = re.sub(r'\sxmlns(:\w+)?="[^"]+"', "", text)
    text = re.sub(r'\s\w+:schemaLocation="[^"]+"', "", text)
    text = re.sub(r"<(/?)\w+:", r"<\1", text)

    root = ET.fromstring(text)
    file_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
    is_gpx = root.tag.lower().endswith("gpx") or bool(root.findall(".//trkpt"))

    rows = []
    if is_gpx:
        for tp in root.findall(".//trkpt"):
            t_str = tp.findtext("time")
            if not t_str:
                continue
            lat_str = tp.attrib.get("lat")
            lon_str = tp.attrib.get("lon")
            ele_str = tp.findtext("ele")
            hr_str = tp.findtext(".//hr")
            cad_str = tp.findtext(".//cad")
            spd_str = tp.findtext(".//speed")
            watts_str = (
                tp.findtext(".//PowerInWatts")
                or tp.findtext(".//power")
                or tp.findtext(".//watts")
            )
            rows.append(
                {
                    "time": t_str,
                    "hr": float(hr_str) if hr_str is not None else np.nan,
                    "distance_m": np.nan,
                    "altitude_m": float(ele_str) if ele_str is not None else np.nan,
                    "lat": float(lat_str) if lat_str is not None else np.nan,
                    "lon": float(lon_str) if lon_str is not None else np.nan,
                    "speed_ms": float(spd_str) if spd_str is not None else np.nan,
                    "cadence_raw": float(cad_str) if cad_str is not None else np.nan,
                    "watts": float(watts_str) if watts_str is not None else np.nan,
                }
            )
    else:
        for tp in root.findall(".//Trackpoint"):
            t_str = tp.findtext("Time")
            if not t_str:
                continue
            hr_str = tp.findtext("HeartRateBpm/Value")
            dist_str = tp.findtext("DistanceMeters")
            alt_str = tp.findtext("AltitudeMeters")
            lat_str = tp.findtext("Position/LatitudeDegrees")
            lon_str = tp.findtext("Position/LongitudeDegrees")
            spd_str = tp.findtext(".//Speed")
            cad_str = tp.findtext(".//RunCadence")
            watts_str = tp.findtext(".//Watts")
            rows.append(
                {
                    "time": t_str,
                    "hr": float(hr_str) if hr_str is not None else np.nan,
                    "distance_m": float(dist_str) if dist_str is not None else np.nan,
                    "altitude_m": float(alt_str) if alt_str is not None else np.nan,
                    "lat": float(lat_str) if lat_str is not None else np.nan,
                    "lon": float(lon_str) if lon_str is not None else np.nan,
                    "speed_ms": float(spd_str) if spd_str is not None else np.nan,
                    "cadence_raw": float(cad_str) if cad_str is not None else np.nan,
                    "watts": float(watts_str) if watts_str is not None else np.nan,
                }
            )

    if not rows:
        raise ValueError(f"No trackpoints found in {file_name}.")

    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)

    dt = df["time"].diff().dt.total_seconds().fillna(1.0).clip(lower=0.2)
    df["elapsed_sec"] = (df["time"] - df["time"].iloc[0]).dt.total_seconds()

    # Derive distance & speed from lat/lon when missing (standard for GPX)
    if df["distance_m"].isna().all() and not df["lat"].isna().all():
        dd = haversine_m(df["lat"].shift(1), df["lon"].shift(1), df["lat"], df["lon"]).fillna(0.0)
        df["distance_m"] = dd.cumsum()
    else:
        dd = df["distance_m"].diff().fillna(0.0).clip(lower=0.0)

    derived_spd = (dd / dt).rolling(3, min_periods=1, center=True).mean()
    if df["speed_ms"].isna().all():
        df["speed_ms"] = derived_spd
    else:
        # Auto-fix COROS/3rd-party TCX files that export <Speed> in km/h instead of m/s
        valid_spd = df["speed_ms"].dropna()
        valid_spd = valid_spd[valid_spd > 0.5]
        valid_der = derived_spd.dropna()
        valid_der = valid_der[valid_der > 0.5]
        if not valid_spd.empty and not valid_der.empty:
            ratio = valid_spd.median() / valid_der.median()
            if ratio > 1.8 or ratio < 0.55:
                df["speed_ms"] = derived_spd

    valid_cad = df["cadence_raw"].dropna()
    if not valid_cad.empty and valid_cad.median() < 115:
        df["cadence_spm"] = df["cadence_raw"] * 2.0
    else:
        df["cadence_spm"] = df["cadence_raw"]

    run_start = df["time"].iloc[0]
    run_id = f"{run_start.strftime('%Y%m%dT%H%M%SZ')}_{file_hash[:8]}"
    df["run_id"] = run_id
    df["file_name"] = file_name
    df["run_date"] = run_start.strftime("%Y-%m-%d")

    total_dist = float(df["distance_m"].dropna().iloc[-1]) if not df["distance_m"].dropna().empty else 0.0
    total_dur = float(df["elapsed_sec"].iloc[-1])

    keep_cols = [
        "run_id", "file_name", "run_date", "time", "elapsed_sec",
        "distance_m", "altitude_m", "hr", "speed_ms", "cadence_spm",
        "watts", "lat", "lon",
    ]
    meta = {
        "run_id": run_id,
        "file_hash": file_hash,
        "file_name": file_name,
        "start_time_utc": run_start.isoformat(),
        "run_date": run_start.strftime("%Y-%m-%d"),
        "duration_sec": round(total_dur, 1),
        "distance_m": round(total_dist, 1),
        "raw_points": int(len(df)),
        "avg_hr": round(float(df["hr"].dropna().mean()), 1) if not df["hr"].dropna().empty else None,
        "max_hr": int(df["hr"].dropna().max()) if not df["hr"].dropna().empty else None,
    }
    return df[keep_cols], meta


# ---------------------------------------------------------------------------
# Signal Filtering, Time-Based Lag Alignment & Steady-State Binning
# ---------------------------------------------------------------------------
def process_trackpoints(df: pd.DataFrame, settings: dict) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    min_speed_ms = 1000.0 / settings["cutoff_pace_sec"]
    max_speed_ms = 1000.0 / settings["fastest_pace_sec"]
    lag_sec = int(settings["hr_lag_sec"])
    bin_sec = int(settings["bin_sec"])
    filter_dropouts = bool(settings["filter_dropouts"])
    min_cadence = float(settings["min_cadence_spm"])
    warmup_trim_sec = 90.0

    processed_runs = []
    for run_id, grp in df.groupby("run_id", sort=False):
        g = grp.sort_values("time").copy().reset_index(drop=True)

        # True time-based interpolation works for both 1s TCX and variable 2-4s GPX
        if lag_sec > 0:
            valid_hr = g["hr"].notna()
            if valid_hr.sum() >= 2:
                g["hr_aligned"] = np.interp(
                    g["elapsed_sec"].to_numpy(dtype=float) + lag_sec,
                    g.loc[valid_hr, "elapsed_sec"].to_numpy(dtype=float),
                    g.loc[valid_hr, "hr"].to_numpy(dtype=float),
                    left=np.nan,
                    right=np.nan,
                )
            else:
                g["hr_aligned"] = g["hr"]
        else:
            g["hr_aligned"] = g["hr"]

        if filter_dropouts:
            rolling_med_spd = g["speed_ms"].rolling(9, min_periods=3, center=True).median()
            sudden_drop = (rolling_med_spd >= min_speed_ms) & (g["speed_ms"] < 0.72 * rolling_med_spd)
            cad_ok = g["cadence_spm"].isna() | (g["cadence_spm"] >= min_cadence)
        else:
            sudden_drop = False
            cad_ok = True

        valid_mask = (
            (g["elapsed_sec"] >= warmup_trim_sec)
            & g["speed_ms"].notna()
            & g["hr_aligned"].notna()
            & (g["speed_ms"] >= min_speed_ms)
            & (g["speed_ms"] <= max_speed_ms)
            & (g["hr_aligned"] >= 70)
            & (g["hr_aligned"] <= 230)
            & (~sudden_drop)
            & cad_ok
        )

        g_valid = g.loc[valid_mask].copy()
        if g_valid.empty:
            continue

        if bin_sec > 1:
            g_valid["bin_idx"] = (g_valid["elapsed_sec"] // bin_sec).astype(int)
            agg = (
                g_valid.groupby("bin_idx", as_index=False)
                .agg(
                    run_id=("run_id", "first"),
                    file_name=("file_name", "first"),
                    run_date=("run_date", "first"),
                    time=("time", "first"),
                    elapsed_sec=("elapsed_sec", "mean"),
                    speed_ms=("speed_ms", "median"),
                    hr=("hr_aligned", "mean"),
                    cadence_spm=("cadence_spm", "median"),
                    watts=("watts", "median"),
                )
            )
            agg = agg[agg["speed_ms"] >= min_speed_ms].copy()
        else:
            agg = g_valid.rename(columns={"hr_aligned": "hr"})[
                ["run_id", "file_name", "run_date", "time", "elapsed_sec", "speed_ms", "hr", "cadence_spm", "watts"]
            ].copy()

        agg["speed_kmh"] = agg["speed_ms"] * 3.6

        # Steady-state filter: strip sharp accelerations & interval recovery drops
        dv_kmh = agg["speed_kmh"].diff().abs().fillna(0.0)
        dhr = agg["hr"].diff().fillna(0.0)
        steady_mask = (dv_kmh <= 0.8) & (dhr >= -4.0)
        if steady_mask.sum() >= 6:
            agg = agg.loc[steady_mask].copy()

        agg["pace_sec"] = 3600.0 / agg["speed_kmh"]
        agg["pace_min"] = agg["pace_sec"] / 60.0
        processed_runs.append(agg)

    if not processed_runs:
        return pd.DataFrame()
    return pd.concat(processed_runs, ignore_index=True)


# ---------------------------------------------------------------------------
# Robust Physiological Regression & Prediction Engine
# ---------------------------------------------------------------------------
def fit_hr_speed_model(df: pd.DataFrame, order: int = 1) -> dict | None:
    if df.empty or len(df) < 6:
        return None

    x = df["speed_kmh"].to_numpy(dtype=float)
    y = df["hr"].to_numpy(dtype=float)
    t_min = (df["elapsed_sec"].to_numpy(dtype=float) / 60.0) if "elapsed_sec" in df.columns else np.zeros_like(x)
    n = len(x)

    if np.std(x) < 1e-4:
        return None

    constrained = False
    iso_v = None
    iso_hr = None
    drift_bpm_per_min = 0.0
    t_ref_min = float(np.median(t_min))

    if order == 3:
        # Purely Data-Driven Monotonic Curve (Pool Adjacent Violators Algorithm)
        idx = np.argsort(x)
        x_sorted, y_sorted = x[idx], y[idx]
        iso_res = isotonic_regression(y_sorted, increasing=True)
        y_iso_sorted = np.asarray(iso_res.x, dtype=float)

        # Deduplicate x values by taking mean of isotonic fit at identical speeds
        iso_df = pd.DataFrame({"v": np.round(x_sorted, 3), "hr": y_iso_sorted}).groupby("v", as_index=False)["hr"].mean()
        iso_v = iso_df["v"].to_numpy(dtype=float)
        iso_hr = iso_df["hr"].to_numpy(dtype=float)

        y_hat = np.interp(x, iso_v, iso_hr)
        coeffs = np.array([0.0, float(np.mean(y))])
        dof = max(n - len(np.unique(np.round(y_iso_sorted, 2))), 1)

    elif order == 4 and np.std(t_min) > 1.0:
        # Multi-Variable Cardiac Drift: HR(v, t) = b0 + b1*v + b2*t_min
        A = np.column_stack([x, t_min, np.ones(n)])
        beta, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        b1, b2, b0 = float(beta[0]), float(beta[1]), float(beta[2])
        if b1 < 4.0:
            constrained = True
            b1 = 10.0
            b2 = max(0.0, min(b2, 1.5))
            b0 = float(np.mean(y) - b1 * np.mean(x) - b2 * np.mean(t_min))
        drift_bpm_per_min = b2
        # Project to median run duration for 2D plotting & zone tables
        coeffs = np.array([b1, b0 + b2 * t_ref_min])
        y_hat = b1 * x + b2 * t_min + b0
        dof = max(n - 3, 1)

    elif order == 2 and n >= 12 and len(np.unique(np.round(x, 2))) >= 5:
        coeffs = np.polyfit(x, y, deg=2)
        v_check = np.linspace(np.min(x), np.max(x), 10)
        if np.any(2.0 * coeffs[0] * v_check + coeffs[1] < 3.0):
            order = 1
        else:
            y_hat = np.polyval(coeffs, x)
            dof = max(n - 3, 1)

    if order == 1 or (order == 4 and np.std(t_min) <= 1.0):
        order = 1
        res = stats.theilslopes(y, x)
        slope, intercept = float(res.slope), float(res.intercept)
        if slope < 4.0:
            constrained = True
            slope = 10.0
            intercept = float(np.mean(y) - slope * np.mean(x))
        coeffs = np.array([slope, intercept])
        y_hat = slope * x + intercept
        dof = max(n - 2, 1)

    residuals = y - y_hat
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    s_err = math.sqrt(ss_res / max(dof, 1))
    t_crit = float(stats.t.ppf(0.95, df=max(dof, 1)))

    return {
        "order": order,
        "coeffs": coeffs,
        "constrained": constrained,
        "iso_v": iso_v,
        "iso_hr": iso_hr,
        "drift_bpm_per_min": drift_bpm_per_min,
        "t_ref_min": t_ref_min,
        "n": n,
        "dof": dof,
        "r2": r2,
        "s_err": s_err,
        "t_crit": t_crit,
        "x_mean": float(np.mean(x)),
        "sxx": float(np.sum((x - np.mean(x)) ** 2)),
        "v_min": float(np.min(x)),
        "v_max": float(np.max(x)),
    }


def predict_hr_from_speed(model: dict, v_kmh: np.ndarray | float):
    v = np.asarray(v_kmh, dtype=float)
    if model["order"] == 3 and model["iso_v"] is not None:
        hr_pred = np.interp(v, model["iso_v"], model["iso_hr"])
    else:
        hr_pred = np.polyval(model["coeffs"], v)
    leverage = 1.0 + (1.0 / model["n"]) + ((v - model["x_mean"]) ** 2) / max(model["sxx"], 1e-6)
    half_width = model["t_crit"] * model["s_err"] * np.sqrt(leverage)
    return hr_pred, hr_pred - half_width, hr_pred + half_width


def predict_speed_from_hr(model: dict, target_hr: float) -> tuple[float | None, float | None, float | None]:
    if model["order"] == 3 and model["iso_v"] is not None:
        hr_arr, v_arr = model["iso_hr"], model["iso_v"]
        if target_hr < hr_arr[0] or target_hr > hr_arr[-1]:
            return None, None, None
        v_mid = float(np.interp(target_hr, hr_arr, v_arr))
        v_lo = float(np.interp(max(hr_arr[0], target_hr - model["s_err"]), hr_arr, v_arr))
        v_hi = float(np.interp(min(hr_arr[-1], target_hr + model["s_err"]), hr_arr, v_arr))
        return v_mid, min(v_lo, v_hi), max(v_lo, v_hi)

    coeffs = model["coeffs"]
    if model["order"] in (1, 4):
        slope, intercept = coeffs[0], coeffs[1]
        if abs(slope) < 1e-5:
            return None, None, None
        v_mid = (target_hr - intercept) / slope
        v_low_hr = ((target_hr - model["s_err"]) - intercept) / slope
        v_high_hr = ((target_hr + model["s_err"]) - intercept) / slope
        return float(v_mid), float(min(v_low_hr, v_high_hr)), float(max(v_low_hr, v_high_hr))
    else:
        a, b, c = coeffs[0], coeffs[1], coeffs[2] - target_hr
        roots = np.roots([a, b, c])
        real_roots = [float(r.real) for r in roots if abs(r.imag) < 1e-5 and 5.0 <= r.real <= 26.0]
        if not real_roots:
            return None, None, None
        v_mid = min(real_roots, key=lambda r: abs(r - model["x_mean"]))
        local_slope = abs(2.0 * a * v_mid + b)
        dv = model["s_err"] / max(local_slope, 1.0)
        return v_mid, max(5.0, v_mid - dv), min(26.0, v_mid + dv)


def build_hr_zones(hr_max: int, hr_rest: int) -> list[dict]:
    hrr = max(hr_max - hr_rest, 40)
    specs = [
        ("Z1", "Recovery", 0.50, 0.60, "#64748B"),
        ("Z2", "Aerobic Base", 0.60, 0.70, "#38BDF8"),
        ("Z3", "Tempo / Aerobic", 0.70, 0.80, "#00E5A8"),
        ("Z4", "Threshold", 0.80, 0.90, "#FBBF24"),
        ("Z5", "VO₂ Max / Anaerobic", 0.90, 1.00, "#F87171"),
    ]
    zones = []
    for code, name, lo_pct, hi_pct, color in specs:
        lo_bpm = int(round(hr_rest + lo_pct * hrr))
        hi_bpm = hr_max if code == "Z5" else int(round(hr_rest + hi_pct * hrr)) - 1
        zones.append(
            {
                "code": code,
                "name": name,
                "lo_bpm": lo_bpm,
                "hi_bpm": hi_bpm,
                "mid_bpm": 0.5 * (lo_bpm + hi_bpm),
                "color": color,
            }
        )
    return zones


# ---------------------------------------------------------------------------
# Header & Isolated Profile Selector (Supports ?profile=ian / ?profile=chee_yung)
# ---------------------------------------------------------------------------
profile_names = list(PROFILES.keys())
qp_slug = st.query_params.get("profile", "")
default_profile = SLUG_TO_NAME.get(qp_slug, "Ian")

h_col1, h_col2 = st.columns([1.6, 1.4], vertical_alignment="center")
with h_col1:
    st.markdown("### 🫀 HR ↔ Pace Lab")
with h_col2:
    selected_profile = st.radio(
        "Runner Profile",
        options=profile_names,
        index=profile_names.index(default_profile),
        horizontal=True,
        label_visibility="collapsed",
        key="profile_selector",
    )

profile_slug = PROFILES[selected_profile]["slug"]
if st.query_params.get("profile") != profile_slug:
    st.query_params["profile"] = profile_slug

# Reload isolated state whenever active profile switches
if st.session_state.get("loaded_profile") != selected_profile:
    st.session_state["loaded_profile"] = selected_profile
    st.session_state["settings"] = load_settings(selected_profile)
    df_init, meta_init = load_store(selected_profile)
    st.session_state["raw_df"] = df_init
    st.session_state["runs_meta"] = meta_init
    st.session_state["last_sync_status"] = (
        f"Profile: {selected_profile} • GitHub Auto-Sync Ready"
        if github_sync_enabled()
        else f"Profile: {selected_profile} • Local Auto-Save Active"
    )

settings = st.session_state["settings"]
raw_df: pd.DataFrame = st.session_state["raw_df"]
runs_meta: list[dict] = st.session_state["runs_meta"]

st.caption(st.session_state["last_sync_status"])

# ---------------------------------------------------------------------------
# Multi-File Auto-Saving Workout Uploader (.tcx & .gpx, Scoped to Profile)
# ---------------------------------------------------------------------------
uploaded_files = st.file_uploader(
    f"Upload `.tcx` or `.gpx` files for **{selected_profile}** (auto-saves & updates model)",
    type=None,
    accept_multiple_files=True,
    key=f"tcx_multi_uploader_{profile_slug}",
)

if uploaded_files:
    existing_hashes = {m["file_hash"] for m in runs_meta}
    new_dfs = []
    added_names = []
    skipped_dups = 0
    errors = []

    for uf in uploaded_files:
        raw_bytes = uf.getvalue()
        f_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
        if f_hash in existing_hashes:
            skipped_dups += 1
            continue
        try:
            parsed_df, meta = parse_workout_bytes(raw_bytes, uf.name)
            new_dfs.append(parsed_df)
            runs_meta.append(meta)
            existing_hashes.add(f_hash)
            added_names.append(uf.name)
        except Exception as exc:
            errors.append(f"{uf.name}: {exc}")

    if new_dfs:
        combined = (
            pd.concat([raw_df] + new_dfs, ignore_index=True)
            if not raw_df.empty
            else pd.concat(new_dfs, ignore_index=True)
        )
        combined = combined.sort_values("time").reset_index(drop=True)
        runs_meta = sorted(runs_meta, key=lambda m: m["start_time_utc"])
        st.session_state["raw_df"] = combined
        st.session_state["runs_meta"] = runs_meta
        raw_df = combined
        sync_msg = save_store(selected_profile, raw_df, runs_meta, sync_github=True)
        st.session_state["last_sync_status"] = sync_msg
        st.success(f"Added {len(added_names)} run(s) to **{selected_profile}** — {sync_msg}.")
    elif skipped_dups > 0 and not errors:
        st.info(f"All {skipped_dups} uploaded file(s) are already saved under **{selected_profile}**.")

    for err in errors:
        st.error(err)

# ---------------------------------------------------------------------------
# Compact Physiology & Signal Filter Controls (Scoped to Active Profile)
# ---------------------------------------------------------------------------
with st.expander(f"⚙️ {selected_profile}'s Physiology, GPS Cutoff & Window Settings", expanded=False):
    c1, c2 = st.columns(2)
    win_opts = [14, 28, 42, 60, 90, 180, 3650]
    bin_opts = [1, 10, 15, 30]
    with c1:
        hr_max_in = st.number_input(
            "Max HR (bpm)", min_value=140, max_value=230, value=int(settings["hr_max"]), step=1,
            key=f"hr_max_{profile_slug}",
        )
        cutoff_min = st.number_input(
            "Slowest Valid Pace (min)", min_value=4, max_value=12, value=int(settings["cutoff_pace_sec"] // 60), step=1,
            key=f"cutoff_min_{profile_slug}",
        )
        window_days_in = st.selectbox(
            "Active Fitness Window",
            options=win_opts,
            index=win_opts.index(settings["window_days"]) if settings["window_days"] in win_opts else 2,
            format_func=lambda d: "All Time" if d >= 3650 else f"Last {d} days ({d // 7} wks)",
            key=f"win_days_{profile_slug}",
        )
        hr_lag_in = st.slider(
            "Cardiac Lag Alignment (s)", min_value=0, max_value=60, value=int(settings["hr_lag_sec"]), step=5,
            key=f"hr_lag_{profile_slug}",
        )
    with c2:
        hr_rest_in = st.number_input(
            "Resting HR (bpm)", min_value=30, max_value=100, value=int(settings["hr_rest"]), step=1,
            key=f"hr_rest_{profile_slug}",
        )
        cutoff_sec = st.number_input(
            "Slowest Valid Pace (sec)", min_value=0, max_value=55, value=int(settings["cutoff_pace_sec"] % 60), step=5,
            key=f"cutoff_sec_{profile_slug}",
        )
        bin_sec_in = st.selectbox(
            "Steady-State Binning",
            options=bin_opts,
            index=bin_opts.index(settings["bin_sec"]) if settings["bin_sec"] in bin_opts else 2,
            format_func=lambda s: "Raw points" if s == 1 else f"{s}s median bins",
            key=f"bin_sec_{profile_slug}",
        )
        model_opts = [1, 2, 3, 4]
        model_labels = {
            1: "Linear HR(v) — Aerobic Standard",
            2: "Quadratic HR(v) — Upper-End Curve",
            3: "Isotonic — Pure Data-Driven (No Formula)",
            4: "Cardiac Drift — Speed + Time (Multi-Var)",
        }
        model_order_in = st.selectbox(
            "Regression Curve",
            options=model_opts,
            index=model_opts.index(settings["model_order"]) if settings["model_order"] in model_opts else 0,
            format_func=lambda o: model_labels[o],
            key=f"order_{profile_slug}",
        )

    filter_dropouts_in = st.checkbox(
        "Reject mid-run GPS speed dropouts (cadence steady but speed crashes >28%)",
        value=bool(settings["filter_dropouts"]),
        key=f"dropouts_{profile_slug}",
    )

    new_settings = {
        "hr_max": int(hr_max_in),
        "hr_rest": int(hr_rest_in),
        "cutoff_pace_sec": int(cutoff_min * 60 + cutoff_sec),
        "fastest_pace_sec": settings["fastest_pace_sec"],
        "hr_lag_sec": int(hr_lag_in),
        "bin_sec": int(bin_sec_in),
        "window_days": int(window_days_in),
        "model_order": int(model_order_in),
        "filter_dropouts": bool(filter_dropouts_in),
        "min_cadence_spm": settings["min_cadence_spm"],
    }
    if new_settings != settings:
        st.session_state["settings"] = new_settings
        settings = new_settings
        save_settings(selected_profile, settings, sync_github=True)
        st.rerun()

# ---------------------------------------------------------------------------
# Empty State Onboarding
# ---------------------------------------------------------------------------
if raw_df.empty:
    st.info(
        f"No runs stored for **{selected_profile}** yet. Tap **Browse files** above to upload "
        "one or more `.tcx` or `.gpx` files. Uploads are saved exclusively under this profile."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Process All Data & Apply Rolling Fitness Window
# ---------------------------------------------------------------------------
clean_all = process_trackpoints(raw_df, settings)
zones = build_hr_zones(settings["hr_max"], settings["hr_rest"])

if clean_all.empty:
    st.warning(
        f"No trackpoints remained faster than the **{sec_to_pace_str(settings['cutoff_pace_sec'])} /km** "
        "GPS accuracy cutoff. Try relaxing the cutoff pace in Settings."
    )
    st.stop()

latest_ts = clean_all["time"].max()
window_start = latest_ts - timedelta(days=settings["window_days"])
prev_window_start = window_start - timedelta(days=settings["window_days"])

active_df = clean_all[clean_all["time"] >= window_start].copy()
if len(active_df) < 6:
    active_df = clean_all.copy()
    window_note = f"{selected_profile} • Showing all stored runs (insufficient points in active window)"
else:
    window_note = (
        f"{selected_profile} • Active window: {active_df['run_date'].min()} to {active_df['run_date'].max()} "
        f"({active_df['run_id'].nunique()} runs, {len(active_df)} clean bins)"
    )

prev_df = clean_all[(clean_all["time"] >= prev_window_start) & (clean_all["time"] < window_start)].copy()

model = fit_hr_speed_model(active_df, order=settings["model_order"])
prev_model = fit_hr_speed_model(prev_df, order=1) if len(prev_df) >= 10 else None

if model is None:
    st.warning("Not enough speed variance in the filtered trackpoints to fit a regression model yet.")
    st.stop()

# ---------------------------------------------------------------------------
# Main Mobile Tabs
# ---------------------------------------------------------------------------
tab_target, tab_model, tab_trend, tab_data = st.tabs(
    ["🎯 Target & Zones", "📈 HR–Pace Model", "⏳ Fitness Trend", "🗂️ Run Log"]
)

# ===========================================================================
# TAB 1: Interactive Pace <-> HR Calculator & Zone Table
# ===========================================================================
with tab_target:
    st.caption(window_note)

    direction = st.radio(
        "Solver Mode",
        options=["Target HR → Recommended Pace", "Target Pace → Expected HR"],
        horizontal=True,
        label_visibility="collapsed",
        key=f"solver_dir_{profile_slug}",
    )

    if direction == "Target HR → Recommended Pace":
        target_hr = st.slider(
            "Target Heart Rate (bpm)",
            min_value=int(settings["hr_rest"] + 50),
            max_value=int(settings["hr_max"]),
            value=min(152, int(settings["hr_max"] - 10)),
            step=1,
            key=f"target_hr_{profile_slug}",
        )
        v_pred, v_lo, v_hi = predict_speed_from_hr(model, target_hr)
        matched_zone = next((z for z in zones if z["lo_bpm"] <= target_hr <= z["hi_bpm"]), zones[-1])

        if v_pred and v_pred > 0:
            p_mid = speed_kmh_to_pace_sec(v_pred)
            p_fast = speed_kmh_to_pace_sec(v_hi)
            p_slow = speed_kmh_to_pace_sec(v_lo)
            reliable_flag = (
                "✅ Above GPS cutoff"
                if p_mid <= settings["cutoff_pace_sec"]
                else "⚠️ Slower than GPS cutoff (extrapolated)"
            )
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Target Pace for {target_hr} bpm ({matched_zone['code']} • {matched_zone['name']})</div>
                    <div class="metric-value">{sec_to_pace_str(p_mid)} <span style="font-size:1.0rem;font-weight:500;">/km</span></div>
                    <div class="metric-sub">
                        Typical Range (±1σ): <b>{sec_to_pace_str(p_fast)} – {sec_to_pace_str(p_slow)} /km</b>
                        &nbsp;({v_pred:.2f} km/h) &nbsp;•&nbsp; {reliable_flag}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.warning("Target HR falls outside the invertible range of the current quadratic curve.")
    else:
        c_p1, c_p2 = st.columns(2)
        with c_p1:
            p_min_in = st.number_input("Target Pace (min)", min_value=2, max_value=9, value=5, step=1, key=f"pmin_{profile_slug}")
        with c_p2:
            p_sec_in = st.number_input("Target Pace (sec)", min_value=0, max_value=55, value=0, step=5, key=f"psec_{profile_slug}")
        target_pace_sec = p_min_in * 60 + p_sec_in
        v_in = pace_sec_to_speed_kmh(target_pace_sec)
        hr_mid, hr_lo, hr_hi = predict_hr_from_speed(model, v_in)
        matched_zone = next((z for z in zones if z["lo_bpm"] <= round(hr_mid) <= z["hi_bpm"]), zones[-1])

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Expected Steady-State HR at {sec_to_pace_str(target_pace_sec)} /km ({v_in:.2f} km/h)</div>
                <div class="metric-value">{hr_mid:.0f} <span style="font-size:1.0rem;font-weight:500;">bpm</span></div>
                <div class="metric-sub">
                    90% Prediction Band: <b>{hr_lo:.0f} – {hr_hi:.0f} bpm</b>
                    &nbsp;•&nbsp; {matched_zone['code']} ({matched_zone['name']})
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if model["order"] == 1:
        m_val, c_val = model["coeffs"]
        eq_latex = (
            rf"\text{{HR}}(v) = {m_val:.2f}\,v + {c_val:.1f}"
            rf"\quad\Longleftrightarrow\quad"
            rf"\text{{HR}}(p) = {c_val:.1f} + \frac{{{60.0 * m_val:.0f}}}{{p}}"
        )
    elif model["order"] == 2:
        a_val, b_val, c_val = model["coeffs"]
        eq_latex = rf"\text{{HR}}(v) = {a_val:.3f}\,v^2 + {b_val:.2f}\,v + {c_val:.1f}"
    elif model["order"] == 3:
        eq_latex = r"\text{HR}(v) = f_{\text{isotonic}}(v)\quad (\text{Non-parametric, } \frac{df}{dv} \ge 0)"
    else:
        m_val, c_ref = model["coeffs"]
        b2 = model["drift_bpm_per_min"]
        b0 = c_ref - b2 * model["t_ref_min"]
        eq_latex = rf"\text{{HR}}(v, t) = {m_val:.2f}\,v + {b2:+.2f}\,t_{{\text{{min}}}} + {b0:.1f}"

    st.latex(eq_latex)
    m1, m2, m3 = st.columns(3)
    m1.metric("Model R²", "Anchored" if model.get("constrained") else f"{model['r2']:.3f}")
    m2.metric("Residual σₑ", f"±{model['s_err']:.1f} bpm")
    m3.metric("Clean Bins", f"{model['n']}")

    st.markdown("**Heart Rate Zones & Model-Derived Target Paces**")
    zone_rows = []
    for z in zones:
        v_z_lo, _, _ = predict_speed_from_hr(model, z["lo_bpm"])
        v_z_hi, _, _ = predict_speed_from_hr(model, z["hi_bpm"])
        p_slow_str = sec_to_pace_str(speed_kmh_to_pace_sec(v_z_lo)) if v_z_lo and v_z_lo > 0 else "--:--"
        p_fast_str = sec_to_pace_str(speed_kmh_to_pace_sec(v_z_hi)) if v_z_hi and v_z_hi > 0 else "--:--"
        cutoff_ok = "✓" if (v_z_lo and speed_kmh_to_pace_sec(v_z_lo) <= settings["cutoff_pace_sec"]) else "~"
        zone_rows.append(
            {
                "Zone": f"{z['code']} {z['name']}",
                "HR (bpm)": f"{z['lo_bpm']}–{z['hi_bpm']}",
                "Target Pace (/km)": f"{p_fast_str} – {p_slow_str}",
                "GPS": cutoff_ok,
            }
        )
    st.dataframe(pd.DataFrame(zone_rows), hide_index=True, use_container_width=True)
    st.caption("`✓` = within GPS-accurate speed zone; `~` = slower than cutoff (extrapolated).")


# ===========================================================================
# TAB 2: Interactive HR vs. Pace / Speed Regression Chart
# ===========================================================================
with tab_model:
    x_mode = st.radio(
        "X-Axis Domain",
        options=["Pace (min/km)", "Speed (km/h) — Linear Physics"],
        horizontal=True,
        key=f"x_mode_{profile_slug}",
    )
    show_prev = st.checkbox(
        "Overlay Previous Fitness Window for Comparison",
        value=prev_model is not None,
        disabled=prev_model is None,
        key=f"show_prev_{profile_slug}",
    )

    v_grid = np.linspace(max(6.0, model["v_min"] - 0.6), min(22.0, model["v_max"] + 0.6), 120)
    hr_grid, hr_lo_grid, hr_hi_grid = predict_hr_from_speed(model, v_grid)

    fig = go.Figure()

    if x_mode.startswith("Pace"):
        p_grid = 60.0 / v_grid
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([p_grid, p_grid[::-1]]),
                y=np.concatenate([hr_hi_grid, hr_lo_grid[::-1]]),
                fill="toself",
                fillcolor="rgba(0, 229, 168, 0.13)",
                line=dict(color="rgba(0,0,0,0)"),
                name="90% Prediction Band",
                hoverinfo="skip",
            )
        )
        for r_date, r_grp in active_df.groupby("run_date"):
            fig.add_trace(
                go.Scatter(
                    x=r_grp["pace_min"],
                    y=r_grp["hr"],
                    mode="markers",
                    name=r_date,
                    marker=dict(size=6, opacity=0.72),
                    customdata=np.stack(
                        [r_grp["pace_min"].apply(lambda m: sec_to_pace_str(m * 60)), r_grp["speed_kmh"]],
                        axis=-1,
                    ),
                    hovertemplate="Pace: %{customdata[0]} /km (%{customdata[1]:.1f} km/h)<br>HR: %{y:.0f} bpm<extra></extra>",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=p_grid,
                y=hr_grid,
                mode="lines",
                line=dict(color="#00E5A8", width=3),
                name="Current Fit",
                customdata=np.array([sec_to_pace_str(m * 60) for m in p_grid]),
                hovertemplate="Model: %{customdata} /km → %{y:.1f} bpm<extra></extra>",
            )
        )
        if show_prev and prev_model is not None:
            hr_prev_grid, _, _ = predict_hr_from_speed(prev_model, v_grid)
            fig.add_trace(
                go.Scatter(
                    x=p_grid,
                    y=hr_prev_grid,
                    mode="lines",
                    line=dict(color="#FBBF24", width=2, dash="dash"),
                    name="Previous Window Fit",
                )
            )
        cutoff_min_val = settings["cutoff_pace_sec"] / 60.0
        fig.add_vline(
            x=cutoff_min_val,
            line_dash="dot",
            line_color="#F87171",
            annotation_text=f"GPS Cutoff ({sec_to_pace_str(settings['cutoff_pace_sec'])})",
            annotation_position="top left",
        )
        fig.update_xaxes(title="Pace (min/km) — Faster →", autorange="reversed")
    else:
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([v_grid, v_grid[::-1]]),
                y=np.concatenate([hr_hi_grid, hr_lo_grid[::-1]]),
                fill="toself",
                fillcolor="rgba(0, 229, 168, 0.13)",
                line=dict(color="rgba(0,0,0,0)"),
                name="90% Prediction Band",
                hoverinfo="skip",
            )
        )
        for r_date, r_grp in active_df.groupby("run_date"):
            fig.add_trace(
                go.Scatter(
                    x=r_grp["speed_kmh"],
                    y=r_grp["hr"],
                    mode="markers",
                    name=r_date,
                    marker=dict(size=6, opacity=0.72),
                    customdata=np.array([sec_to_pace_str(m * 60) for m in r_grp["pace_min"]]),
                    hovertemplate="Speed: %{x:.2f} km/h (%{customdata} /km)<br>HR: %{y:.0f} bpm<extra></extra>",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=v_grid,
                y=hr_grid,
                mode="lines",
                line=dict(color="#00E5A8", width=3),
                name="Current Fit",
            )
        )
        if show_prev and prev_model is not None:
            hr_prev_grid, _, _ = predict_hr_from_speed(prev_model, v_grid)
            fig.add_trace(
                go.Scatter(
                    x=v_grid,
                    y=hr_prev_grid,
                    mode="lines",
                    line=dict(color="#FBBF24", width=2, dash="dash"),
                    name="Previous Window Fit",
                )
            )
        cutoff_kmh = pace_sec_to_speed_kmh(settings["cutoff_pace_sec"])
        fig.add_vline(
            x=cutoff_kmh,
            line_dash="dot",
            line_color="#F87171",
            annotation_text=f"GPS Cutoff ({cutoff_kmh:.1f} km/h)",
            annotation_position="top right",
        )
        fig.update_xaxes(title="Speed (km/h)")

    for z in zones[1:]:
        fig.add_hline(
            y=z["lo_bpm"],
            line_dash="dot",
            line_color="rgba(148, 163, 184, 0.25)",
            annotation_text=f"{z['code']} ({z['lo_bpm']})",
            annotation_position="bottom right",
        )

    fig.update_layout(
        height=430,
        margin=dict(l=10, r=10, t=25, b=10),
        yaxis_title="Heart Rate (bpm)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_dark",
    )
    st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# TAB 3: Longitudinal Aerobic Fitness Progression
# ===========================================================================
with tab_trend:
    st.markdown(f"**{selected_profile}'s Aerobic Efficiency & Predicted Pace Over Time**")
    st.caption(
        "Tracks estimated pace at a standardized 150 bpm and 165 bpm reference heart rate across runs. "
        "Higher on the chart (faster pace at the same HR) = improved aerobic fitness."
    )

    trend_rows = []
    for run_id, grp in clean_all.groupby("run_id"):
        grp = grp.sort_values("elapsed_sec")
        mean_v_kmh = float(grp["speed_kmh"].mean())
        mean_hr = float(grp["hr"].mean())
        ef = (mean_v_kmh * 1000.0 / 60.0) / mean_hr if mean_hr > 0 else np.nan

        mid_idx = len(grp) // 2
        if mid_idx >= 4:
            ef1 = (grp["speed_kmh"].iloc[:mid_idx].mean() * 1000.0 / 60.0) / grp["hr"].iloc[:mid_idx].mean()
            ef2 = (grp["speed_kmh"].iloc[mid_idx:].mean() * 1000.0 / 60.0) / grp["hr"].iloc[mid_idx:].mean()
            decoupling_pct = ((ef1 - ef2) / ef1) * 100.0 if ef1 > 0 else np.nan
        else:
            decoupling_pct = np.nan

        run_fit = fit_hr_speed_model(grp, order=1)
        if run_fit and not run_fit.get("constrained") and run_fit["r2"] >= 0.25 and (run_fit["v_max"] - run_fit["v_min"]) >= 1.2:
            v150, _, _ = predict_speed_from_hr(run_fit, 150.0)
            v165, _, _ = predict_speed_from_hr(run_fit, 165.0)
        else:
            slope_ref = model["coeffs"][0] if model["order"] == 1 else 10.0
            v150 = mean_v_kmh + (150.0 - mean_hr) / max(slope_ref, 4.0)
            v165 = mean_v_kmh + (165.0 - mean_hr) / max(slope_ref, 4.0)

        trend_rows.append(
            {
                "run_id": run_id,
                "date": pd.to_datetime(grp["run_date"].iloc[0]),
                "run_date": grp["run_date"].iloc[0],
                "file_name": grp["file_name"].iloc[0],
                "clean_bins": len(grp),
                "avg_pace_min": speed_kmh_to_pace_sec(mean_v_kmh) / 60.0,
                "avg_hr": mean_hr,
                "ef": ef,
                "decoupling_pct": decoupling_pct,
                "pace_at_150_min": (speed_kmh_to_pace_sec(v150) / 60.0) if v150 and v150 > 5 else np.nan,
                "pace_at_165_min": (speed_kmh_to_pace_sec(v165) / 60.0) if v165 and v165 > 5 else np.nan,
            }
        )

    trend_df = pd.DataFrame(trend_rows).sort_values("date").reset_index(drop=True)

    fig_tr = go.Figure()
    fig_tr.add_trace(
        go.Scatter(
            x=trend_df["run_date"],
            y=trend_df["pace_at_150_min"],
            mode="lines+markers",
            name="Est. Pace @ 150 bpm",
            line=dict(color="#38BDF8", width=2.5),
            customdata=np.array([sec_to_pace_str(m * 60) for m in trend_df["pace_at_150_min"]]),
            hovertemplate="%{x}<br>Pace @ 150 bpm: %{customdata} /km<extra></extra>",
        )
    )
    fig_tr.add_trace(
        go.Scatter(
            x=trend_df["run_date"],
            y=trend_df["pace_at_165_min"],
            mode="lines+markers",
            name="Est. Pace @ 165 bpm",
            line=dict(color="#00E5A8", width=2.5),
            customdata=np.array([sec_to_pace_str(m * 60) for m in trend_df["pace_at_165_min"]]),
            hovertemplate="%{x}<br>Pace @ 165 bpm: %{customdata} /km<extra></extra>",
        )
    )
    fig_tr.update_yaxes(title="Pace (min/km) — Faster ↑", autorange="reversed")
    fig_tr.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_dark",
    )
    st.plotly_chart(fig_tr, use_container_width=True)

    summary_tbl = pd.DataFrame(
        {
            "Date": trend_df["run_date"],
            "Pace @150": trend_df["pace_at_150_min"].apply(lambda m: sec_to_pace_str(m * 60)),
            "Pace @165": trend_df["pace_at_165_min"].apply(lambda m: sec_to_pace_str(m * 60)),
            "EF (m/beat)": trend_df["ef"].round(2),
            "Drift %": trend_df["decoupling_pct"].apply(lambda d: f"{d:+.1f}%" if pd.notna(d) else "—"),
        }
    )
    st.dataframe(summary_tbl, hide_index=True, use_container_width=True)


# ===========================================================================
# TAB 4: Stored Run Management, Bulk Delete & Backup
# ===========================================================================
with tab_data:
    st.markdown(f"**{selected_profile}'s Stored Runs ({len(runs_meta)})**")
    st.caption("Tap the **Select** checkboxes in the table (or use quick-select below) to delete multiple logs at once.")

    valid_counts = clean_all.groupby("run_id").size().to_dict()

    # Initialize bulk-selection state per profile
    sel_state_key = f"bulk_sel_ids_{profile_slug}"
    if sel_state_key not in st.session_state:
        st.session_state[sel_state_key] = set()

    rev_meta = list(reversed(runs_meta))
    all_ids = [m["run_id"] for m in rev_meta]

    # Quick-select helper buttons (mobile-friendly)
    q1, q2, q3 = st.columns(3)
    with q1:
        if st.button("☑️ Select All", use_container_width=True, key=f"sel_all_{profile_slug}"):
            st.session_state[sel_state_key] = set(all_ids)
            st.rerun()
    with q2:
        if st.button("⚠️ Low GPS (<20%)", use_container_width=True, key=f"sel_low_{profile_slug}"):
            low_ids = set()
            for m in rev_meta:
                kept_sec = valid_counts.get(m["run_id"], 0) * settings["bin_sec"]
                ret = min(100.0, (kept_sec / max(m["duration_sec"], 1.0)) * 100.0)
                if ret < 20.0:
                    low_ids.add(m["run_id"])
            st.session_state[sel_state_key] = low_ids
            st.rerun()
    with q3:
        if st.button("✖️ Clear", use_container_width=True, key=f"sel_clr_{profile_slug}"):
            st.session_state[sel_state_key] = set()
            st.rerun()

    audit_rows = []
    for m in rev_meta:
        kept_bins = valid_counts.get(m["run_id"], 0)
        kept_sec = kept_bins * settings["bin_sec"]
        retention = min(100.0, (kept_sec / max(m["duration_sec"], 1.0)) * 100.0)
        audit_rows.append(
            {
                "Select": m["run_id"] in st.session_state[sel_state_key],
                "Date": m["run_date"],
                "File": m["file_name"],
                "Dist (km)": round(m["distance_m"] / 1000.0, 2),
                "Avg/Max HR": f"{m['avg_hr'] or '—'} / {m['max_hr'] or '—'}",
                "GPS Valid %": f"{retention:.0f}%",
                "_run_id": m["run_id"],
            }
        )

    audit_df = pd.DataFrame(audit_rows)

    edited_df = st.data_editor(
        audit_df.drop(columns=["_run_id"]),
        column_config={
            "Select": st.column_config.CheckboxColumn("Select", default=False, width="small"),
            "Date": st.column_config.TextColumn("Date", disabled=True),
            "File": st.column_config.TextColumn("File", disabled=True),
            "Dist (km)": st.column_config.NumberColumn("Dist (km)", disabled=True, format="%.2f"),
            "Avg/Max HR": st.column_config.TextColumn("Avg/Max HR", disabled=True),
            "GPS Valid %": st.column_config.TextColumn("GPS Valid %", disabled=True),
        },
        hide_index=True,
        use_container_width=True,
        key=f"run_editor_{profile_slug}",
    )

    selected_ids = set(audit_df.loc[edited_df["Select"].to_numpy(), "_run_id"].tolist())
    st.session_state[sel_state_key] = selected_ids

    del_count = len(selected_ids)
    del_label = f"🗑️ Delete {del_count} Selected Log(s)" if del_count > 0 else "🗑️ Select Logs Above to Delete"

    if st.button(
        del_label,
        type="primary" if del_count > 0 else "secondary",
        disabled=(del_count == 0),
        use_container_width=True,
        key=f"bulk_del_btn_{profile_slug}",
    ):
        raw_df = raw_df[~raw_df["run_id"].isin(selected_ids)].reset_index(drop=True)
        runs_meta = [m for m in runs_meta if m["run_id"] not in selected_ids]
        st.session_state["raw_df"] = raw_df
        st.session_state["runs_meta"] = runs_meta
        st.session_state[sel_state_key] = set()
        sync_msg = save_store(selected_profile, raw_df, runs_meta, sync_github=True)
        st.session_state["last_sync_status"] = sync_msg
        st.rerun()

    st.divider()
    c_dl1, c_dl2 = st.columns(2)
    with c_dl1:
        st.download_button(
            "⬇️ Export Clean Bins (CSV)",
            data=clean_all.to_csv(index=False).encode("utf-8"),
            file_name=f"{profile_slug}_hr_pace_clean_bins.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c_dl2:
        backup_payload = json.dumps(
            {
                "profile": selected_profile,
                "runs_meta": runs_meta,
                "trackpoints": raw_df.assign(time=raw_df["time"].astype(str)).to_dict(orient="records"),
            }
        ).encode("utf-8")
        st.download_button(
            "💾 Full Backup (JSON)",
            data=backup_payload,
            file_name=f"{profile_slug}_hr_pace_backup.json",
            mime="application/json",
            use_container_width=True,
        )
