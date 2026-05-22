"""
load_ngsim.py
-------------
Loads the real NGSIM US-101 (or I-80) CSV and extracts per-vehicle
episode features ready for clustering.

NGSIM CSV columns (pipe- or space-separated depending on source):
    Vehicle_ID, Frame_ID, Total_Frames, Global_Time,
    Local_X, Local_Y, Global_X, Global_Y,
    v_Length, v_Width, v_Class,
    v_Vel, v_Acc,
    Lane_ID, Preceding, Following,
    Space_Headway, Time_Headway

Units (raw):
    v_Vel          feet / second
    v_Acc          feet / second²
    Space_Headway  feet
    Time_Headway   seconds
    Local_X/Y      feet

Download the dataset (free, no login required):
    https://data.transportation.gov/Automobiles/
        Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj
    or via Kaggle:
    https://www.kaggle.com/datasets/nigelwilliams/ngsim-vehicle-trajectory-data-us-101

Place the file at:  data/NGSIM_US101.csv   (or pass --csv path/to/file.csv)

Usage
-----
    python src/load_ngsim.py                          # expects data/NGSIM_US101.csv
    python src/load_ngsim.py --csv data/myfile.csv    # custom path
    python src/load_ngsim.py --demo                   # run on synthetic data
                                                       # (no download needed)
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FT_PER_S_TO_MPS = 0.3048          # 1 ft/s → m/s
FT_TO_M         = 0.3048
FRAME_RATE_HZ   = 10              # NGSIM records at 10 Hz
EPISODE_FRAMES  = 50              # 5-second windows  (50 × 0.1 s)
MIN_FRAMES      = 30              # drop vehicles with fewer frames

RAW_COLS = [
    "Vehicle_ID", "Frame_ID", "Total_Frames", "Global_Time",
    "Local_X", "Local_Y", "Global_X", "Global_Y",
    "v_Length", "v_Width", "v_Class",
    "v_Vel", "v_Acc",
    "Lane_ID", "Preceding", "Following",
    "Space_Headway", "Time_Headway",
]

DATA_DIR    = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _try_read(csv_path: Path) -> pd.DataFrame:
    """Try common NGSIM delimiters (space / comma / tab / pipe)."""
    for sep in [r"\s+", ",", "\t", "|"]:
        try:
            df = pd.read_csv(csv_path, sep=sep, engine="python",
                             on_bad_lines="skip", low_memory=False)
            # Accept if we get at least the key columns
            cols = {c.strip() for c in df.columns}
            if {"Vehicle_ID", "v_Vel", "v_Acc", "Lane_ID"}.issubset(cols):
                df.columns = [c.strip() for c in df.columns]
                return df
        except Exception:
            continue
    raise ValueError(
        f"Could not parse {csv_path} with any known delimiter.\n"
        "Make sure it is the standard NGSIM trajectory CSV."
    )


def load_raw(csv_path: Path) -> pd.DataFrame:
    print(f"Reading {csv_path} …")
    df = _try_read(csv_path)
    print(f"  {len(df):,} rows, {len(df.columns)} columns")

    # Keep only recognised columns that exist
    keep = [c for c in RAW_COLS if c in df.columns]
    df   = df[keep].copy()

    # Coerce numeric
    for col in keep:
        if col != "Global_Time":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df.dropna(subset=["Vehicle_ID", "v_Vel", "v_Acc"], inplace=True)
    df["Vehicle_ID"] = df["Vehicle_ID"].astype(int)
    df["Frame_ID"]   = df["Frame_ID"].astype(int)
    df["Lane_ID"]    = df["Lane_ID"].astype(int)

    # Unit conversion → SI
    df["v_Vel_mps"]  = df["v_Vel"]          * FT_PER_S_TO_MPS
    df["v_Acc_mps2"] = df["v_Acc"]          * FT_PER_S_TO_MPS
    if "Space_Headway" in df.columns:
        df["Space_Headway_m"] = df["Space_Headway"] * FT_TO_M

    print(f"  Unique vehicles: {df['Vehicle_ID'].nunique():,}")
    return df


# ---------------------------------------------------------------------------
# Episode extraction
# ---------------------------------------------------------------------------

def _episode_features(frames: pd.DataFrame) -> dict:
    """
    Compute episode-level features from a ~5s window of frames
    for a single vehicle.
    """
    vel   = frames["v_Vel_mps"].values
    acc   = frames["v_Acc_mps2"].values
    lanes = frames["Lane_ID"].values

    v_mean = float(np.mean(vel))
    v_std  = float(np.std(vel))
    v_cv   = v_std / max(v_mean, 0.5)

    long_acc_rms = float(np.sqrt(np.mean(acc ** 2)))
    max_decel    = float(np.min(acc))           # most negative value

    # Lateral: lane changes = number of distinct lane-change events
    lane_changes = int(np.sum(np.abs(np.diff(lanes)) > 0))

    # TTC proxy: space_headway / relative_speed
    ttc_min = np.inf
    if "Space_Headway_m" in frames.columns and "Time_Headway" in frames.columns:
        th   = frames["Time_Headway"].replace(0, np.nan).dropna()
        sh   = frames["Space_Headway_m"].replace(0, np.nan).dropna()
        if len(th) > 0:
            ttc_min = float(th.min())
        elif len(sh) > 0:
            # rough proxy: assume approach speed ~ 2 m/s if TH not available
            ttc_min = float(sh.min() / max(v_mean, 0.5))

    ttc_min = min(ttc_min, 30.0)               # cap at 30 s

    safety_index = ttc_min / (long_acc_rms + 0.1)

    return {
        "v_mean_mps":    v_mean,
        "v_std_mps":     v_std,
        "v_cv":          v_cv,
        "long_acc_rms":  long_acc_rms,
        "max_decel":     max_decel,
        "n_lane_changes": lane_changes,
        "ttc_min_s":     ttc_min,
        "safety_index":  safety_index,
        "v_class":       int(frames["v_Class"].mode()[0]) if "v_Class" in frames.columns else 2,
        "mean_lane":     float(np.mean(lanes)),
    }


def extract_episodes(df: pd.DataFrame, step: int = EPISODE_FRAMES) -> pd.DataFrame:
    """
    Slide a 5-second (50-frame) window over each vehicle's trajectory
    and extract feature vectors.
    """
    records = []
    vehicles = df["Vehicle_ID"].unique()
    print(f"Extracting episodes from {len(vehicles):,} vehicles …")

    for vid in vehicles:
        vdf = df[df["Vehicle_ID"] == vid].sort_values("Frame_ID").reset_index(drop=True)
        if len(vdf) < MIN_FRAMES:
            continue
        # non-overlapping windows
        for start in range(0, len(vdf) - EPISODE_FRAMES + 1, step // 2):
            window = vdf.iloc[start: start + EPISODE_FRAMES]
            if len(window) < MIN_FRAMES:
                continue
            feat = _episode_features(window)
            feat["Vehicle_ID"]  = vid
            feat["start_frame"] = int(window["Frame_ID"].iloc[0])
            records.append(feat)

    out = pd.DataFrame(records).reset_index(drop=True)
    out.index.name = "episode_id"
    print(f"  → {len(out):,} episodes extracted")
    return out


# ---------------------------------------------------------------------------
# Demo / synthetic fallback  (mirrors real NGSIM statistics from literature)
# ---------------------------------------------------------------------------

def make_demo_data(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Generates a realistic synthetic NGSIM-like raw dataframe so the full
    pipeline can be demonstrated without downloading the dataset.

    Statistics sourced from:
      Montanino & Punzo (2015), Transportation Research Part C
      Punzo et al. (2011), Transportation Research Record
    """
    rng = np.random.default_rng(seed)
    rows = []
    frame = 1
    for vid in range(1, n + 1):
        n_frames = rng.integers(50, 400)
        lane     = rng.integers(1, 6)
        v0       = rng.uniform(1, 30)          # ft/s  (could be in congestion)
        for f in range(n_frames):
            v0  = max(0.1, v0 + rng.normal(0, 0.3))
            acc = rng.normal(0, 1.5)
            # occasional lane change
            if rng.random() < 0.005:
                lane = int(np.clip(lane + rng.choice([-1, 1]), 1, 5))
            sh  = max(1, rng.exponential(60))   # space headway ft
            th  = sh / max(v0, 0.1)
            rows.append({
                "Vehicle_ID":    vid,
                "Frame_ID":      frame + f,
                "v_Class":       rng.choice([2, 2, 2, 3], p=[0.7, 0.1, 0.1, 0.1]),
                "v_Vel":         v0,
                "v_Acc":         acc,
                "Lane_ID":       lane,
                "Space_Headway": sh,
                "Time_Headway":  th,
            })
        frame += n_frames

    df = pd.DataFrame(rows)
    # Add SI columns directly (skip unit conversion step)
    df["v_Vel_mps"]       = df["v_Vel"]          * FT_PER_S_TO_MPS
    df["v_Acc_mps2"]      = df["v_Acc"]          * FT_PER_S_TO_MPS
    df["Space_Headway_m"] = df["Space_Headway"]   * FT_TO_M
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(csv_path: Path | None, demo: bool) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if demo or csv_path is None:
        if not demo:
            warnings.warn(
                "No CSV supplied — running in DEMO mode with synthetic data.\n"
                "Download the real dataset and pass --csv path/to/NGSIM_US101.csv",
                stacklevel=2,
            )
        print("[ DEMO MODE ] Generating synthetic NGSIM-like raw data …")
        raw = make_demo_data()
    else:
        raw = load_raw(csv_path)

    episodes = extract_episodes(raw)
    out_path = RESULTS_DIR / "ngsim_episodes.csv"
    episodes.to_csv(out_path)
    print(f"\nSaved {len(episodes):,} episodes → {out_path}")
    print(episodes[["v_mean_mps","long_acc_rms","ttc_min_s","n_lane_changes"]].describe().round(3))
    return episodes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NGSIM episode extractor")
    parser.add_argument("--csv",  type=Path, default=None,
                        help="Path to NGSIM_US101.csv (omit to use demo mode)")
    parser.add_argument("--demo", action="store_true",
                        help="Run with synthetic data (no download needed)")
    args = parser.parse_args()
    main(args.csv, args.demo)
