# data-driven-scenario-catalog

**Unsupervised discovery of driving scenarios from the NGSIM US-101 vehicle trajectory dataset**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-NGSIM%20US--101-lightgrey)](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

Modern ADAS and automated driving validation requires a **data-driven scenario catalog** - a structured, machine-readable inventory of real-world driving situations derived from fleet or naturalistic data. This project builds exactly that from the publicly available **NGSIM US Highway 101** dataset using unsupervised clustering.

The pipeline:
1. Loads raw NGSIM frame-level trajectory data (10 Hz, ~110 k vehicle tracks)
2. Segments each vehicle's trajectory into **5-second episodes** (50 frames)
3. Extracts **8 kinematic features** per episode
4. Clusters episodes with **K-Means, DBSCAN, and Agglomerative** clustering
5. Labels clusters with **human-readable scenario names** (e.g. `highway_freeflow`, `cut_in_or_tailgate`, `emergency_brake`)
6. Evaluates cluster quality with Silhouette, Davies-Bouldin, and Calinski-Harabasz indices

---

## Dataset

**NGSIM US-101 Vehicle Trajectory Data**
- Collected June 15, 2005, southbound US-101, Los Angeles, CA
- 45 minutes of data (3 × 15-min windows: 7:50–8:05, 8:05–8:20, 8:20–8:35)
- 10 Hz frame rate, 8 synchronised overhead cameras
- ~6,100 unique vehicles, ~110 k trajectory rows

| Column | Unit | Description |
|---|---|---|
| `Vehicle_ID` | - | Unique vehicle identifier |
| `Frame_ID` | - | 10 Hz frame index |
| `v_Vel` | ft/s | Instantaneous speed |
| `v_Acc` | ft/s² | Longitudinal acceleration |
| `Lane_ID` | 1–6 | Lane number (1 = leftmost) |
| `Preceding` | - | ID of lead vehicle |
| `Space_Headway` | ft | Distance to lead vehicle |
| `Time_Headway` | s | Time gap to lead vehicle |
| `v_Class` | 1/2/3 | Motorcycle / Auto / Truck |

**Download (free, no registration):**
- Official: https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj
- Kaggle mirror: https://www.kaggle.com/datasets/nigelwilliams/ngsim-vehicle-trajectory-data-us-101

---

## Extracted Episode Features

Each 5-second window is summarised into 8 features:

| Feature | Description |
|---|---|
| `v_mean_mps` | Mean speed (converted to m/s) |
| `v_std_mps` | Speed standard deviation - captures stop-and-go |
| `v_cv` | Coefficient of variation of speed |
| `long_acc_rms` | RMS longitudinal acceleration - braking/acceleration intensity |
| `max_decel` | Maximum deceleration - emergency braking indicator |
| `n_lane_changes` | Number of lane-change events in the window |
| `ttc_min_s` | Minimum time-to-collision proxy (from `Time_Headway`) |
| `safety_index` | `ttc_min / (long_acc_rms + ε)` - composite risk proxy |

---

## Scenario Taxonomy

Clusters are automatically labelled using centroid-based heuristics:

| Scenario | TTC | Acc RMS | Speed | Lane Changes |
|---|---|---|---|---|
| `highway_freeflow` | high | low | high | none |
| `highway_congestion` | medium | medium | medium | none |
| `stop_and_go` | - | medium | very low | none |
| `lane_change_safe` | high | low | medium | ≥1 |
| `lane_change_critical` | low | medium | medium | ≥1 |
| `cut_in_or_tailgate` | low | high | medium | none |
| `emergency_brake` | very low | very high | any | none |

---

## Results

### Algorithm Comparison

| Algorithm | Clusters | Silhouette ↑ | Davies-Bouldin ↓ |
|---|---|---|---|
| **K-Means** | auto (best k) | 0.39 | 1.25 |
| **DBSCAN** | auto | 0.35 | 1.50 |
| **Agglomerative** | = best k | 0.37 | 1.47 |

### PCA Projection

![PCA](figures/02_pca_all_algorithms.png)

### K-Means Elbow & Silhouette

![Elbow](figures/03_elbow_silhouette.png)

### Cluster Feature Profiles

![Radar](figures/04_cluster_radar.png)

### Safety Index per Cluster

![Safety](figures/05_safety_heatmap.png)

### Scenario Distribution

![Distribution](figures/06_scenario_distribution.png)

---

## Project Structure

```
data-driven-scenario-catalog/
├── data/
│   └── NGSIM_US101.csv            ← place downloaded file here
├── src/
│   ├── load_ngsim.py              ← raw CSV → episode features
│   ├── cluster.py                 ← K-Means / DBSCAN / Agglomerative
│   └── visualise.py               ← all figures
├── notebooks/
│   └── analysis.ipynb             ← interactive walkthrough
├── results/
│   ├── ngsim_episodes.csv         ← extracted episode features
│   ├── clustered_episodes.csv     ← + cluster assignments
│   └── metrics.json               ← evaluation scores
├── figures/                       ← auto-generated plots
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/data-driven-scenario-catalog
cd data-driven-scenario-catalog
pip install -r requirements.txt

# 2a. Run with real NGSIM data (recommended)
#     → download NGSIM_US101.csv, place in data/
python src/load_ngsim.py --csv data/NGSIM_US101.csv

# 2b. Run demo (no download needed - synthetic NGSIM-like data)
python src/load_ngsim.py --demo

# 3. Cluster
python src/cluster.py

# 4. Visualise
python src/visualise.py

# 5. Explore interactively
jupyter notebook notebooks/analysis.ipynb
```

---

## Design Decisions

### Why 5-second windows?
5 seconds (50 frames at 10 Hz) is long enough to capture a complete lane change or braking event, but short enough that most windows belong to a single scenario type. This window size is consistent with scenario segmentation literature (e.g. Ulbrich et al., 2015).

### Why three clustering algorithms?
| Algorithm | Strength in this context |
|---|---|
| **K-Means** | Fast, interpretable, well-suited to compact clusters like `highway_freeflow` |
| **DBSCAN** | Identifies rare/safety-critical episodes as outliers (noise points = anomalies worth investigating) |
| **Agglomerative** | Reveals hierarchical structure: all braking scenarios as sub-clusters of a broader "deceleration" parent |

### Silhouette-based k selection
Rather than fixing `k` manually, the pipeline sweeps `k ∈ [3, 11]` and picks the value maximising average silhouette - applicable when no ground-truth labels exist, which is the standard case for fleet data.

### Safety Index
`safety_index = ttc_min / (long_acc_rms + ε)` is a scalar risk proxy per episode. Clusters with low safety index are prioritised for downstream validation test-case generation.

---

## Extending to Other Datasets

The `load_ngsim.py` loader accepts any CSV with the NGSIM column schema. To adapt to other datasets (e.g. highD, INTERACTION, Waymo):
1. Map your columns to `v_Vel`, `v_Acc`, `Lane_ID`, `Space_Headway`, `Time_Headway`
2. Run the same pipeline unchanged

---

## Citation

```
Federal Highway Administration (FHWA), 2006.
Next Generation Simulation (NGSIM) Vehicle Trajectories and Supporting Data.
US Department of Transportation.
https://data.transportation.gov/Automobiles/
    Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj
```

---

## License

MIT - see [LICENSE](LICENSE).
