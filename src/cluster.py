"""
cluster.py
----------
Applies K-Means, DBSCAN, and Agglomerative Clustering to NGSIM episode
feature vectors and evaluates them using internal validity indices.

Usage
-----
    python src/cluster.py                    # reads results/ngsim_episodes.csv
    python src/cluster.py --input path/to/episodes.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

# Feature columns present after load_ngsim.py episode extraction
FEATURE_COLS = [
    "v_mean_mps",
    "v_std_mps",
    "v_cv",
    "long_acc_rms",
    "max_decel",
    "n_lane_changes",
    "ttc_min_s",
    "safety_index",
]

RESULTS_DIR = Path(__file__).parent.parent / "results"
DEFAULT_IN  = RESULTS_DIR / "ngsim_episodes.csv"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_and_scale(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(path, index_col="episode_id")
    # Drop any rows with NaN in feature columns
    df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    df.index.name = "episode_id"
    X  = StandardScaler().fit_transform(df[FEATURE_COLS])
    print(f"Loaded {len(df):,} episodes × {len(FEATURE_COLS)} features")
    return df, X


def evaluate(X: np.ndarray, labels: np.ndarray) -> dict:
    mask = labels != -1
    n_cl = len(np.unique(labels[mask]))
    if mask.sum() < 2 or n_cl < 2:
        return {"silhouette": np.nan, "calinski_harabasz": np.nan,
                "davies_bouldin": np.nan,
                "n_clusters": n_cl, "n_noise": int((labels == -1).sum())}
    return {
        "silhouette":        round(float(silhouette_score(X[mask], labels[mask])), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X[mask], labels[mask])), 2),
        "davies_bouldin":    round(float(davies_bouldin_score(X[mask], labels[mask])), 4),
        "n_clusters":        n_cl,
        "n_noise":           int((labels == -1).sum()),
    }


# ---------------------------------------------------------------------------
# Algorithm runners
# ---------------------------------------------------------------------------

def run_kmeans(X: np.ndarray,
               k_range: range = range(3, 12)) -> tuple[np.ndarray, int, list]:
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X, km.labels_)))

    best_k = list(k_range)[int(np.argmax(silhouettes))]
    labels = KMeans(n_clusters=best_k, n_init=30, random_state=42).fit_predict(X)
    elbow  = [{"k": k, "inertia": ine, "silhouette": sil}
              for k, ine, sil in zip(k_range, inertias, silhouettes)]
    return labels, best_k, elbow


def run_dbscan(X: np.ndarray,
               eps_grid: list[float] | None = None,
               min_samples: int = 10) -> tuple[np.ndarray, float]:
    if eps_grid is None:
        eps_grid = np.linspace(0.3, 2.0, 20).tolist()

    best_sil, best_eps, best_labels = -1.0, eps_grid[0], None
    for eps in eps_grid:
        lbl  = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        n_cl = len(set(lbl) - {-1})
        if n_cl < 2:
            continue
        mask = lbl != -1
        if mask.sum() < 2:
            continue
        sil = float(silhouette_score(X[mask], lbl[mask]))
        if sil > best_sil:
            best_sil, best_eps, best_labels = sil, eps, lbl

    if best_labels is None:
        best_labels = DBSCAN(eps=1.0, min_samples=min_samples).fit_predict(X)
    return best_labels, best_eps


def run_agglomerative(X: np.ndarray, n_clusters: int = 6) -> np.ndarray:
    return AgglomerativeClustering(n_clusters=n_clusters,
                                   linkage="ward").fit_predict(X)


# ---------------------------------------------------------------------------
# Labelling: assign human-readable scenario names to clusters
# ---------------------------------------------------------------------------

def label_clusters(df: pd.DataFrame, cluster_col: str = "cluster_kmeans") -> pd.Series:
    """
    Heuristic rule-based labelling of clusters based on centroid values.
    Matches the scenario taxonomy used in automated driving validation.
    """
    centroids = df.groupby(cluster_col)[FEATURE_COLS].mean()
    labels = {}
    for k, row in centroids.iterrows():
        v   = row["v_mean_mps"]
        acc = row["long_acc_rms"]
        ttc = row["ttc_min_s"]
        lc  = row["n_lane_changes"]
        dec = row["max_decel"]

        if v < 5:
            name = "stop_and_go"
        elif ttc < 1.5 and dec < -2:
            name = "emergency_brake"
        elif ttc < 2.5 and acc > 1.5:
            name = "cut_in_or_tailgate"
        elif lc > 0.3 and ttc > 3:
            name = "lane_change_safe"
        elif lc > 0.3 and ttc < 3:
            name = "lane_change_critical"
        elif v > 20 and acc < 0.5:
            name = "highway_freeflow"
        elif v > 10 and acc > 1.0:
            name = "highway_congestion"
        else:
            name = f"mixed_traffic_{k}"

        labels[k] = name

    return df[cluster_col].map(labels)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(input_path: Path = DEFAULT_IN) -> None:
    print("=" * 60)
    print("NGSIM Driving Scenario Clustering Pipeline")
    print("=" * 60)

    df, X = load_and_scale(input_path)
    results = {}

    # ── K-Means ──────────────────────────────────────────────────────────────
    print("\n[1/3] K-Means …")
    km_labels, best_k, elbow = run_kmeans(X)
    results["kmeans"] = evaluate(X, km_labels)
    results["kmeans"]["best_k"] = best_k
    results["kmeans"]["elbow"]  = elbow
    df["cluster_kmeans"] = km_labels
    df["scenario_name"]  = label_clusters(df, "cluster_kmeans")
    print(f"  best k={best_k}  |  silhouette={results['kmeans']['silhouette']}")

    # ── DBSCAN ───────────────────────────────────────────────────────────────
    print("\n[2/3] DBSCAN …")
    db_labels, best_eps = run_dbscan(X)
    results["dbscan"] = evaluate(X, db_labels)
    results["dbscan"]["best_eps"] = round(best_eps, 3)
    df["cluster_dbscan"] = db_labels
    print(f"  eps={best_eps:.3f}  |  silhouette={results['dbscan']['silhouette']}"
          f"  |  noise={results['dbscan']['n_noise']}")

    # ── Agglomerative ────────────────────────────────────────────────────────
    print("\n[3/3] Agglomerative …")
    agg_labels = run_agglomerative(X, n_clusters=best_k)
    results["agglomerative"] = evaluate(X, agg_labels)
    df["cluster_agglomerative"] = agg_labels
    print(f"  k={best_k}  |  silhouette={results['agglomerative']['silhouette']}")

    # ── Save ─────────────────────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "clustered_episodes.csv")
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    _print_summary(results)
    _print_scenario_dist(df)


def _print_summary(results: dict) -> None:
    print("\n" + "=" * 60)
    print(f"{'Algorithm':<18} {'Clusters':<10} {'Silhouette':<12} {'Davies-B':<12}")
    print("-" * 60)
    for algo, m in results.items():
        print(f"{algo:<18} {str(m.get('n_clusters','?')):<10} "
              f"{str(m.get('silhouette','n/a')):<12} "
              f"{str(m.get('davies_bouldin','n/a')):<12}")
    print("=" * 60)


def _print_scenario_dist(df: pd.DataFrame) -> None:
    if "scenario_name" not in df.columns:
        return
    print("\nScenario distribution (K-Means):")
    print(df["scenario_name"].value_counts().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NGSIM clustering pipeline")
    parser.add_argument("--input", type=Path, default=DEFAULT_IN)
    args = parser.parse_args()
    main(args.input)
