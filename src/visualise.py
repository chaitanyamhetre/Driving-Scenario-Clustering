"""
visualise.py
------------
Generates all figures for the README and notebook from NGSIM clustering results.

figures/
  01_feature_distributions.png   — violin plots of 4 key features
  02_pca_all_algorithms.png      — PCA scatter for all 3 algorithms
  03_elbow_silhouette.png        — K selection curves
  04_cluster_radar.png           — radar chart of K-Means centroids
  05_safety_heatmap.png          — mean safety index per cluster
  06_scenario_distribution.png   — episode count per scenario type
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

RESULTS_DIR = Path(__file__).parent.parent / "results"
FIGURES_DIR = Path(__file__).parent.parent / "figures"

FEATURE_COLS = [
    "v_mean_mps", "v_std_mps", "v_cv",
    "long_acc_rms", "max_decel",
    "n_lane_changes", "ttc_min_s", "safety_index",
]

PALETTE = [
    "#005f73","#0a9396","#94d2bd","#e9d8a6",
    "#ee9b00","#ca6702","#bb3e03","#ae2012","#9b2226",
]

SCENARIO_COLORS = {
    "highway_freeflow":      "#0a9396",
    "highway_congestion":    "#ee9b00",
    "stop_and_go":           "#ca6702",
    "lane_change_safe":      "#94d2bd",
    "lane_change_critical":  "#bb3e03",
    "cut_in_or_tailgate":    "#ae2012",
    "emergency_brake":       "#9b2226",
}

plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "figure.dpi":         150,
    "axes.prop_cycle":    plt.cycler(color=PALETTE),
})


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def _load() -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(RESULTS_DIR / "clustered_episodes.csv", index_col="episode_id")
    X  = StandardScaler().fit_transform(df[FEATURE_COLS])
    return df, X


# ---------------------------------------------------------------------------
# 1. Feature distributions
# ---------------------------------------------------------------------------

def plot_distributions(df: pd.DataFrame) -> None:
    feats   = ["v_mean_mps", "long_acc_rms", "ttc_min_s", "n_lane_changes"]
    titles  = ["Mean Speed (m/s)", "Long. Acc. RMS (m/s²)",
               "Min TTC (s)", "Lane Changes per Episode"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))

    if "scenario_name" in df.columns:
        scenarios = sorted(df["scenario_name"].unique())
        for ax, feat, title in zip(axes, feats, titles):
            groups = [df.loc[df["scenario_name"] == s, feat].dropna().values
                      for s in scenarios]
            parts  = ax.violinplot(groups, positions=range(len(scenarios)),
                                   showmedians=True, showextrema=False)
            for i, pc in enumerate(parts["bodies"]):
                c = SCENARIO_COLORS.get(scenarios[i], PALETTE[i % len(PALETTE)])
                pc.set_facecolor(c); pc.set_alpha(0.75)
            ax.set_xticks(range(len(scenarios)))
            ax.set_xticklabels([s.replace("_","\n") for s in scenarios],
                               fontsize=6)
            ax.set_title(title, fontsize=9)
    else:
        for ax, feat, title in zip(axes, feats, titles):
            ax.hist(df[feat].dropna(), bins=40, color=PALETTE[0], alpha=0.7)
            ax.set_title(title, fontsize=9)

    fig.suptitle("Feature Distributions by Scenario Type (K-Means)", fontsize=11)
    fig.tight_layout()
    _save("01_feature_distributions.png")


# ---------------------------------------------------------------------------
# 2. PCA scatter — all algorithms
# ---------------------------------------------------------------------------

def plot_pca(df: pd.DataFrame, X: np.ndarray) -> None:
    pca = PCA(n_components=2, random_state=42)
    X2  = pca.fit_transform(X)
    ev  = pca.explained_variance_ratio_

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    pairs = [
        ("K-Means",       "cluster_kmeans"),
        ("DBSCAN",        "cluster_dbscan"),
        ("Agglomerative", "cluster_agglomerative"),
    ]
    for ax, (title, col) in zip(axes, pairs):
        labels = df[col].values
        for i, lbl in enumerate(sorted(set(labels))):
            mask  = labels == lbl
            color = "#cccccc" if lbl == -1 else PALETTE[i % len(PALETTE)]
            name  = "noise"   if lbl == -1 else f"cl.{lbl}"
            ax.scatter(X2[mask, 0], X2[mask, 1],
                       c=color, s=6, alpha=0.5, label=name, linewidths=0)
        ax.set_xlabel(f"PC1 ({ev[0]:.0%})", fontsize=8)
        ax.set_ylabel(f"PC2 ({ev[1]:.0%})", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=5, markerscale=2, ncol=3,
                  loc="upper right", framealpha=0.5)

    fig.suptitle("PCA Projection — Driving Episode Clusters (NGSIM US-101)", fontsize=11)
    fig.tight_layout()
    _save("02_pca_all_algorithms.png")


# ---------------------------------------------------------------------------
# 3. Elbow / silhouette
# ---------------------------------------------------------------------------

def plot_elbow(metrics: dict) -> None:
    elbow  = metrics["kmeans"]["elbow"]
    ks     = [e["k"]          for e in elbow]
    ines   = [e["inertia"]    for e in elbow]
    sils   = [e["silhouette"] for e in elbow]
    best_k = metrics["kmeans"]["best_k"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(ks, ines, "o-", color=PALETTE[0])
    ax1.axvline(best_k, color="#ae2012", ls="--", alpha=0.7, label=f"best k={best_k}")
    ax1.set_xlabel("k"); ax1.set_ylabel("Inertia (WCSS)")
    ax1.set_title("Elbow Curve"); ax1.legend()

    ax2.plot(ks, sils, "s-", color=PALETTE[2])
    ax2.axvline(best_k, color="#ae2012", ls="--", alpha=0.7, label=f"best k={best_k}")
    ax2.set_xlabel("k"); ax2.set_ylabel("Silhouette Score")
    ax2.set_title("Silhouette vs k"); ax2.legend()

    fig.suptitle("K-Means Hyperparameter Selection", fontsize=11)
    fig.tight_layout()
    _save("03_elbow_silhouette.png")


# ---------------------------------------------------------------------------
# 4. Cluster radar chart
# ---------------------------------------------------------------------------

def plot_radar(df: pd.DataFrame) -> None:
    feats = ["v_mean_mps", "long_acc_rms", "ttc_min_s",
             "n_lane_changes", "v_cv", "max_decel"]
    labels = sorted(df["cluster_kmeans"].unique())
    centroids = (df.groupby("cluster_kmeans")[feats]
                   .mean()
                   .apply(lambda col: (col - col.min()) /
                          (col.max() - col.min() + 1e-9)))

    N     = len(feats)
    theta = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    theta += theta[:1]

    fig, ax = plt.subplots(subplot_kw={"polar": True}, figsize=(7, 7))
    for i, k in enumerate(labels):
        name = f"cl.{k}"
        if "scenario_name" in df.columns:
            top = df[df["cluster_kmeans"] == k]["scenario_name"].mode()
            if len(top):
                name = top.iloc[0].replace("_", " ")
        vals = centroids.loc[k].tolist() + centroids.loc[k].tolist()[:1]
        ax.plot(theta, vals, "o-", lw=1.5,
                color=PALETTE[i % len(PALETTE)], label=name)
        ax.fill(theta, vals, alpha=0.07, color=PALETTE[i % len(PALETTE)])

    ax.set_xticks(theta[:-1])
    ax.set_xticklabels([f.replace("_", "\n") for f in feats], size=8)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25","0.5","0.75","1.0"], size=6)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    ax.set_title("Cluster Feature Profiles\n(normalised centroids — K-Means)",
                 size=11, pad=20)
    fig.tight_layout()
    _save("04_cluster_radar.png")


# ---------------------------------------------------------------------------
# 5. Safety heatmap
# ---------------------------------------------------------------------------

def plot_safety_heatmap(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    algos = [("K-Means", "cluster_kmeans"),
             ("DBSCAN",  "cluster_dbscan"),
             ("Agglomerative", "cluster_agglomerative")]

    for ax, (title, col) in zip(axes, algos):
        sub = df[df[col] != -1].copy()
        pivot = sub.groupby(col)["safety_index"].mean().sort_index()
        bars  = ax.bar(range(len(pivot)), pivot.values,
                       color=[PALETTE[i % len(PALETTE)] for i in range(len(pivot))])
        ax.set_xticks(range(len(pivot)))
        ax.set_xticklabels([f"cl.{k}" for k in pivot.index], fontsize=8)
        ax.set_ylabel("Mean Safety Index")
        ax.set_title(title, fontsize=9)
        # Colour bar by safety level
        for bar, val in zip(bars, pivot.values):
            color = "#9b2226" if val < 1.5 else ("#ee9b00" if val < 5 else "#0a9396")
            bar.set_color(color)

    fig.suptitle("Mean Safety Index per Cluster  (red = high risk, green = low risk)",
                 fontsize=10)
    fig.tight_layout()
    _save("05_safety_heatmap.png")


# ---------------------------------------------------------------------------
# 6. Scenario distribution
# ---------------------------------------------------------------------------

def plot_scenario_dist(df: pd.DataFrame) -> None:
    if "scenario_name" not in df.columns:
        return
    counts = df["scenario_name"].value_counts()
    colors = [SCENARIO_COLORS.get(n, PALETTE[i % len(PALETTE)])
              for i, n in enumerate(counts.index)]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(counts.index, counts.values, color=colors, alpha=0.85)
    ax.set_xlabel("Number of Episodes")
    ax.set_title("Discovered Scenario Distribution (NGSIM US-101)", fontsize=11)
    for v, (y, c) in enumerate(zip(range(len(counts)), counts.values)):
        ax.text(c + 5, y, str(c), va="center", fontsize=8)
    fig.tight_layout()
    _save("06_scenario_distribution.png")


# ---------------------------------------------------------------------------
# utils
# ---------------------------------------------------------------------------

def _save(name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    p = FIGURES_DIR / name
    plt.savefig(p, bbox_inches="tight")
    plt.close()
    print(f"  saved → {p}")


def main() -> None:
    print("Loading clustered episodes …")
    df, X = _load()
    with open(RESULTS_DIR / "metrics.json") as f:
        metrics = json.load(f)

    print("Generating figures …")
    plot_distributions(df)
    plot_pca(df, X)
    plot_elbow(metrics)
    plot_radar(df)
    plot_safety_heatmap(df)
    plot_scenario_dist(df)
    print("\nAll figures written to ./figures/")


if __name__ == "__main__":
    main()
