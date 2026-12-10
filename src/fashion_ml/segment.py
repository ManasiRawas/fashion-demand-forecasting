"""
Behavioural customer segmentation with K-Means (complements the rule-based RFM in dbt).

Features: log recency, log frequency, log monetary, avg basket value, return rate, tenure.
k is chosen by silhouette score (k = 3..8). Clusters are named from their profile.

    python -m fashion_ml.segment
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .data import load

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
FEATS = ["recency_days", "frequency", "monetary", "avg_basket_value", "return_rate", "tenure_days"]


def prepare(rfm: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    df = rfm.dropna(subset=FEATS).copy()
    df = df[df["monetary"] > 0]
    X = pd.DataFrame({
        "log_recency": np.log1p(df["recency_days"]),
        "log_frequency": np.log1p(df["frequency"]),
        "log_monetary": np.log1p(df["monetary"]),
        "log_basket": np.log1p(df["avg_basket_value"]),
        "return_rate": df["return_rate"],
        "log_tenure": np.log1p(df["tenure_days"]),
    })
    return df, StandardScaler().fit_transform(X)


def name_cluster(p: pd.Series, med: pd.Series) -> str:
    if p["recency_days"] > med["recency_days"] * 2 and p["frequency"] <= med["frequency"]:
        return "Lapsed one-timers"
    if p["frequency"] >= med["frequency"] * 2 and p["monetary"] >= med["monetary"] * 2:
        return "VIP regulars"
    if p["return_rate"] >= med["return_rate"] * 1.6:
        return "Serial returners"
    if p["tenure_days"] < med["tenure_days"] * 0.5 and p["recency_days"] <= med["recency_days"]:
        return "New & active"
    if p["avg_basket_value"] >= med["avg_basket_value"] * 1.3:
        return "Big-basket occasionals"
    return "Steady mid-value"


def main() -> dict:
    REPORTS.mkdir(exist_ok=True)
    rfm = load("rfm")
    df, X = prepare(rfm)
    scores = {}
    sample = np.random.default_rng(0).choice(len(X), min(6000, len(X)), replace=False)
    for k in range(3, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        scores[k] = silhouette_score(X[sample], km.labels_[sample])
    best_k = max(scores, key=scores.get)
    km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X)
    df["cluster"] = km.labels_

    med = df[FEATS].median()
    prof = df.groupby("cluster")[FEATS].median()
    prof["customers"] = df.groupby("cluster").size()
    prof["share_of_revenue"] = df.groupby("cluster")["monetary"].sum() / df["monetary"].sum()
    names, used = {}, {}
    for c, p in prof.iterrows():
        n = name_cluster(p, med)
        used[n] = used.get(n, 0) + 1
        names[c] = n if used[n] == 1 else f"{n} {used[n]}"
    prof["segment"] = prof.index.map(names)
    df["segment"] = df["cluster"].map(names)

    df[["customer_id", "segment", "rfm_segment"] + FEATS].to_parquet(REPORTS / "customer_segments.parquet", index=False)
    prof.round(3).to_csv(REPORTS / "segment_profiles.csv")

    pcs = PCA(2, random_state=0).fit_transform(X[sample])
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in sorted(df["cluster"].unique()):
        m = df["cluster"].values[sample] == c
        ax.scatter(pcs[m, 0], pcs[m, 1], s=6, alpha=0.5, label=names[c])
    ax.set_title(f"Customer segments (K-Means, k={best_k}) - PCA projection")
    ax.legend(markerscale=3, fontsize=8)
    fig.tight_layout(); fig.savefig(REPORTS / "figures" / "segments_pca.png", dpi=140); plt.close(fig)

    xtab = pd.crosstab(df["segment"], df["rfm_segment"], normalize="index").round(2)
    xtab.to_csv(REPORTS / "segment_vs_rfm.csv")
    out = {"k": best_k, "silhouette": {k: round(v, 3) for k, v in scores.items()},
           "profiles": prof.reset_index().round(3).to_dict(orient="records")}
    (REPORTS / "segmentation.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"best k = {best_k}  silhouette = {scores[best_k]:.3f}")
    print(prof.round(2).to_string())
    return out


if __name__ == "__main__":
    main()
