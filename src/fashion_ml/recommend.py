"""
"What will this customer buy next?" - next-week article recommendations (H&M competition framing).

Candidate strategies, all evaluated with MAP@12 on the final week (the Kaggle H&M metric):
  1. popularity      - top sellers of the last week (strong baseline in fashion)
  2. repurchase      - articles the customer bought recently, ranked by recency (fashion = repeat colourways)
  3. item_cf         - item-to-item collaborative filtering (cosine similarity on time-decayed co-purchases)
  4. hybrid          - blended score: recency-weighted repurchase + item-CF similarity + popularity
                       within the customer's favourite product groups + global popularity

    python -m fashion_ml.recommend
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from .data import load
from .metrics import mapk

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
K = 12


class Recommender:
    def __init__(self, history_weeks: int = 26, half_life_days: float = 30.0, neighbours: int = 30):
        self.history_weeks, self.half_life, self.n_neigh = history_weeks, half_life_days, neighbours

    def fit(self, tx: pd.DataFrame, as_of: pd.Timestamp) -> "Recommender":
        tx = tx[(tx["purchase_date"] < as_of) & (tx["purchase_date"] >= as_of - pd.Timedelta(weeks=self.history_weeks))]
        tx = tx[~tx["is_returned"]]  # a returned item is a negative signal, not a preference
        age = (as_of - tx["purchase_date"]).dt.days
        tx = tx.assign(w=0.5 ** (age / self.half_life))
        self.tx = tx
        last_week = tx[tx["purchase_date"] >= as_of - pd.Timedelta(days=7)]
        self.popular = last_week["article_id"].value_counts().index.tolist()
        pop = last_week["article_id"].value_counts()
        self.pop_score = (pop / pop.max()).to_dict()
        self.popular_by_group = {g: d["article_id"].value_counts().index.tolist()[:24]
                                 for g, d in last_week.groupby("product_group_name")}

        # customer x article matrix of time-decayed weights
        self.cust_idx = {c: i for i, c in enumerate(tx["customer_id"].unique())}
        self.items = tx["article_id"].unique()
        self.item_idx = {a: i for i, a in enumerate(self.items)}
        m = sparse.csr_matrix((tx["w"].values, (tx["customer_id"].map(self.cust_idx).values,
                                                tx["article_id"].map(self.item_idx).values)),
                              shape=(len(self.cust_idx), len(self.items)))
        item_norm = normalize(m.T.tocsr())
        sim = (item_norm @ item_norm.T).tocsr()
        sim.setdiag(0)
        sim.eliminate_zeros()
        self.sim = sim
        self.cust_items = tx.groupby("customer_id").apply(
            lambda d: d.groupby("article_id")["w"].sum().sort_values(ascending=False), include_groups=False)
        self.fav_groups = tx.groupby(["customer_id", "product_group_name"])["w"].sum() \
            .sort_values(ascending=False).groupby(level=0).head(2).reset_index() \
            .groupby("customer_id")["product_group_name"].apply(list).to_dict()
        return self

    def _repurchase(self, c) -> list:
        return list(self.cust_items.loc[c].index) if c in self.cust_idx else []

    def _item_cf_scores(self, c) -> dict:
        if c not in self.cust_idx:
            return {}
        hist = self.cust_items.loc[c]
        scores = defaultdict(float)
        for a, w in hist.head(10).items():
            row = self.sim.getrow(self.item_idx[a])
            top = np.argsort(row.data)[::-1][: self.n_neigh]
            for j, s in zip(row.indices[top], row.data[top]):
                scores[self.items[j]] += w * s
        return scores

    def _item_cf(self, c, exclude: set) -> list:
        sc = self._item_cf_scores(c)
        return [a for a, _ in sorted(sc.items(), key=lambda kv: -kv[1]) if a not in exclude]

    @staticmethod
    def _norm(d: dict) -> dict:
        m = max(d.values(), default=0)
        return {k: v / m for k, v in d.items()} if m else {}

    def _hybrid(self, c, weights=(1.0, 0.8, 0.6, 0.5)) -> list:
        w_rep, w_cf, w_grp, w_pop = weights
        rep = self._norm(self.cust_items.loc[c].to_dict()) if c in self.cust_idx else {}
        cf = self._norm(self._item_cf_scores(c))
        grp = {}
        for rank_g, g in enumerate(self.fav_groups.get(c, [])):
            for r, a in enumerate(self.popular_by_group.get(g, [])):
                grp[a] = max(grp.get(a, 0), (1 - r / 24) * (1 if rank_g == 0 else 0.7))
        cands = set(rep) | set(list(cf)[:200]) | set(grp) | set(self.popular[:24])
        score = {a: w_rep * rep.get(a, 0) + w_cf * cf.get(a, 0) + w_grp * grp.get(a, 0)
                    + w_pop * self.pop_score.get(a, 0) for a in cands}
        return [a for a, _ in sorted(score.items(), key=lambda kv: -kv[1])][:K]

    def recommend(self, c, strategy: str = "hybrid") -> list:
        if strategy == "popularity":
            return self.popular[:K]
        if strategy == "hybrid":
            rec = self._hybrid(c)
        elif strategy == "repurchase":
            rec = self._repurchase(c)[:K]
        else:  # item_cf
            rec = self._item_cf(c, set())
        rec += [a for a in self.popular if a not in rec]
        return list(dict.fromkeys(rec))[:K]


def evaluate_week(tx: pd.DataFrame, as_of: pd.Timestamp) -> dict:
    target = tx[(tx["purchase_date"] >= as_of) & (tx["purchase_date"] < as_of + pd.Timedelta(days=7))]
    truth = target.groupby("customer_id")["article_id"].apply(lambda s: list(dict.fromkeys(s))).to_dict()
    rec = Recommender().fit(tx, as_of)
    customers = list(truth)
    out = {"as_of": str(as_of.date()), "customers": len(customers)}
    for strat in ["popularity", "repurchase", "item_cf", "hybrid"]:
        out[strat] = mapk([truth[c] for c in customers], [rec.recommend(c, strat) for c in customers], K)
    return out


def evaluate(n_weeks: int = 4) -> dict:
    """Rolling-origin evaluation: fit on history up to each of the last n weeks, predict that week."""
    tx = load("transactions")
    tx["purchase_date"] = pd.to_datetime(tx["purchase_date"])
    last = tx["purchase_date"].max() - pd.Timedelta(days=6)
    folds = [evaluate_week(tx, last - pd.Timedelta(weeks=i)) for i in range(n_weeks)][::-1]
    strategies = ["popularity", "repurchase", "item_cf", "hybrid"]
    summary = {f"map@12_{s}": round(float(np.mean([f[s] for f in folds])), 5) for s in strategies}
    summary["hybrid_lift_vs_popularity"] = round(summary["map@12_hybrid"] / summary["map@12_popularity"], 2)
    summary["folds"] = [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in f.items()} for f in folds]
    return summary


if __name__ == "__main__":
    REPORTS.mkdir(exist_ok=True)
    res = evaluate()
    (REPORTS / "recommendation_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
