"""
Interactive helpers used by the Streamlit app.

* NextWeekPlanner - what-if demand forecast for one article next week, given the
  commercial levers a merchandiser controls (price, discount, sale / Black Friday),
  plus a suggested order quantity.
* style_recommendations - cold-start recommendations for a visitor who picks a few
  articles they like (no purchase history needed).
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import FEATURES, build_features

ROOT = Path(__file__).resolve().parents[2]


class NextWeekPlanner:
    def __init__(self, weekly: pd.DataFrame, model_path: Path | None = None):
        self.model = joblib.load(model_path or ROOT / "models" / "lgbm_demand.joblib")
        weekly = weekly.copy()
        weekly["week_start"] = pd.to_datetime(weekly["week_start"])
        self.last_week = weekly["week_start"].max()
        self.next_week = self.last_week + pd.Timedelta(weeks=1)
        # append an empty "next week" row per active article, then build features once:
        # every lag / rolling feature for that row uses only real history.
        last = weekly[weekly["week_start"] == self.last_week]
        future = last.assign(week_start=self.next_week, units_sold=np.nan, revenue=np.nan,
                             weeks_since_launch=last["weeks_since_launch"] + 1)
        feats = build_features(pd.concat([weekly, future], ignore_index=True))
        self.history = feats[feats["week_start"] <= self.last_week]
        self.future = feats[feats["week_start"] == self.next_week].set_index("article_id")

    def articles(self) -> pd.Index:
        return self.future.index

    def baseline(self, article_id) -> dict:
        row = self.future.loc[article_id]
        return {
            "list_price": float(row["list_price"]) if pd.notna(row["list_price"]) else 30.0,
            "discount": float(row["planned_discount_share"]),
            "last_4w_avg": float(row["roll_mean_4"]) if pd.notna(row["roll_mean_4"]) else 0.0,
            "stock": float(row["opening_stock"]) if pd.notna(row["opening_stock"]) else 0.0,
        }

    def predict(self, article_id, list_price: float, discount: float, sale_period: bool, black_friday: bool) -> float:
        x = self.future.loc[[article_id], FEATURES].copy()
        x["list_price"] = list_price
        x["planned_discount_share"] = discount
        x["has_sale_period"] = int(sale_period)
        x["has_black_friday"] = int(black_friday)
        return float(max(self.model.predict(x)[0], 0.0))

    def history_for(self, article_id, weeks: int = 26) -> pd.DataFrame:
        h = self.history[self.history["article_id"] == article_id]
        return h.sort_values("week_start").tail(weeks)[["week_start", "units_sold"]]

    @staticmethod
    def order_quantity(forecast: float, stock: float, weeks_cover: int = 3, safety: float = 0.2) -> int:
        """Order enough to cover `weeks_cover` weeks of the forecast plus a safety buffer."""
        target = forecast * weeks_cover * (1 + safety)
        return int(np.ceil(max(target - stock, 0)))


def style_recommendations(rec, liked: list, k: int = 12) -> pd.DataFrame:
    """
    Cold-start recommendations from a handful of liked articles, using the fitted
    Recommender's item-item similarity, with popularity in the liked items' product
    groups as a fallback. Returns article_id, score and the liked item that explains it.
    """
    scores, because = {}, {}
    for a in liked:
        if a not in rec.item_idx:
            continue
        row = rec.sim.getrow(rec.item_idx[a])
        top = np.argsort(row.data)[::-1][:60]
        for j, s in zip(row.indices[top], row.data[top]):
            cand = rec.items[j]
            if cand in liked:
                continue
            if s > scores.get(cand, 0):
                because[cand] = a
            scores[cand] = scores.get(cand, 0) + float(s)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
    out = [(a, s, because[a]) for a, s in ranked]
    if len(out) < k:  # top up with bestsellers from the same product groups
        groups = rec.tx.loc[rec.tx["article_id"].isin(liked), "product_group_name"].unique()
        for g in groups:
            for a in rec.popular_by_group.get(g, []):
                if a not in liked and a not in {o[0] for o in out}:
                    out.append((a, 0.0, None))
                if len(out) >= k:
                    break
    return pd.DataFrame(out[:k], columns=["article_id", "score", "because_you_liked"])
