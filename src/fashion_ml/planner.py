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
    meta = rec.tx.drop_duplicates("article_id").set_index("article_id")["product_group_name"]
    liked_groups = set(meta.reindex(liked).dropna())
    attrs = getattr(rec, "article_attrs", None)
    liked_sections = set(attrs.reindex(liked)["index_name"].dropna()) if attrs is not None else set()
    liked_colours = set(attrs.reindex(liked)["colour"].dropna()) if attrs is not None else set()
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
    # co-purchase similarity is blurred by heavy shoppers who buy everything, so
    # boost candidates that share the visitor's taste: same product group, section, colour
    for cand in scores:
        boost = 1.0
        if meta.get(cand) in liked_groups:
            boost += 1.0
        if attrs is not None and cand in attrs.index:
            boost += 0.5 * (attrs.at[cand, "index_name"] in liked_sections)
            boost += 0.25 * (attrs.at[cand, "colour"] in liked_colours)
        scores[cand] *= boost
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
    out = [(a, s, because[a]) for a, s in ranked]
    # guarantee at least a third of the edit comes from the visitor's chosen categories
    in_taste = [o for o in out if meta.get(o[0]) in liked_groups]
    need = max(k // 3 - len(in_taste), 0)
    if need:
        extra = []
        for g in liked_groups:
            extra += [a for a in rec.popular_by_group.get(g, []) if a not in liked and a not in {o[0] for o in out}]
        if len(extra) < need:  # out-of-season category: fall back to its all-time bestsellers
            for g in liked_groups:
                best = rec.tx.loc[rec.tx["product_group_name"] == g, "article_id"].value_counts().index
                extra += [a for a in best if a not in liked and a not in extra and a not in {o[0] for o in out}][:k]
        keep = in_taste + [o for o in out if o not in in_taste][: k - len(in_taste) - min(need, len(extra))]
        out = keep + [(a, 0.0, None) for a in extra[:need]]
    if len(out) < k:  # top up with bestsellers from the same product groups
        groups = rec.tx.loc[rec.tx["article_id"].isin(liked), "product_group_name"].unique()
        for g in groups:
            for a in rec.popular_by_group.get(g, []):
                if a not in liked and a not in {o[0] for o in out}:
                    out.append((a, 0.0, None))
                if len(out) >= k:
                    break
    return pd.DataFrame(out[:k], columns=["article_id", "score", "because_you_liked"])
