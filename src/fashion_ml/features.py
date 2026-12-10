"""
Feature engineering for weekly article demand.

Every feature for week t uses only information available at the end of week t-1,
EXCEPT planned commercial levers that a retailer knows in advance (list price,
planned promotion/discount share, sale-period and Black Friday flags).
tests/test_features.py checks there is no target leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = [1, 2, 3, 4, 8, 13, 52]
ROLL_WINDOWS = [4, 8, 13]
CATEGORICAL = ["product_group_name", "product_type", "colour", "index_name"]
TARGET = "units_sold"


def build_features(weekly: pd.DataFrame) -> pd.DataFrame:
    df = weekly.copy()
    df["week_start"] = pd.to_datetime(df["week_start"])
    df = df.sort_values(["article_id", "week_start"]).reset_index(drop=True)
    g = df.groupby("article_id", sort=False)[TARGET]

    for lag in LAGS:
        df[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(1)
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = shifted.groupby(df["article_id"]).transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
    df["roll_std_8"] = shifted.groupby(df["article_id"]).transform(lambda s: s.rolling(8, min_periods=2).std())
    df["trend_4_vs_13"] = df["roll_mean_4"] / (df["roll_mean_13"] + 0.1)
    df["cum_units_to_date"] = shifted.groupby(df["article_id"]).cumsum()

    # category-level momentum (all articles in the same group, last week)
    grp_week = df.groupby(["product_group_name", "week_start"])[TARGET].sum().rename("grp_units").reset_index()
    grp_week["grp_units_lag_1"] = grp_week.groupby("product_group_name")["grp_units"].shift(1)
    grp_week["grp_units_lag_52"] = grp_week.groupby("product_group_name")["grp_units"].shift(52)
    df = df.merge(grp_week.drop(columns="grp_units"), on=["product_group_name", "week_start"], how="left")

    # store-level seasonality from last year: how much did this week grow vs. the prior week
    # one year ago? (captures Black Friday / Christmas / sale uplifts before they happen)
    store = df.groupby("week_start")[TARGET].sum().rename("store_units").to_frame()
    store["store_units_lag_1"] = store["store_units"].shift(1)
    store["seasonal_ratio_ly"] = store["store_units"].shift(52) / store["store_units"].shift(53)
    store["seasonal_ratio_ly_next"] = store["store_units"].shift(51) / store["store_units"].shift(53)
    df = df.merge(store.drop(columns="store_units"), left_on="week_start", right_index=True, how="left")
    df["expected_uplift"] = df["roll_mean_4"] * df["seasonal_ratio_ly"]

    # stock available at the start of the week (= last week's closing stock)
    df["opening_stock"] = df.groupby("article_id")["closing_stock"].shift(1)
    df["was_stockout_last_week"] = df.groupby("article_id")["is_stockout"].shift(1).astype(float)

    # calendar
    iso = df["week_start"].dt.isocalendar()
    df["week_of_year"] = iso.week.astype(int)
    df["month"] = df["week_start"].dt.month
    df["woy_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["woy_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 52)

    # planned commercial levers (known in advance): fill price when the article didn't sell
    df["list_price"] = df.groupby("article_id")["avg_list_price"].transform(lambda s: s.ffill().bfill())
    df["planned_discount_share"] = df["discounted_share"].fillna(0)
    df["has_black_friday"] = df["has_black_friday"].fillna(0).astype(int)
    df["has_sale_period"] = df["has_sale_period"].fillna(0).astype(int)

    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


FEATURES = (
    [f"lag_{l}" for l in LAGS]
    + [f"roll_mean_{w}" for w in ROLL_WINDOWS]
    + ["roll_std_8", "trend_4_vs_13", "cum_units_to_date", "grp_units_lag_1", "grp_units_lag_52",
       "store_units_lag_1", "seasonal_ratio_ly", "seasonal_ratio_ly_next", "expected_uplift",
       "opening_stock", "was_stockout_last_week", "weeks_since_launch", "week_of_year", "month",
       "woy_sin", "woy_cos", "list_price", "planned_discount_share", "has_black_friday", "has_sale_period"]
    + CATEGORICAL
)
