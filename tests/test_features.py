import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fashion_ml.features import FEATURES, build_features  # noqa: E402
from fashion_ml.metrics import apk, bias, mapk, wape  # noqa: E402


def toy_weekly(n_weeks=60):
    weeks = pd.date_range("2024-01-01", periods=n_weeks, freq="W-MON")
    rows = []
    for art, grp in [(1, "Outerwear"), (2, "Swimwear")]:
        for i, w in enumerate(weeks):
            rows.append(dict(article_id=art, week_start=w, product_group_name=grp, product_type="t", colour="c",
                             index_name="i", weeks_since_launch=i, units_sold=i * art, revenue=0.0,
                             avg_selling_price=10.0, avg_list_price=10.0, discounted_share=0.0, online_share=0.5,
                             closing_stock=100, is_stockout=False, has_black_friday=0, has_sale_period=0))
    return pd.DataFrame(rows)


def test_no_target_leakage_in_lags():
    df = build_features(toy_weekly())
    a1 = df[df.article_id == 1].reset_index(drop=True)
    # units_sold = week index, so lag_k must equal index - k and never the current value
    assert (a1.loc[10:, "lag_1"] == a1.loc[10:, "units_sold"] - 1).all()
    assert (a1.loc[10:, "roll_mean_4"] == a1.loc[10:, "units_sold"] - 2.5).all()  # mean of t-1..t-4
    assert a1.loc[0, ["lag_1", "roll_mean_4"]].isna().all()


def test_lags_do_not_cross_articles():
    df = build_features(toy_weekly())
    first_a2 = df[df.article_id == 2].iloc[0]
    assert np.isnan(first_a2["lag_1"])


def test_feature_list_present():
    df = build_features(toy_weekly())
    assert set(FEATURES) <= set(df.columns)


def test_metrics():
    assert wape([10, 10], [8, 12]) == 0.2
    assert bias([10, 10], [12, 12]) == 0.2
    assert apk([1, 2], [1, 3, 2], k=12) == (1 + 2 / 3) / 2
    assert mapk([[1], [5]], [[1], [2]]) == 0.5
