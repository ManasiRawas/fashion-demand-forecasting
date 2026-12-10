"""
Weekly article demand forecasting (1-week-ahead).

    python -m fashion_ml.forecast            # train, evaluate on the holdout, log to MLflow, save artefacts

Holdout = last 13 weeks (Q4: Black Friday + Christmas, the hardest period).
Compared against two baselines every merchandiser already uses:
  * seasonal naive  - same week last year (lag 52)
  * moving average  - mean of the last 4 weeks
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import load
from .features import FEATURES, TARGET, build_features
from .metrics import bias, mae, wape

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
MODELS = ROOT / "models"
HOLDOUT_WEEKS = 13

PARAMS = {
    "objective": "tweedie",           # count-like, zero-inflated demand
    "tweedie_variance_power": 1.2,
    "learning_rate": 0.03,
    "num_leaves": 63,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 42,
}


def split(df: pd.DataFrame):
    weeks = np.sort(df["week_start"].unique())
    cutoff = weeks[-HOLDOUT_WEEKS]
    valid_cut = weeks[-HOLDOUT_WEEKS - 8]  # last 8 pre-holdout weeks for early stopping
    train = df[df["week_start"] < valid_cut]
    valid = df[(df["week_start"] >= valid_cut) & (df["week_start"] < cutoff)]
    test = df[df["week_start"] >= cutoff]
    return train, valid, test


def evaluate(test: pd.DataFrame, preds: dict[str, np.ndarray]) -> dict:
    out = {}
    for name, p in preds.items():
        grp = test.assign(p=p).groupby(["product_group_name", "week_start"], observed=True)[[TARGET, "p"]].sum()
        out[name] = {
            "wape_article_week": round(wape(test[TARGET], p), 4),
            "mae_article_week": round(mae(test[TARGET], p), 4),
            "bias": round(bias(test[TARGET], p), 4),
            "wape_group_week": round(wape(grp[TARGET], grp["p"]), 4),
        }
    return out


def main() -> dict:
    FIG.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = build_features(load("weekly_demand"))
    df = df[df["weeks_since_launch"] >= 1]  # need at least one week of history
    train, valid, test = split(df)

    dtrain = lgb.Dataset(train[FEATURES], train[TARGET], categorical_feature="auto")
    dvalid = lgb.Dataset(valid[FEATURES], valid[TARGET], reference=dtrain)
    model = lgb.train(PARAMS, dtrain, num_boost_round=3000, valid_sets=[dvalid],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    # refit on train+valid with the chosen number of rounds
    full = pd.concat([train, valid])
    model = lgb.train(PARAMS, lgb.Dataset(full[FEATURES], full[TARGET], categorical_feature="auto"),
                      num_boost_round=model.best_iteration)

    preds = {
        "lightgbm": np.clip(model.predict(test[FEATURES]), 0, None),
        "seasonal_naive_lag52": test["lag_52"].fillna(test["roll_mean_4"]).fillna(0).values,
        "moving_average_4w": test["roll_mean_4"].fillna(0).values,
    }
    results = evaluate(test, preds)
    best_base = min(v["wape_article_week"] for k, v in results.items() if k != "lightgbm")
    results["improvement_vs_best_baseline_pct"] = round(
        100 * (best_base - results["lightgbm"]["wape_article_week"]) / best_base, 1)
    results["holdout"] = {"weeks": HOLDOUT_WEEKS, "from": str(test["week_start"].min().date()),
                          "to": str(test["week_start"].max().date()), "rows": int(len(test)),
                          "train_rows": int(len(full)), "best_iteration": int(model.num_trees())}

    # by product group
    by_group = (test.assign(p=preds["lightgbm"])
                .groupby("product_group_name", observed=True)
                .apply(lambda g: pd.Series({"units": g[TARGET].sum(), "wape": wape(g[TARGET], g["p"]),
                                            "bias": bias(g[TARGET], g["p"])}), include_groups=False)
                .sort_values("units", ascending=False))
    by_group.to_csv(REPORTS / "forecast_by_group.csv")

    # artefacts
    joblib.dump(model, MODELS / "lgbm_demand.joblib")
    test.assign(forecast=preds["lightgbm"], baseline_ma4=preds["moving_average_4w"])[
        ["article_id", "week_start", "product_group_name", TARGET, "forecast", "baseline_ma4"]
    ].to_parquet(REPORTS / "holdout_predictions.parquet", index=False)
    (REPORTS / "forecast_metrics.json").write_text(json.dumps(results, indent=2))

    # charts
    agg = test.assign(lgbm=preds["lightgbm"], ma4=preds["moving_average_4w"], snaive=preds["seasonal_naive_lag52"]) \
        .groupby("week_start")[[TARGET, "lgbm", "ma4", "snaive"]].sum()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(agg.index, agg[TARGET], "k-o", label="Actual", lw=2)
    ax.plot(agg.index, agg["lgbm"], "-o", color="#12355b", label="LightGBM")
    ax.plot(agg.index, agg["ma4"], "--", color="#e07b39", label="4-week moving average")
    ax.plot(agg.index, agg["snaive"], ":", color="grey", label="Same week last year")
    ax.set_title("Holdout (Q4): total weekly units, actual vs forecast")
    ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(FIG / "forecast_vs_actual.png", dpi=140); plt.close(fig)

    imp = pd.Series(model.feature_importance("gain"), index=FEATURES).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.plot.barh(ax=ax, color="#12355b"); ax.set_title("LightGBM feature importance (gain)")
    fig.tight_layout(); fig.savefig(FIG / "feature_importance.png", dpi=140); plt.close(fig)

    # SHAP
    try:
        import shap

        sample = test[FEATURES].sample(min(3000, len(test)), random_state=0)
        sv = shap.TreeExplainer(model).shap_values(sample)
        shap.summary_plot(sv, sample, show=False, max_display=15)
        plt.gcf().set_size_inches(8, 6); plt.tight_layout()
        plt.savefig(FIG / "shap_summary.png", dpi=140); plt.close()
    except Exception as e:  # noqa: BLE001
        print(f"SHAP skipped: {e}")

    # MLflow
    try:
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
        mlflow.set_experiment("fashion-demand-forecasting")
        with mlflow.start_run(run_name="lightgbm_tweedie"):
            mlflow.log_params({**PARAMS, "holdout_weeks": HOLDOUT_WEEKS, "n_features": len(FEATURES)})
            for name, m in results.items():
                if isinstance(m, dict) and name != "holdout":
                    mlflow.log_metrics({f"{name}.{k}": v for k, v in m.items()})
            mlflow.log_metric("improvement_vs_best_baseline_pct", results["improvement_vs_best_baseline_pct"])
            for f in FIG.glob("*.png"):
                mlflow.log_artifact(str(f))
            mlflow.log_artifact(str(REPORTS / "forecast_metrics.json"))
    except Exception as e:  # noqa: BLE001
        print(f"MLflow logging skipped: {e}")

    print(json.dumps(results, indent=2))
    print(by_group.round(3))
    return results


if __name__ == "__main__":
    main()
