"""
Fashion Demand & Personalisation Studio

    streamlit run app/streamlit_app.py

Run `python run_pipeline.py` first to train the models and produce the reports.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fashion_ml.data import load  # noqa: E402
from fashion_ml.recommend import Recommender  # noqa: E402

REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"

st.set_page_config(page_title="Fashion Demand & Personalisation Studio", page_icon="👗", layout="wide")
st.title("Fashion Demand & Personalisation Studio")
st.caption("Weekly demand forecasting · next-week recommendations · customer segments. Data: fashion-retail-data-platform marts.")


@st.cache_data
def holdout() -> pd.DataFrame:
    return pd.read_parquet(REPORTS / "holdout_predictions.parquet")


@st.cache_data
def articles() -> pd.DataFrame:
    return load("articles").set_index("article_id")


@st.cache_resource
def recommender():
    tx = load("transactions")
    tx["purchase_date"] = pd.to_datetime(tx["purchase_date"])
    as_of = tx["purchase_date"].max() + pd.Timedelta(days=1)
    return Recommender().fit(tx, as_of), tx


tab1, tab2, tab3, tab4 = st.tabs(["📈 Demand forecast", "🧠 Model insight", "🛍️ Recommendations", "👥 Segments"])

with tab1:
    m = json.loads((REPORTS / "forecast_metrics.json").read_text())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("WAPE (article-week)", f"{m['lightgbm']['wape_article_week']:.1%}",
              f"{-m['improvement_vs_best_baseline_pct']:.1f}% vs best baseline", delta_color="inverse")
    c2.metric("WAPE (group-week)", f"{m['lightgbm']['wape_group_week']:.1%}",
              f"{m['lightgbm']['wape_group_week'] - m['moving_average_4w']['wape_group_week']:+.1%} vs 4-wk MA",
              delta_color="inverse")
    c3.metric("Forecast bias", f"{m['lightgbm']['bias']:+.1%}")
    c4.metric("Holdout", f"{m['holdout']['weeks']} weeks", f"{m['holdout']['from']} → {m['holdout']['to']}", delta_color="off")

    h = holdout()
    groups = ["All"] + sorted(h["product_group_name"].astype(str).unique())
    g = st.selectbox("Product group", groups)
    sub = h if g == "All" else h[h["product_group_name"].astype(str) == g]
    weekly = sub.groupby("week_start")[["units_sold", "forecast", "baseline_ma4"]].sum()
    weekly.columns = ["Actual", "LightGBM forecast", "4-week moving average"]
    st.subheader(f"Weekly units, {g}")
    st.line_chart(weekly)

    top = sub.groupby("article_id")["units_sold"].sum().nlargest(50).index
    art = st.selectbox("Article (top 50 sellers)", top,
                       format_func=lambda a: f"{a} - {articles().loc[a, 'product_name'] if a in articles().index else ''}")
    st.line_chart(sub[sub["article_id"] == art].set_index("week_start")[["units_sold", "forecast"]])

    st.subheader("Accuracy by product group")
    st.dataframe(pd.read_csv(REPORTS / "forecast_by_group.csv").style.format({"wape": "{:.1%}", "bias": "{:+.1%}", "units": "{:,.0f}"}),
                 hide_index=True, width="stretch")

with tab2:
    a, b = st.columns(2)
    if (FIG / "shap_summary.png").exists():
        a.image(str(FIG / "shap_summary.png"), caption="SHAP: what drives the forecast")
    b.image(str(FIG / "feature_importance.png"), caption="Feature importance (gain)")
    st.image(str(FIG / "forecast_vs_actual.png"), caption="Q4 holdout: LightGBM vs baselines")

with tab3:
    rm = json.loads((REPORTS / "recommendation_metrics.json").read_text())
    cols = st.columns(4)
    for col, s in zip(cols, ["popularity", "repurchase", "item_cf", "hybrid"]):
        col.metric(f"MAP@12 {s}", f"{rm[f'map@12_{s}']:.4f}")
    st.caption(f"Rolling evaluation over the last {len(rm['folds'])} weeks. Hybrid = {rm['hybrid_lift_vs_popularity']}× the popularity baseline.")
    rec, tx = recommender()
    top_customers = tx["customer_id"].value_counts().head(200).index.tolist()
    cust = st.selectbox("Customer (top 200 by purchases)", top_customers, format_func=lambda c: c[:12] + "…")
    left, right = st.columns(2)
    hist = tx[tx["customer_id"] == cust].sort_values("purchase_date", ascending=False).head(12)
    left.markdown("**Recent purchases**")
    left.dataframe(hist.merge(articles()[["product_name"]], left_on="article_id", right_index=True, how="left")[
        ["purchase_date", "product_name", "product_group_name", "sale_amount"]], hide_index=True, width="stretch")
    recs = rec.recommend(cust, "hybrid")
    right.markdown("**Recommended for next week (hybrid)**")
    right.dataframe(articles().reindex(recs)[["product_name", "product_group_name", "colour", "current_list_price"]]
                    .reset_index(), hide_index=True, width="stretch")

with tab4:
    prof = pd.read_csv(REPORTS / "segment_profiles.csv")
    st.dataframe(prof[["segment", "customers", "share_of_revenue", "recency_days", "frequency", "monetary",
                       "avg_basket_value", "return_rate"]].style.format(
        {"share_of_revenue": "{:.0%}", "monetary": "£{:,.0f}", "avg_basket_value": "£{:,.0f}", "return_rate": "{:.0%}"}),
        hide_index=True, width="stretch")
    c1, c2 = st.columns([3, 2])
    c1.image(str(FIG / "segments_pca.png"))
    c2.markdown("**Suggested actions**")
    c2.markdown("""
- **VIP regulars:** early access to drops, no blanket discounts.
- **Steady mid-value:** cross-sell their favourite categories (hybrid recommender).
- **Serial returners:** size guidance and fit notes; exclude from free-returns promos.
- **Lapsed one-timers:** win-back with new-season bestsellers in their section.
""")
