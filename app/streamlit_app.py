"""
Fashion Demand & Personalisation Studio

    streamlit run app/streamlit_app.py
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
from fashion_ml.planner import NextWeekPlanner, style_recommendations  # noqa: E402
from fashion_ml.recommend import Recommender  # noqa: E402

REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
GH = "https://github.com/ManasiRawas/fashion-demand-forecasting"

st.set_page_config(page_title="Fashion Demand & Personalisation Studio", page_icon="👗", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:2rem}
.hero{background:linear-gradient(120deg,#3b1d2e,#7a2e4a 55%,#c2185b);color:#fff;padding:26px 30px;border-radius:16px;margin-bottom:18px}
.hero h1{color:#fff;font-size:2.1rem;margin:0 0 6px}.hero p{margin:0;opacity:.92;font-size:1.02rem}
.card{border:1px solid #eee;border-radius:12px;padding:12px 14px;margin-bottom:10px;background:#fff}
.card b{color:#7a2e4a}.muted{color:#777;font-size:.85rem}
</style>
<div class="hero"><h1>👗 Fashion Demand &amp; Personalisation Studio</h1>
<p>Plan next week's stock with a machine-learning forecast, get outfit recommendations from items you like,
and see who your customers are. Built on an H&amp;M-style dataset of 400k purchases.</p></div>
""", unsafe_allow_html=True)


# ---------------- cached resources ----------------
@st.cache_data(show_spinner=False)
def articles() -> pd.DataFrame:
    a = load("articles").set_index("article_id")
    a["label"] = a["product_name"] + " · " + a["product_group_name"] + " · £" + a["current_list_price"].round(2).astype(str)
    return a


@st.cache_resource(show_spinner="Loading the forecasting model…")
def planner() -> NextWeekPlanner:
    return NextWeekPlanner(load("weekly_demand"))


@st.cache_resource(show_spinner="Learning shopping patterns from 400k purchases…")
def recommender():
    tx = load("transactions")
    tx["purchase_date"] = pd.to_datetime(tx["purchase_date"])
    rec = Recommender().fit(tx, tx["purchase_date"].max() + pd.Timedelta(days=1))
    rec.article_attrs = articles()[["index_name", "colour"]]
    return rec, tx


@st.cache_data(show_spinner=False)
def holdout() -> pd.DataFrame:
    return pd.read_parquet(REPORTS / "holdout_predictions.parquet")


A = articles()
tabs = st.tabs(["🧮 Plan next week", "✨ Find your style", "🛍️ Customer picks", "📈 Forecast accuracy", "👥 Segments", "🧠 How it works"])

# ---------------- 1. what-if planner ----------------
with tabs[0]:
    st.subheader("How many will we sell next week, and how many should we order?")
    st.caption("Pick a product and set the commercial levers. The LightGBM model re-forecasts instantly.")
    P = planner()
    c1, c2 = st.columns([1, 2])
    with c1:
        groups = sorted(A["product_group_name"].unique())
        g = st.selectbox("Product group", groups, index=groups.index("Outerwear") if "Outerwear" in groups else 0)
        active = A.loc[A.index.isin(P.articles()) & (A["product_group_name"] == g)]
        sales = P.history[P.history["week_start"] == P.last_week].set_index("article_id")["roll_mean_4"]
        active = active.assign(r=sales.reindex(active.index).fillna(0)).sort_values("r", ascending=False)
        art = st.selectbox("Product (best sellers first)", active.index, format_func=lambda a: A.loc[a, "label"])
        base = P.baseline(art)
        price = st.slider("List price (£)", 5.0, 200.0, float(round(base["list_price"], 2)), 0.5)
        disc = st.slider("Share of units sold on promotion", 0, 100, int(round(base["discount"] * 100)), 5,
                         help="0% = full price all week, 100% = everything on promotion") / 100
        sale = st.toggle("Seasonal sale running", value=False)
        bf = st.toggle("Black Friday week", value=False)
        cover = st.slider("Weeks of stock to cover", 1, 8, 3)
    with c2:
        f_base = P.predict(art, base["list_price"], base["discount"], False, False)
        f = P.predict(art, price, disc, sale, bf)
        order = P.order_quantity(f, base["stock"], weeks_cover=cover)
        m1, m2, m3, m4 = st.columns(4)
        delta = f - f_base
        m1.metric(f"Forecast w/c {P.next_week:%d %b} (units)", f"{f:,.0f}",
                  f"{delta:+,.0f} vs current plan" if abs(delta) >= 0.5 else None)
        m2.metric("Last 4 weeks avg (units)", f"{base['last_4w_avg']:,.0f}")
        m3.metric("Stock on hand (units)", f"{base['stock']:,.0f}")
        m4.metric("Suggested order (units)", f"{order:,}", help=f"{cover} weeks of forecast + 20% safety stock − stock on hand")
        h = P.history_for(art).set_index("week_start").rename(columns={"units_sold": "Actual units"})
        chart = h.copy()
        chart["Forecast"] = float("nan")
        chart.loc[chart.index[-1], "Forecast"] = chart["Actual units"].iloc[-1]   # join the lines
        chart.loc[P.next_week] = [float("nan"), f]
        st.line_chart(chart, color=["#c2185b", "#3b1d2e"])
        weeks_left = base["stock"] / f if f > 0 else float("inf")
        if weeks_left < 1:
            st.error(f"⚠️ Stock runs out within a week at this forecast. Order now ({order:,} units).")
        elif order == 0:
            st.success(f"✅ Enough stock for about {weeks_left:.1f} weeks. No order needed.")
        else:
            st.info(f"📦 Stock covers about {weeks_left:.1f} weeks. Order {order:,} units to cover {cover} weeks.")

# ---------------- 2. cold-start style recommender ----------------
with tabs[1]:
    st.subheader("Pick a few items you like and get your personal edit")
    st.caption("No account needed. Recommendations come from what other shoppers with similar taste bought together.")
    R, TX = recommender()
    sellers = TX["article_id"].value_counts()
    pool = A.loc[A.index.isin(sellers.head(400).index)]
    c1, c2, c3 = st.columns(3)
    fg = c1.multiselect("Filter: product group", sorted(pool["product_group_name"].unique()))
    fs = c2.multiselect("Filter: section", sorted(pool["index_name"].unique()))
    fc = c3.multiselect("Filter: colour", sorted(pool["colour"].unique()))
    mask = pd.Series(True, index=pool.index)
    for col, chosen in [("product_group_name", fg), ("index_name", fs), ("colour", fc)]:
        if chosen:
            mask &= pool[col].isin(chosen)
    view = pool[mask]
    liked = st.multiselect("Items you like (pick 1–5)", view.index, max_selections=5, format_func=lambda a: A.loc[a, "label"],
                           placeholder="Start typing, e.g. Black Dress")
    if not liked:
        st.info("👆 Choose at least one item to see your recommendations.")
    else:
        recs = style_recommendations(R, liked)
        st.markdown(f"**Your edit: {len(recs)} picks**")
        cols = st.columns(3)
        for i, r in enumerate(recs.itertuples()):
            a = A.loc[r.article_id] if r.article_id in A.index else None
            if a is None:
                continue
            why = f"because you liked <i>{A.loc[r.because_you_liked, 'product_name']}</i>" if r.because_you_liked in A.index else "popular in your favourite categories"
            cols[i % 3].markdown(
                f'<div class="card"><b>{a.product_name}</b><br>{a.product_group_name} · {a.index_name} · {a.colour}'
                f'<br>£{a.current_list_price:.2f}<br><span class="muted">{why}</span></div>', unsafe_allow_html=True)

# ---------------- 3. existing-customer recommendations ----------------
with tabs[2]:
    st.subheader("Next-week picks for an existing customer")
    rm = json.loads((REPORTS / "recommendation_metrics.json").read_text())
    cols = st.columns(4)
    for col, s, lab in zip(cols, ["popularity", "repurchase", "item_cf", "hybrid"],
                           ["Bestsellers", "Buy again", "Similar items", "Hybrid (used here)"]):
        col.metric(f"MAP@12 · {lab}", f"{rm[f'map@12_{s}']:.4f}")
    st.caption(f"Scored on the last {len(rm['folds'])} weeks of real purchases. The hybrid is {rm['hybrid_lift_vs_popularity']}× the bestseller baseline.")
    R, TX = recommender()
    top = TX["customer_id"].value_counts().head(200).index.tolist()
    cust = st.selectbox("Customer (top 200 by purchases)", top, format_func=lambda c: "Customer " + c[:8])
    l, r = st.columns(2)
    hist = TX[TX["customer_id"] == cust].sort_values("purchase_date", ascending=False).head(12)
    l.markdown("**Recent purchases**")
    l.dataframe(hist.merge(A[["product_name"]], left_on="article_id", right_index=True, how="left")[
        ["purchase_date", "product_name", "product_group_name", "sale_amount"]], hide_index=True, width="stretch")
    r.markdown("**Recommended for next week**")
    r.dataframe(A.reindex(R.recommend(cust, "hybrid"))[["product_name", "product_group_name", "colour", "current_list_price"]]
                .reset_index(drop=True), hide_index=True, width="stretch")

# ---------------- 4. accuracy ----------------
with tabs[3]:
    m = json.loads((REPORTS / "forecast_metrics.json").read_text())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Error (WAPE), article-week", f"{m['lightgbm']['wape_article_week']:.1%}",
              f"{-m['improvement_vs_best_baseline_pct']:.1f}% vs best baseline", delta_color="inverse")
    c2.metric("Error (WAPE), product-group-week", f"{m['lightgbm']['wape_group_week']:.1%}",
              f"{m['lightgbm']['wape_group_week'] - m['moving_average_4w']['wape_group_week']:+.1%} vs 4-week average", delta_color="inverse")
    c3.metric("Bias", f"{m['lightgbm']['bias']:+.1%}")
    c4.metric("Test period", f"{m['holdout']['weeks']} weeks", f"{m['holdout']['from']} → {m['holdout']['to']}", delta_color="off")
    h = holdout()
    g = st.selectbox("Product group ", ["All"] + sorted(h["product_group_name"].astype(str).unique()))
    sub = h if g == "All" else h[h["product_group_name"].astype(str) == g]
    w = sub.groupby("week_start")[["units_sold", "forecast", "baseline_ma4"]].sum()
    w.columns = ["Actual", "LightGBM forecast", "4-week moving average"]
    st.line_chart(w, color=["#3b1d2e", "#c2185b", "#f0a8c0"])
    st.dataframe(pd.read_csv(REPORTS / "forecast_by_group.csv").style.format({"wape": "{:.1%}", "bias": "{:+.1%}", "units": "{:,.0f}"}),
                 hide_index=True, width="stretch")

# ---------------- 5. segments ----------------
with tabs[4]:
    prof = pd.read_csv(REPORTS / "segment_profiles.csv")
    st.dataframe(prof[["segment", "customers", "share_of_revenue", "recency_days", "frequency", "monetary", "avg_basket_value", "return_rate"]]
                 .style.format({"share_of_revenue": "{:.0%}", "monetary": "£{:,.0f}", "avg_basket_value": "£{:,.0f}", "return_rate": "{:.0%}"}),
                 hide_index=True, width="stretch")
    c1, c2 = st.columns([3, 2])
    c1.image(str(FIG / "segments_pca.png"))
    c2.markdown("""**What to do with each segment**
- **VIP regulars:** early access to drops, no blanket discounts.
- **Steady mid-value:** cross-sell their favourite categories.
- **Serial returners:** size guidance; exclude from free-returns promos.
- **Lapsed one-timers:** win-back with new-season bestsellers.""")

# ---------------- 6. how it works ----------------
with tabs[5]:
    c1, c2 = st.columns(2)
    c1.image(str(FIG / "shap_summary.png"), caption="SHAP: what drives the forecast")
    c2.image(str(FIG / "feature_importance.png"), caption="Feature importance (gain)")
    st.markdown(f"""
**Pipeline:** Airflow → Snowflake → dbt marts → LightGBM (Tweedie) forecast · item-to-item collaborative filtering · K-Means segments.
Features use only past weeks (unit-tested for leakage), plus the levers a merchandiser plans in advance (price, promotions, sale weeks).

[Code on GitHub]({GH}) · [Data platform that feeds this app](https://fashion-retail-data-platform.vercel.app) · Built by **Manasi Rawas** · [LinkedIn](https://linkedin.com/in/manasi-rawas-analytics)

<span class="muted">Data is synthetic but realistic (H&amp;M Kaggle format, with seasonality, launches, promotions, customer taste and returns).</span>
""", unsafe_allow_html=True)
