# Fashion Demand Forecasting & Personalisation

Three data science products for a fashion retailer, built on the marts of the companion **[fashion-retail-data-platform](../fashion-retail-data-platform)** (Snowflake + dbt + Airflow):

1. **Weekly demand forecasting.** A LightGBM model forecasts units per article for next week, so buyers know what to reorder and what to mark down.
2. **Next-week recommendations.** "What will this customer buy?", scored with MAP@12, the metric of the H&M Kaggle competition.
3. **Customer segmentation.** K-Means behavioural segments, each with a recommended CRM action.

Everything is served in a **Streamlit** app, tracked in **MLflow**, and explained with **SHAP**.

**In the live app anyone can:**
- **Plan next week:** pick a product, set price, promotion, sale and Black Friday, and get a forecast plus a suggested order quantity.
- **Find your style:** pick a few items you like and get 12 recommendations, each with the reason it was picked.
- Explore next-week picks for existing customers, forecast accuracy and customer segments.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-9ACD32) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![SHAP](https://img.shields.io/badge/SHAP-FF0D57) ![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Snowflake](https://img.shields.io/badge/Snowflake-29B5E8?logo=snowflake&logoColor=white)

**▶ Live app:** https://fashion-demand-studio.streamlit.app · **🔗 Project page:** https://fashion-demand-forecasting.vercel.app

![app](docs/app_forecast_tab.png)

## Results

### 1. Demand forecasting: 13-week Q4 holdout (Black Friday + Christmas)

| Model | WAPE article-week | WAPE product-group-week | Bias |
|---|---|---|---|
| Same week last year | 81.9% | 48.6% | +48.6% |
| 4-week moving average | 44.1% | 16.5% | −4.4% |
| **LightGBM (Tweedie)** | **36.5%** | **8.9%** | **−4.8%** |

- **17% lower error** than the best baseline at article level, and **46% lower** at product-group level, which is the level buying teams plan at.
- It catches the Black Friday peak that the moving average misses by a week (see `reports/figures/forecast_vs_actual.png`).
- The best group is Outerwear (29% WAPE, −2% bias). The hardest is Swimwear (45%), which is low-volume and out of season in Q4.
- WAPE (weighted absolute % error) is used because zero-sales weeks make MAPE meaningless. Bias is reported separately because over-forecasting costs markdowns and under-forecasting costs lost sales.

![forecast](reports/figures/forecast_vs_actual.png)

**What drives demand (SHAP):** recent run-rate (4/8/13-week means) dominates, followed by planned discount share (promotions lift demand strongly) and article age (demand decays after launch).

### 2. Recommendations: MAP@12, rolling evaluation over the last 4 weeks

| Strategy | MAP@12 |
|---|---|
| Item-to-item collaborative filtering | 0.0370 |
| Repurchase (recency-weighted) | 0.0562 |
| Popularity (last week's bestsellers) | 0.0581 |
| **Hybrid** (repurchase + item-CF + favourite-group popularity + global popularity) | **0.0680** |

The hybrid scores **1.17× the popularity baseline**. Popularity is notoriously hard to beat in fashion, which is why it is the baseline. Returned items are excluded from the training signal, since a return is negative feedback.

### 3. Customer segments: K-Means (k=4, chosen by silhouette)

| Segment | Customers | Share of revenue | Median recency | Median orders | Return rate | Action |
|---|---|---|---|---|---|---|
| VIP regulars | 5,358 | 88% | 10 days | 21 | 17% | Early access to drops, no blanket discounts |
| Steady mid-value | 6,178 | 9% | 91 days | 4 | 0% | Cross-sell their favourite categories |
| Serial returners | 3,460 | 3% | 89 days | 4 | 33% | Size guidance; exclude from free-returns promos |
| Lapsed one-timers | 2,409 | 1% | 356 days | 1 | 0% | Win-back with new-season bestsellers |

## Method

**Features (no leakage):** lags at 1, 2, 3, 4, 8, 13 and 52 weeks; rolling means and volatility; trend; cumulative sales; weeks since launch; product-group momentum; store-level seasonality from last year (anticipates peaks); opening stock and stockouts; calendar terms. Planned commercial levers that a retailer knows in advance are also included: list price, planned discount share, and sale-period and Black Friday flags. `tests/test_features.py` asserts that every lag uses only past weeks and never crosses articles.

**Model:** LightGBM with a Tweedie objective (suited to zero-inflated count demand). It uses early stopping on the 8 weeks before the holdout, then refits on all pre-holdout data. The holdout is the hardest quarter of the year.

**Tracking:** each run logs parameters, metrics, plots and the model to MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

**Data contract:** reads `mart_article_weekly_demand`, `fct_sales`, `mart_customer_rfm` and `dim_articles` from the platform. That mart includes zero-sales weeks and complete weeks only, both essential for forecasting.

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py                 # train + evaluate all three (~2 min), writes reports/
streamlit run app/streamlit_app.py     # http://localhost:8501
pytest -q                              # feature-leakage, metric and app smoke tests
```

Data sources (set `FASHION_DATA_SOURCE`):
- `parquet` (default): the bundled snapshot in `data/`
- `duckdb`: the platform's local warehouse (`FASHION_DUCKDB_PATH`)
- `snowflake`: `FASHION_RETAIL.MARTS` (`SNOWFLAKE_*` env vars)

Refresh the snapshot from the warehouse with `python -m fashion_ml.data duckdb` (run from `src/`).

## Layout
```
src/fashion_ml/
  data.py        parquet / DuckDB / Snowflake loaders
  features.py    leakage-safe feature engineering
  forecast.py    LightGBM vs baselines, SHAP, MLflow
  recommend.py   popularity / repurchase / item-CF / hybrid + MAP@12
  segment.py     K-Means segmentation + profiles
  metrics.py     WAPE, bias, MAP@k
app/streamlit_app.py
tests/
reports/         metrics JSON, predictions, figures
```

> The data is synthetic but realistic, generated in H&M format by the platform repo, with seasonality, launches and lifecycle, promotions, customer taste and returns. The same code runs on the real H&M Kaggle data once it is loaded into the platform.

---
Built by **Manasi Rawas** · [LinkedIn](https://linkedin.com/in/manasi-rawas-analytics) · [GitHub](https://github.com/ManasiRawas)
