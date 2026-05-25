# Supply Chain Demand Forecasting & Inventory Optimisation
### Prophet · SARIMA · SQL · Streamlit · Olist Dataset

> Forecasting weekly product category demand, identifying delivery bottlenecks, and calculating optimal inventory reorder points — deployed as an interactive Streamlit app.

[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)](https://python.org)
[![SQL](https://img.shields.io/badge/SQL-SQLite-orange?style=flat-square)](https://sqlite.org)
[![Prophet](https://img.shields.io/badge/Forecasting-Prophet%20%7C%20SARIMA-green?style=flat-square)](https://facebook.github.io/prophet/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-red?style=flat-square)](https://streamlit.io)
[![Data](https://img.shields.io/badge/Data-Olist%20Brazilian%20E--commerce-blue?style=flat-square)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
[![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)](LICENSE)

---

## Contents

- [Project overview](#project-overview)
- [Live app](#live-app)
- [Key findings](#key-findings)
- [Dataset](#dataset)
- [Project structure](#project-structure)
- [How to reproduce](#how-to-reproduce)
- [Methodology](#methodology)
- [Recommendations](#recommendations)
- [Contact](#contact)

---

## Project overview

This project analyses 108,652 delivered orders from the Brazilian Olist e-commerce platform to answer three supply chain business questions:

| # | Business question | Analytical approach |
|---|---|---|
| 1 | Which product categories show forecastable demand patterns? | Prophet and SARIMA time series forecasting |
| 2 | Where are the delivery bottlenecks in the supply chain? | Late delivery rate analysis by state and category |
| 3 | What are the optimal reorder points for high-volume categories? | Safety stock calculation using forecast + lead times |

---

## Live app

> **Streamlit app:** [https://supply-chain-forecasting-865ggcdsvuhytj5f266jjw.streamlit.app/]

The interactive app has three pages:

| Page | Content |
|---|---|
| 📈 Demand forecast | Category selector, 12-week Prophet forecast with 95% CI, weekly demand comparison |
| 🚚 Delivery bottlenecks | Late rate by seller state, delay distribution, review score impact scatter |
| 📦 Inventory recommendations | Reorder point table, safety stock chart, model performance metrics |

**App screenshots:**

![Demand forecast page](outputs/app_page1.png)
![Delivery bottlenecks page](outputs/app_page2.png)
![Inventory recommendations page](outputs/app_page3.png)

---

## Key findings

**1. MA state has a 24% late delivery rate — 3× the national average**
Maranhão (MA) significantly outperforms all other seller states in late deliveries. The national late rate of 7.9% is driven disproportionately by a small number of high-risk origin states. Targeted carrier SLA enforcement in MA, RN, and SP would reduce the overall late rate by an estimated 2–3 percentage points.

**2. Late deliveries reduce review scores by 1.66 points on a 5-point scale**
On-time deliveries average 4.21/5 stars; late deliveries average 2.55/5. This 39% drop in satisfaction score has direct implications for repeat purchase rates and marketplace ranking — making on-time delivery a revenue-critical metric, not just a logistics KPI.

**3. Bed bath table demand peaked 356 orders/week in late 2017**
The November 2017 demand spike (visible in all top categories) corresponds to the Brazilian Black Friday period. All top 5 categories show a consistent upward trend from 2016 to mid-2018, indicating a growing platform rather than seasonal fluctuation.

**4. Health beauty requires the largest safety stock buffer (431 units)**
With the highest average weekly demand (196.5 orders) and a 1.7-week lead time, health beauty has the largest absolute inventory buffer requirement. Stockouts in this category carry the highest revenue risk.

**5. Prophet outperforms SARIMA on stable categories**
Prophet achieves RMSE of 35.0 orders/week on computers accessories vs SARIMA's 40.3 on sports leisure — the best head-to-head comparison. On erratic categories (furniture decor), neither model performs well, suggesting external promotional data would significantly improve accuracy.

---

## Dataset

**Brazilian E-commerce Public Dataset by Olist**
- Source: [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- Coverage: September 2016 – August 2018
- Size: 99,441 orders · 9 relational tables
- Access: Free, no signup required

**Tables used:**

| Table | Purpose |
|---|---|
| `olist_orders_dataset.csv` | Order timestamps, status, delivery dates — anchor table |
| `olist_order_items_dataset.csv` | Product-level line items, prices, freight values |
| `olist_products_dataset.csv` | Product metadata and category codes |
| `olist_sellers_dataset.csv` | Seller location by state |
| `olist_customers_dataset.csv` | Customer location by state |
| `olist_order_reviews_dataset.csv` | Review scores per order |
| `olist_order_payments_dataset.csv` | Payment values per order |
| `olist_geolocation_dataset.csv` | Lat/long by zip code |
| `product_category_name_translation.csv` | Portuguese → English category names |

---

## Project structure

```
supply-chain-forecasting/
│
├── README.md
├── requirements.txt
│
├── supply_chain_analysis.py    ← full analysis pipeline
├── streamlit_app.py            ← interactive Streamlit app
│
├── forecasts/                  ← Prophet forecast CSVs per category
│   ├── bed_bath_table_forecast.csv
│   ├── health_beauty_forecast.csv
│   ├── sports_leisure_forecast.csv
│   ├── computers_accessories_forecast.csv
│   └── furniture_decor_forecast.csv
│
├── outputs/
│   ├── delivery_analysis.png
│   ├── decomposition.png
│   ├── forecast_comparison.png
│   ├── model_metrics.csv
│   ├── inventory_recommendations.csv
│   ├── app_page1.png
│   ├── app_page2.png
│   └── app_page3.png
│
└── data/
    └── .gitkeep               ← raw CSVs not committed
```

> Raw Olist CSV files are excluded from version control. Download from Kaggle and place in `data/`.

---

## How to reproduce

### 1. Clone the repository

```bash
git clone https://github.com/chandraditya-enishetty/supply-chain-forecasting.git
cd supply-chain-forecasting
```

### 2. Download the dataset

Go to [kaggle.com/datasets/olistbr/brazilian-ecommerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) → Download → extract all 9 CSV files into the `data/` folder.

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Prophet requires additional setup on Windows:
```bash
pip install pystan prophet
```

### 4. Run the analysis pipeline

```bash
python supply_chain_analysis.py
```

Runtime: approximately 3–5 minutes. Produces all CSVs, plots, and forecast files.

### 5. Run the Streamlit app

```bash
streamlit run streamlit_app.py
```

Opens at `localhost:8501`. Three interactive pages.

---

## Methodology

### Data preparation

- Joined 9 CSV tables into a master analytical table using SQLite and multi-table JOIN queries
- Filtered to delivered orders only with non-null delivery dates
- Calculated actual vs estimated delivery time per order
- Engineered: delivery delay days, late flag, week/month/year features, revenue per order
- Clean dataset: **108,652 delivered orders · 73 product categories · 22 seller states**

### Time series forecasting

**Weekly aggregation:** Order counts aggregated to weekly frequency per category. Missing weeks zero-filled to create a continuous series.

**Models compared:**

| Model | Approach | Best RMSE |
|---|---|---|
| Prophet | Additive decomposition, automatic changepoints, yearly seasonality | 35.0 orders/wk (computers accessories) |
| SARIMA (1,1,1)(1,1,1,4) | Classical statistical model, seasonal period = 4 weeks | 40.3 orders/wk (sports leisure) |

**Evaluation:** 5-category 8-week holdout test set. RMSE used as primary metric (MAPE is unreliable on this dataset due to near-zero values in the 2016 ramp-up period).

**Forecast horizon:** 12 weeks ahead with 95% confidence intervals.

### Inventory calculation

```
Safety stock  = Z × σ(lead time weeks) × avg weekly demand
Reorder point = avg lead time × avg weekly demand + safety stock
Service level = 95%  →  Z = 1.65
```

Lead times derived from actual delivery data per category. Demand from Prophet 4-week forward forecast.

**Inventory recommendations:**

| Category | Avg weekly demand | Lead time (wks) | Safety stock | Reorder point |
|---|---|---|---|---|
| bed_bath_table | 163 | 1.8 | 350 | 648 |
| health_beauty | 196.5 | 1.7 | 431 | 767 |
| sports_leisure | 122.5 | 1.7 | 261 | 474 |
| computers_accessories | 80.2 | 1.9 | 177 | 329 |
| furniture_decor | 90.5 | 1.8 | 208 | 375 |

---

## Recommendations

**1. Prioritise carrier SLA enforcement in MA, RN, and SP**
These three states account for a disproportionate share of late deliveries. Mandatory SLA agreements with regional carriers, combined with real-time delay alerting, would directly reduce the platform's 7.9% late rate and recover review score points worth an estimated 0.3–0.5 stars platform-wide.

**2. Trigger pre-emptive inventory builds 8 weeks before peak demand**
The November demand spike is consistent and predictable. Health beauty and bed bath table should begin stock builds by early October, the Prophet forecast provides category-specific weekly targets to guide purchasing decisions.

**3. Implement automated reorder triggers for top 5 categories**
When stock drops below the reorder point in any of the five modelled categories, an automatic purchase order for the recommended order quantity should be triggered. This removes manual monitoring and eliminates the most common cause of stockouts, delayed human response to declining inventory.

---

## Requirements

```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
plotly>=5.0
statsmodels>=0.14
prophet>=1.1
scikit-learn>=1.3
streamlit>=1.30
openpyxl>=3.1
```

---

## Contact

**Chandraditya Enishetty**
[LinkedIn](https://www.linkedin.com/in/chandraditya-enishetty) · [GitHub](https://github.com/chandraditya-enishetty)

---

*Built as a portfolio project demonstrating end-to-end supply chain analytics: multi-table SQL joins, time series decomposition, Prophet and SARIMA demand forecasting, inventory optimisation, and interactive Streamlit app deployment.*
