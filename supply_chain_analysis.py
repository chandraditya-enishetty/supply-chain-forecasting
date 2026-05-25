import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
import os
import warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

PALETTE = {
    "teal"  : "#1D9E75",
    "purple": "#534AB7",
    "amber" : "#BA7517",
    "coral" : "#D85A30",
    "grey"  : "#B4B2A9",
}

os.makedirs("forecasts", exist_ok=True)

print("=" * 60)
print("Supply Chain Demand Forecasting — Olist Dataset")
print("=" * 60)


# ── 1. LOADING ALL 9 CSV FILES ───────────────────────────────────────────────────

DATA_DIR = "data"

print("\nLoading CSV files...")
orders      = pd.read_csv(f"{DATA_DIR}/olist_orders_dataset.csv", parse_dates=[
    "order_purchase_timestamp", "order_approved_at",
    "order_delivered_carrier_date", "order_delivered_customer_date",
    "order_estimated_delivery_date",
])
order_items = pd.read_csv(f"{DATA_DIR}/olist_order_items_dataset.csv")
products    = pd.read_csv(f"{DATA_DIR}/olist_products_dataset.csv")
sellers     = pd.read_csv(f"{DATA_DIR}/olist_sellers_dataset.csv")
customers   = pd.read_csv(f"{DATA_DIR}/olist_customers_dataset.csv")
reviews     = pd.read_csv(f"{DATA_DIR}/olist_order_reviews_dataset.csv")
payments    = pd.read_csv(f"{DATA_DIR}/olist_order_payments_dataset.csv")
geo         = pd.read_csv(f"{DATA_DIR}/olist_geolocation_dataset.csv")
cat_trans   = pd.read_csv(f"{DATA_DIR}/product_category_name_translation.csv")

print(f"  Orders       : {len(orders):,}")
print(f"  Order items  : {len(order_items):,}")
print(f"  Products     : {len(products):,}")
print(f"  Sellers      : {len(sellers):,}")
print(f"  Customers    : {len(customers):,}")
print(f"  Reviews      : {len(reviews):,}")


# ── 2. SQL JOINS — BUILD MASTER ANALYTICAL TABLE ──────────────────────────────

print("\n── SQL joins ────────────────────────────────────────────────")

conn = sqlite3.connect(":memory:")
orders.to_sql("orders",      conn, index=False, if_exists="replace")
order_items.to_sql("items",  conn, index=False, if_exists="replace")
products.to_sql("products",  conn, index=False, if_exists="replace")
sellers.to_sql("sellers",    conn, index=False, if_exists="replace")
customers.to_sql("customers",conn, index=False, if_exists="replace")
reviews.to_sql("reviews",    conn, index=False, if_exists="replace")
payments.to_sql("payments",  conn, index=False, if_exists="replace")
cat_trans.to_sql("cat_trans",conn, index=False, if_exists="replace")

MASTER_QUERY = """
WITH order_base AS (
    SELECT
        o.order_id,
        o.customer_id,
        o.order_status,
        o.order_purchase_timestamp,
        o.order_delivered_customer_date,
        o.order_estimated_delivery_date,
        DATE(o.order_purchase_timestamp)        AS order_date,
        STRFTIME('%Y', o.order_purchase_timestamp) AS year,
        STRFTIME('%m', o.order_purchase_timestamp) AS month,
        STRFTIME('%W', o.order_purchase_timestamp) AS week_num,
        JULIANDAY(o.order_delivered_customer_date)
            - JULIANDAY(o.order_purchase_timestamp) AS actual_delivery_days,
        JULIANDAY(o.order_estimated_delivery_date)
            - JULIANDAY(o.order_purchase_timestamp) AS estimated_delivery_days,
        JULIANDAY(o.order_delivered_customer_date)
            - JULIANDAY(o.order_estimated_delivery_date) AS delivery_delay_days
    FROM orders o
    WHERE o.order_status = 'delivered'
      AND o.order_delivered_customer_date IS NOT NULL
),
item_base AS (
    SELECT
        i.order_id,
        i.product_id,
        i.seller_id,
        i.price,
        i.freight_value,
        i.price + i.freight_value AS total_value,
        p.product_category_name,
        COALESCE(ct.product_category_name_english, p.product_category_name)
            AS category_english,
        s.seller_state
    FROM items i
    LEFT JOIN products  p  ON i.product_id = p.product_id
    LEFT JOIN sellers   s  ON i.seller_id  = s.seller_id
    LEFT JOIN cat_trans ct ON p.product_category_name = ct.product_category_name
),
review_base AS (
    SELECT order_id, AVG(review_score) AS avg_review_score
    FROM reviews
    GROUP BY order_id
),
payment_base AS (
    SELECT order_id, SUM(payment_value) AS total_payment
    FROM payments
    GROUP BY order_id
),
customer_base AS (
    SELECT customer_id, customer_state
    FROM customers
)

SELECT
    ob.order_id,
    ob.order_date,
    ob.year,
    ob.month,
    ob.week_num,
    ob.actual_delivery_days,
    ob.estimated_delivery_days,
    ob.delivery_delay_days,
    CASE WHEN ob.delivery_delay_days > 0 THEN 1 ELSE 0 END AS is_late,
    ib.product_id,
    ib.seller_id,
    ib.category_english           AS category,
    ib.seller_state,
    cb.customer_state,
    ib.price,
    ib.freight_value,
    ib.total_value,
    pb.total_payment,
    rb.avg_review_score
FROM order_base ob
JOIN item_base      ib ON ob.order_id = ib.order_id
LEFT JOIN review_base  rb ON ob.order_id = rb.order_id
LEFT JOIN payment_base pb ON ob.order_id = pb.order_id
LEFT JOIN customer_base cb ON ob.customer_id = cb.customer_id
WHERE ib.category_english IS NOT NULL
"""

master = pd.read_sql(MASTER_QUERY, conn)
master["order_date"] = pd.to_datetime(master["order_date"])
conn.close()

print(f"Master table rows    : {len(master):,}")
print(f"Date range           : {master['order_date'].min().date()} → {master['order_date'].max().date()}")
print(f"Product categories   : {master['category'].nunique()}")
print(f"Seller states        : {master['seller_state'].nunique()}")
print(f"Late delivery rate   : {master['is_late'].mean():.1%}")

master.to_csv("master_orders.csv", index=False)
print("Saved: master_orders.csv")


# ── 3. DELIVERY BOTTLENECK ANALYSIS ──────────────────────────────────────────

print("\n── Delivery bottleneck analysis ────────────────────────────")

# Late delivery rate by seller state
late_by_state = (
    master.groupby("seller_state")
    .agg(
        total_orders   = ("order_id", "nunique"),
        late_orders    = ("is_late",  "sum"),
        avg_delay_days = ("delivery_delay_days", "mean"),
        avg_review     = ("avg_review_score",    "mean"),
    )
    .reset_index()
)
late_by_state["late_rate_pct"] = (
    late_by_state["late_orders"] / late_by_state["total_orders"] * 100
).round(1)
late_by_state = late_by_state[late_by_state["total_orders"] >= 50]

# Late delivery rate by category
late_by_cat = (
    master.groupby("category")
    .agg(
        total_orders   = ("order_id", "nunique"),
        late_orders    = ("is_late",  "sum"),
        avg_delay      = ("delivery_delay_days", "mean"),
        avg_review     = ("avg_review_score",    "mean"),
    )
    .reset_index()
)
late_by_cat["late_rate_pct"] = (
    late_by_cat["late_orders"] / late_by_cat["total_orders"] * 100
).round(1)
late_by_cat = late_by_cat[late_by_cat["total_orders"] >= 100].sort_values(
    "late_rate_pct", ascending=False
)

print(f"Overall late rate    : {master['is_late'].mean():.1%}")
print(f"Avg delivery days    : {master['actual_delivery_days'].mean():.1f}")
print(f"Avg delay (late only): {master[master['is_late']==1]['delivery_delay_days'].mean():.1f} days")
print(f"\nTop 5 categories by late rate:")
print(late_by_cat[["category","late_rate_pct","avg_review"]].head().to_string(index=False))


# Delivery analysis plots
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Supply Chain Delivery Bottleneck Analysis", fontsize=14, fontweight="bold")

# Plot 1 — Delivery delay distribution
ax = axes[0, 0]
delay_data = master["delivery_delay_days"].clip(-10, 30)
ax.hist(delay_data[delay_data < 0], bins=20,
        color=PALETTE["teal"],  alpha=0.7, label="Early")
ax.hist(delay_data[delay_data >= 0], bins=20,
        color=PALETTE["coral"], alpha=0.7, label="Late")
ax.axvline(0, color="black", linestyle="--", lw=1)
ax.set_title("Delivery delay distribution\n(negative = early, positive = late)",
             fontsize=11)
ax.set_xlabel("Days vs estimated delivery")
ax.set_ylabel("Order count")
ax.legend()

# Plot 2 — Late rate by seller state (top 10)
ax = axes[0, 1]
top_states = late_by_state.sort_values("late_rate_pct", ascending=False).head(10)
ax.barh(top_states["seller_state"][::-1],
        top_states["late_rate_pct"][::-1],
        color=PALETTE["coral"], edgecolor="white")
ax.set_title("Late delivery rate by seller state\n(top 10 worst performers)", fontsize=11)
ax.set_xlabel("Late delivery rate (%)")

# Plot 3 — Delay vs review score scatter
ax = axes[1, 0]
sample = master.sample(n=min(3000, len(master)), random_state=42)
ax.scatter(sample["delivery_delay_days"], sample["avg_review_score"],
           alpha=0.3, color=PALETTE["purple"], s=10)
ax.axvline(0, color=PALETTE["coral"], linestyle="--", lw=1)
ax.set_xlabel("Delivery delay (days)")
ax.set_ylabel("Review score")
ax.set_title("Delivery delay vs customer review score\nlate deliveries drive lower ratings",
             fontsize=11)

# Plot 4 — Top 10 categories by late rate
ax = axes[1, 1]
top_cats = late_by_cat.head(10)
ax.barh(top_cats["category"][::-1],
        top_cats["late_rate_pct"][::-1],
        color=PALETTE["amber"], edgecolor="white")
ax.set_title("Late delivery rate by product category\n(top 10, min 100 orders)",
             fontsize=11)
ax.set_xlabel("Late delivery rate (%)")

plt.tight_layout()
plt.savefig("delivery_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: delivery_analysis.png")


# ── 4. TIME SERIES PREPARATION ────────────────────────────────────────────────

print("\n── Time series preparation ─────────────────────────────────")

# Get top 5 categories by total order volume
top_categories = (
    master.groupby("category")["order_id"]
    .nunique()
    .sort_values(ascending=False)
    .head(5)
    .index.tolist()
)
print(f"Top 5 categories for forecasting: {top_categories}")

# Aggregate to weekly demand per category
weekly = (
    master[master["category"].isin(top_categories)]
    .groupby(["category", pd.Grouper(key="order_date", freq="W")])
    ["order_id"]
    .nunique()
    .reset_index()
    .rename(columns={"order_date": "week", "order_id": "orders"})
)

# Zero-fill missing weeks
all_weeks = pd.date_range(
    start=weekly["week"].min(),
    end=weekly["week"].max(),
    freq="W"
)
weekly_full = []
for cat in top_categories:
    cat_df = weekly[weekly["category"] == cat].set_index("week")
    cat_df = cat_df.reindex(all_weeks, fill_value=0).reset_index()
    cat_df = cat_df[["index", "orders"]].rename(columns={"index": "week"})
    cat_df["category"] = cat
    weekly_full.append(cat_df)

weekly_df = pd.concat(weekly_full, ignore_index=True)
weekly_df.to_csv("weekly_demand.csv", index=False)
print(f"Weekly demand rows   : {len(weekly_df):,}")
print("Saved: weekly_demand.csv")


# Time series decomposition plot (top category)
top_cat    = top_categories[0]
cat_series = weekly_df[weekly_df["category"] == top_cat].set_index("week")["orders"]
cat_series = cat_series[cat_series > 0]

decomp = seasonal_decompose(cat_series, model="additive", period=4)

fig, axes = plt.subplots(4, 1, figsize=(14, 10))
fig.suptitle(f"Time series decomposition — {top_cat}", fontsize=13, fontweight="bold")
decomp.observed.plot(ax=axes[0], color=PALETTE["teal"]);   axes[0].set_ylabel("Observed")
decomp.trend.plot(ax=axes[1],    color=PALETTE["purple"]); axes[1].set_ylabel("Trend")
decomp.seasonal.plot(ax=axes[2], color=PALETTE["amber"]);  axes[2].set_ylabel("Seasonal")
decomp.resid.plot(ax=axes[3],    color=PALETTE["grey"]);   axes[3].set_ylabel("Residual")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("decomposition.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: decomposition.png")


# ── 5. PROPHET FORECASTING ────────────────────────────────────────────────────

print("\n── Prophet forecasting ─────────────────────────────────────")

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    print("Prophet not installed. Run: pip install prophet")
    PROPHET_AVAILABLE = False

FORECAST_WEEKS = 12   # forecast 12 weeks ahead

metrics_rows = []

if PROPHET_AVAILABLE:
    fig, axes = plt.subplots(len(top_categories), 1,
                             figsize=(14, 4 * len(top_categories)))
    fig.suptitle("Prophet demand forecasts — top 5 categories",
                 fontsize=13, fontweight="bold")

    for i, cat in enumerate(top_categories):
        cat_data = weekly_df[weekly_df["category"] == cat][["week", "orders"]].copy()
        cat_data.columns = ["ds", "y"]
        cat_data = cat_data[cat_data["y"] > 0]
        cat_data = cat_data[cat_data["ds"] >= "2017-06-01"]

        # Train / test split — last 8 weeks as test
        train = cat_data.iloc[:-8]
        test  = cat_data.iloc[-8:]

        # Fit Prophet
        model = Prophet(
            seasonality_mode="additive",
            yearly_seasonality=True,
            weekly_seasonality=False,
            changepoint_prior_scale=0.1,
        )
        model.fit(train)

        # Forecast on test period + future
        future = model.make_future_dataframe(
            periods=8 + FORECAST_WEEKS, freq="W"
        )
        forecast = model.predict(future)

        # Evaluate on test set
        test_forecast = forecast[forecast["ds"].isin(test["ds"])]["yhat"].values
        test_actual   = test["y"].values
        mape = mean_absolute_percentage_error(test_actual, test_forecast)
        rmse = np.sqrt(mean_squared_error(test_actual, test_forecast))

        print(f"  {cat:<35} MAPE = {mape:.1%}  RMSE = {rmse:.1f}")

        metrics_rows.append({
            "category": cat,
            "model"   : "Prophet",
            "mape"    : round(mape, 4),
            "rmse"    : round(rmse, 2),
        })

        # Save forecast CSV
        forecast_out = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        forecast_out["yhat"]       = forecast_out["yhat"].clip(lower=0).round()
        forecast_out["yhat_lower"] = forecast_out["yhat_lower"].clip(lower=0).round()
        forecast_out["yhat_upper"] = forecast_out["yhat_upper"].round()
        forecast_out["category"]   = cat
        fname = cat.replace(" ", "_").replace("/", "_")
        forecast_out.to_csv(f"forecasts/{fname}_forecast.csv", index=False)

        # Plot
        ax = axes[i] if len(top_categories) > 1 else axes
        ax.fill_between(
            forecast["ds"],
            forecast["yhat_lower"].clip(0),
            forecast["yhat_upper"],
            alpha=0.2, color=PALETTE["teal"], label="95% CI"
        )
        ax.plot(forecast["ds"], forecast["yhat"].clip(0),
                color=PALETTE["teal"], lw=2, label="Forecast")
        ax.scatter(cat_data["ds"], cat_data["y"],
                   color="black", s=8, alpha=0.5, label="Actual")
        ax.axvline(train["ds"].max(), color=PALETTE["coral"],
                   linestyle="--", lw=1, label="Train/test split")
        ax.set_title(f"{cat}  (MAPE: {mape:.1%})", fontsize=11)
        ax.set_ylabel("Weekly orders")
        ax.legend(fontsize=8, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig("forecast_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved: forecast_comparison.png")
    print("Saved: forecasts/*.csv")


# ── 6. SARIMA BASELINE (COMPARISON) ──────────────────────────────────────────

print("\n── SARIMA baseline ─────────────────────────────────────────")

from statsmodels.tsa.statespace.sarimax import SARIMAX

for cat in top_categories[:3]:
    cat_data = weekly_df[weekly_df["category"] == cat].copy()
    cat_data  = cat_data[cat_data["orders"] > 0]
    cat_data  = cat_data[cat_data["week"] >= pd.Timestamp("2017-06-01")]
    
    if len(cat_data) < 20:
        print(f"  Skipping {cat} — insufficient data")
        continue

    train_s = cat_data["orders"].iloc[:-8].values
    test_s  = cat_data["orders"].iloc[-8:].values

    try:
        sarima = SARIMAX(
            train_s,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 4),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)

        preds = sarima.forecast(steps=8)
        mape  = mean_absolute_percentage_error(test_s, preds)
        rmse  = np.sqrt(mean_squared_error(test_s, preds))

        print(f"  SARIMA {cat:<30} MAPE = {mape:.1%}  RMSE = {rmse:.1f}")
        metrics_rows.append({
            "category": cat, "model": "SARIMA",
            "mape": round(mape, 4), "rmse": round(rmse, 2),
        })
    except Exception as e:
        print(f"  SARIMA failed for {cat}: {e}")

# ── 7. INVENTORY RECOMMENDATIONS ─────────────────────────────────────────────

print("\n── Inventory recommendations ───────────────────────────────")

# Calculate average lead time per category from actual data
lead_times = (
    master[master["category"].isin(top_categories)]
    .groupby("category")["actual_delivery_days"]
    .agg(["mean", "std"])
    .reset_index()
    .rename(columns={"mean": "avg_lead_days", "std": "std_lead_days"})
)

# Get next 4-week forecast per category
inv_rows = []
if PROPHET_AVAILABLE:
    for cat in top_categories:
        fname     = cat.replace(" ", "_").replace("/", "_")
        fcast_path = f"forecasts/{fname}_forecast.csv"
        if not os.path.exists(fcast_path):
            continue

        fcast = pd.read_csv(fcast_path, parse_dates=["ds"])
        future_fcast = fcast[fcast["ds"] > master["order_date"].max()].head(4)

        avg_weekly_demand = future_fcast["yhat"].mean()
        lt_row = lead_times[lead_times["category"] == cat]

        if lt_row.empty:
            continue

        avg_lead   = lt_row["avg_lead_days"].values[0] / 7   # convert to weeks
        std_lead   = lt_row["std_lead_days"].values[0] / 7
        z          = 1.65   # 95% service level
        safety_stock = round(z * std_lead * avg_weekly_demand)
        reorder_point = round(avg_lead * avg_weekly_demand + safety_stock)

        inv_rows.append({
            "category"             : cat,
            "avg_weekly_demand"    : round(avg_weekly_demand, 1),
            "avg_lead_time_weeks"  : round(avg_lead, 1),
            "safety_stock_units"   : safety_stock,
            "reorder_point_units"  : reorder_point,
            "recommended_order_qty": round(avg_weekly_demand * 4),
        })

inv_df = pd.DataFrame(inv_rows)
inv_df.to_csv("inventory_recommendations.csv", index=False)

print("\nInventory recommendations:")
print(inv_df.to_string(index=False))
print("\nSaved: inventory_recommendations.csv")


# ── 8. SUMMARY ─────────────────────────────────────────────────────

metrics_df = pd.DataFrame(metrics_rows)
metrics_df.to_csv("model_metrics.csv", index=False)
best_prophet = metrics_df[metrics_df["model"] == "Prophet"].sort_values("rmse").iloc[0]

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"""
Dataset      : Brazilian E-commerce (Olist)
Orders       : {len(master):,} delivered orders
Categories   : {master['category'].nunique()}
Date range   : {master['order_date'].min().date()} → {master['order_date'].max().date()}

Delivery insights:
  Late delivery rate     : {master['is_late'].mean():.1%}
  Avg delivery time      : {master['actual_delivery_days'].mean():.1f} days
  Delay → review impact  : visible in scatter plot

Forecasting:
  Models compared        : Prophet, SARIMA
  Best Prophet MAPE      : {best_prophet['mape']:.1%} ({best_prophet['category']})
  Forecast horizon       : {FORECAST_WEEKS} weeks ahead
  Categories forecast    : {len(top_categories)}

""")
