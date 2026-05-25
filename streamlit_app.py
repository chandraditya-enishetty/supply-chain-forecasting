import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Supply Chain Analytics — Olist",
    page_icon="📦",
    layout="wide",
)

PALETTE = {
    "teal"  : "#1D9E75",
    "purple": "#534AB7",
    "amber" : "#BA7517",
    "coral" : "#D85A30",
}

# ── LOAD DATA ─────────────────────────────────────────────────────────────────

@st.cache_data
def load_data():
    master   = pd.read_csv("master_orders.csv", parse_dates=["order_date"])
    weekly   = pd.read_csv("weekly_demand.csv",  parse_dates=["week"])
    inv      = pd.read_csv("inventory_recommendations.csv")
    metrics  = pd.read_csv("model_metrics.csv")

    forecasts = {}
    if os.path.exists("forecasts"):
        for f in os.listdir("forecasts"):
            if f.endswith("_forecast.csv"):
                cat   = f.replace("_forecast.csv", "")
                fcast = pd.read_csv(f"forecasts/{f}", parse_dates=["ds"])
                forecasts[cat] = fcast

    return master, weekly, inv, metrics, forecasts

master, weekly, inv, metrics, forecasts = load_data()

# ── SIDEBAR ───────────────────────────────────────────────────────────────────

st.sidebar.title("📦 Supply Chain Analytics")
st.sidebar.markdown("**Dataset:** Olist Brazilian E-commerce")
st.sidebar.markdown(f"**Orders:** {len(master):,} delivered")
st.sidebar.markdown(f"**Categories:** {master['category'].nunique()}")
st.sidebar.markdown(
    f"**Date range:** {master['order_date'].min().date()} → "
    f"{master['order_date'].max().date()}"
)
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate",
    ["📈 Demand forecast", "🚚 Delivery bottlenecks", "📦 Inventory recommendations"],
)

st.sidebar.divider()
st.sidebar.caption(
    "Built with Python · Prophet · SQL · Streamlit\n"
    "Data: Olist (Kaggle) — public dataset"
)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — DEMAND FORECAST
# ══════════════════════════════════════════════════════════════════════════════

if page == "📈 Demand forecast":

    st.title("📈 Demand forecast explorer")
    st.markdown(
        "Select a product category to see historical weekly demand and "
        "12-week Prophet forecast with confidence intervals."
    )

    # KPI row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total orders",      f"{len(master):,}")
    col2.metric("Categories tracked", master["category"].nunique())
    col3.metric("Forecast horizon",  "12 weeks")
    best = metrics[metrics["model"] == "Prophet"].sort_values("rmse").iloc[0]
    col4.metric("Best RMSE", f"{best['rmse']:.1f} orders/wk", f"{best['category'][:20]}")

    st.divider()

    # Category selector
    available_cats = sorted(forecasts.keys()) if forecasts else sorted(
        weekly["category"].unique()
    )
    selected_cat = st.selectbox(
        "Select product category",
        available_cats,
        index=0,
    )

    # Historical data
    hist = weekly[weekly["category"] == selected_cat].copy()

    col_left, col_right = st.columns([3, 1])

    with col_left:
        fig = go.Figure()

        # Historical actuals
        fig.add_trace(go.Scatter(
            x=hist["week"], y=hist["orders"],
            mode="markers+lines",
            name="Actual orders",
            line=dict(color=PALETTE["purple"], width=1.5),
            marker=dict(size=4),
        ))

        # Prophet forecast
        selected_cat_key = selected_cat.replace(" ", "_")
        if selected_cat_key in forecasts:
            fcast     = forecasts[selected_cat_key]
            last_hist = hist["week"].max()
            future_f  = fcast[fcast["ds"] > last_hist]

            fig.add_trace(go.Scatter(
                x=pd.concat([hist["week"].tail(1), future_f["ds"]]),
                y=pd.concat([hist["orders"].tail(1), future_f["yhat"]]),
                mode="lines",
                name="Forecast",
                line=dict(color=PALETTE["teal"], width=2.5, dash="dot"),
            ))

            fig.add_trace(go.Scatter(
                x=pd.concat([future_f["ds"], future_f["ds"][::-1]]),
                y=pd.concat([future_f["yhat_upper"], future_f["yhat_lower"][::-1]]),
                fill="toself",
                fillcolor="rgba(29,158,117,0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="95% confidence interval",
            ))

            # Vertical line at forecast start
            if pd.notna(last_hist):
                fig.add_vline(
                x=last_hist.timestamp() * 1000,
                line_dash="dash",
                line_color=PALETTE["coral"],
                annotation_text="Forecast start",
                annotation_position="top left",
                )

        fig.update_layout(
            title=f"Weekly order demand — {selected_cat}",
            xaxis_title="Week",
            yaxis_title="Orders",
            legend=dict(orientation="h", y=-0.15),
            height=420,
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        fig.update_xaxes(showgrid=True, gridcolor="#F0F0F0")
        fig.update_yaxes(showgrid=True, gridcolor="#F0F0F0", rangemode="tozero")
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("**Forecast summary**")
        if selected_cat in forecasts:
            fcast     = forecasts[selected_cat]
            last_hist = hist["week"].max()
            next_4    = fcast[fcast["ds"] > last_hist].head(4)
            next_4_clean = next_4["yhat"].dropna()

            if len(next_4_clean) > 0:
                st.metric(
                "Next 4-week demand",
                f"{int(next_4_clean.sum()):,} orders",
                )
                st.metric(
                "Weekly avg (next 4w)",
                f"{int(next_4_clean.mean()):,} orders",
                )

            else:
                st.metric("Next 4-week demand", "N/A")
                st.metric("Weekly avg (next 4w)", "N/A")

            cat_metrics = metrics[
                (metrics["category"] == selected_cat) &
                (metrics["model"] == "Prophet")
            ]
            if not cat_metrics.empty:
                st.metric("Model MAPE", f"{cat_metrics['mape'].values[0]:.1%}")
                st.metric("Model RMSE", f"{cat_metrics['rmse'].values[0]:.1f}")

        st.divider()
        st.markdown("**Historical stats**")
        st.metric("Avg weekly orders", f"{hist['orders'].mean():.0f}")
        st.metric("Peak week",         f"{hist['orders'].max()}")
        st.metric("Weeks of data",     len(hist))

    # All categories comparison
    st.divider()
    st.subheader("All categories — weekly demand comparison")

    top5 = weekly.copy()
    fig2 = px.line(
        top5, x="week", y="orders", color="category",
        title="Weekly demand by product category",
        labels={"orders": "Weekly orders", "week": "Week"},
    )
    fig2.update_layout(height=350, plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — DELIVERY BOTTLENECKS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🚚 Delivery bottlenecks":

    st.title("🚚 Delivery bottleneck analysis")
    st.markdown(
        "Identifying which seller states and product categories have the highest "
        "late delivery rates — and quantifying the impact on customer review scores."
    )

    # KPI row
    late_rate   = master["is_late"].mean()
    avg_delay   = master["actual_delivery_days"].mean()
    late_review = master[master["is_late"]==1]["avg_review_score"].mean()
    ontime_review = master[master["is_late"]==0]["avg_review_score"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Late delivery rate",    f"{late_rate:.1%}")
    col2.metric("Avg delivery time",     f"{avg_delay:.1f} days")
    col3.metric("Avg review (on-time)",  f"{ontime_review:.2f} / 5")
    col4.metric("Avg review (late)",     f"{late_review:.2f} / 5",
                delta=f"{late_review - ontime_review:.2f}",
                delta_color="inverse")

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        # Late rate by seller state
        late_state = (
            master.groupby("seller_state")
            .agg(total=("order_id","nunique"), late=("is_late","sum"))
            .reset_index()
        )
        late_state["late_pct"] = late_state["late"] / late_state["total"] * 100
        late_state = late_state[late_state["total"] >= 50].sort_values(
            "late_pct", ascending=True
        ).tail(12)

        fig = px.bar(
            late_state, x="late_pct", y="seller_state",
            orientation="h",
            title="Late delivery rate by seller state (top 12)",
            labels={"late_pct": "Late rate (%)", "seller_state": "State"},
            color="late_pct",
            color_continuous_scale=["#E1F5EE", "#D85A30"],
        )
        fig.update_layout(height=420, showlegend=False,
                          plot_bgcolor="white", paper_bgcolor="white",
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        # Delay distribution
        fig2 = px.histogram(
            master.assign(delay=master["delivery_delay_days"].clip(-10, 30)),
            x="delay", nbins=40,
            title="Delivery delay distribution (days vs estimated)",
            labels={"delay": "Days vs estimated delivery", "count": "Orders"},
            color_discrete_sequence=[PALETTE["purple"]],
        )
        fig2.add_vline(x=0, line_dash="dash", line_color=PALETTE["coral"],
                       annotation_text="On time")
        fig2.update_layout(height=420, plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # Category late rates
    late_cat = (
        master.groupby("category")
        .agg(
            total  = ("order_id",         "nunique"),
            late   = ("is_late",          "sum"),
            review = ("avg_review_score", "mean"),
            delay  = ("delivery_delay_days","mean"),
        )
        .reset_index()
    )
    late_cat["late_pct"] = (late_cat["late"] / late_cat["total"] * 100).round(1)
    late_cat = late_cat[late_cat["total"] >= 100].sort_values("late_pct", ascending=False)

    st.subheader("Late delivery rate vs review score by category")
    fig3 = px.scatter(
        late_cat,
        x="late_pct", y="review",
        size="total", color="delay",
        hover_name="category",
        title="Categories with high late rate show lower review scores",
        labels={
            "late_pct": "Late delivery rate (%)",
            "review"  : "Avg review score",
            "total"   : "Order volume",
            "delay"   : "Avg delay (days)",
        },
        color_continuous_scale="RdYlGn_r",
    )
    fig3.update_layout(height=420, plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Category detail table")
    st.dataframe(
        late_cat[["category","total","late_pct","review","delay"]]
        .rename(columns={
            "total"   : "Total orders",
            "late_pct": "Late rate (%)",
            "review"  : "Avg review",
            "delay"   : "Avg delay (days)",
        })
        .round(2)
        .reset_index(drop=True),
        use_container_width=True,
        height=300,
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — INVENTORY RECOMMENDATIONS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📦 Inventory recommendations":

    st.title("📦 Inventory recommendations")
    st.markdown(
        "Based on Prophet demand forecasts and historical lead times, "
        "the table below shows calculated safety stock and reorder points "
        "for the top product categories. "
        "**Reorder when stock drops below the reorder point.**"
    )

    st.info(
        "**Formula:** Safety stock = Z × σ(lead time) × avg weekly demand  "
        "| Reorder point = avg lead time × avg demand + safety stock  "
        "| Service level: 95% (Z = 1.65)"
    )

    # Main recommendation table
    st.subheader("Reorder point recommendations")
    if not inv.empty:
        st.dataframe(
            inv.rename(columns={
                "category"             : "Category",
                "avg_weekly_demand"    : "Avg weekly demand",
                "avg_lead_time_weeks"  : "Avg lead time (weeks)",
                "safety_stock_units"   : "Safety stock (units)",
                "reorder_point_units"  : "Reorder point (units)",
                "recommended_order_qty": "Recommended order qty",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.divider()

        # Visualise reorder points
        fig = go.Figure()
        fig.add_bar(
            x=inv["category"],
            y=inv["reorder_point_units"],
            name="Reorder point",
            marker_color=PALETTE["teal"],
        )
        fig.add_bar(
            x=inv["category"],
            y=inv["safety_stock_units"],
            name="Safety stock",
            marker_color=PALETTE["amber"],
        )
        fig.update_layout(
            barmode="overlay",
            title="Reorder point vs safety stock by category",
            xaxis_title="Category",
            yaxis_title="Units",
            height=380,
            plot_bgcolor="white",
            paper_bgcolor="white",
            xaxis_tickangle=-20,
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Model performance")
    if not metrics.empty:
        prophet_m = metrics[metrics["model"] == "Prophet"].sort_values("mape")
        st.dataframe(
            prophet_m.rename(columns={
                "category": "Category",
                "model"   : "Model",
                "mape"    : "MAPE",
                "rmse"    : "RMSE",
            }).assign(MAPE=lambda x: x["MAPE"].map("{:.1%}".format))
            .reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.subheader("How to use these recommendations")
    st.markdown("""
    **Step 1 — Monitor current stock levels**
    Track weekly units sold against the reorder point for each category.

    **Step 2 — Trigger reorder automatically**
    When stock drops to or below the reorder point, place an order for
    the recommended order quantity.

    **Step 3 — Review monthly**
    Re-run the forecast monthly to update demand estimates — especially
    before peak seasons (November demand spike visible in the forecast page).

    **Step 4 — Prioritise high late-rate categories**
    Categories with high delivery delays (see Delivery page) need larger
    safety stock buffers to maintain service levels.
    """)
