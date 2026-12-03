"""
PAGE 1 — Dashboard (Section 8):
  - Filters: Month, Visitor Type, Weekend, Revenue
  - KPI Cards (6):
      1. Total Sessions
      2. Purchase Sessions
      3. Non-Purchase Sessions
      4. Purchase Rate
      5. Average Product-Related Pages
      6. Average Product-Related Duration
  - Charts (6):
      1. Purchase vs. No Purchase distribution
      2. Purchase rate by month
      3. Purchase rate by visitor type
      4. Purchase rate by weekend
      5. Product browsing behavior
      6. Session behavior overview
  - All KPIs and charts update dynamically with the active filters.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import data_loader, data_validation, ui

ui.inject_css()
df_raw = data_loader.require_dataset()

ui.page_header(
    title="Online Shopping Behavior Dashboard",
    subtitle="Interactive overview of the UCI Online Shoppers Purchasing Intention Dataset (12,330 sessions across 17 features and Revenue outcome).",
    category="Page 1 · Executive Overview",
    badges=[
        (f"Total Dataset: {len(df_raw):,} Sessions", "ok"),
        ("17 Input Features + Revenue Target", "info"),
        ("CC BY 4.0 · UCI Repository", "neutral"),
    ],
)

# =============================================================================
# 1. DYNAMIC DASHBOARD FILTERS (Month, VisitorType, Weekend, Revenue)
# =============================================================================
available_months = [m for m in data_validation.MONTH_ORDER if m in df_raw["Month"].unique()]
available_visitors = sorted(df_raw["VisitorType"].astype(str).unique().tolist())

with st.container(border=True):
    st.markdown('<div class="card-title">Interactive Session Filters</div>', unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns([1.5, 1.3, 1, 1])
    sel_months = f1.multiselect("Month", options=available_months, default=available_months)
    sel_visitors = f2.multiselect("Visitor Type", options=available_visitors, default=available_visitors)
    sel_weekend = f3.multiselect(
        "Weekend",
        options=[False, True],
        default=[False, True],
        format_func=lambda x: "Weekend (True)" if x else "Weekday (False)",
    )
    sel_revenue = f4.multiselect(
        "Revenue (Purchase Outcome)",
        options=[False, True],
        default=[False, True],
        format_func=lambda x: "Purchase" if x else "No Purchase",
    )

mask = (
    df_raw["Month"].isin(sel_months)
    & df_raw["VisitorType"].astype(str).isin(sel_visitors)
    & df_raw["Weekend"].astype(bool).isin(sel_weekend)
    & df_raw["Revenue"].astype(bool).isin(sel_revenue)
)
df = df_raw.loc[mask].copy()

if df.empty:
    ui.empty_state(
        "No sessions match the selected filters",
        "Adjust one or more filter selections above (Month, Visitor Type, Weekend, or Revenue) to view metrics and charts.",
        "🔍",
    )
    st.stop()

# =============================================================================
# 2. SIX DYNAMIC KPI CARDS
# =============================================================================
total_sessions = len(df)
rev_bool = df["Revenue"].astype(bool)
purchase_sessions = int(rev_bool.sum())
non_purchase_sessions = int(total_sessions - purchase_sessions)
purchase_rate_pct = purchase_sessions / max(total_sessions, 1) * 100.0
avg_prod_pages = float(df["ProductRelated"].mean())
avg_prod_duration = float(df["ProductRelated_Duration"].mean())

ui.kpi_row(
    [
        ("Total Sessions", f"{total_sessions:,}", f"{total_sessions / len(df_raw) * 100:.1f}% of full dataset"),
        ("Purchase Sessions", f"{purchase_sessions:,}", "Revenue = True (1)"),
        ("Non-Purchase Sessions", f"{non_purchase_sessions:,}", "Revenue = False (0)"),
        ("Purchase Rate", f"{purchase_rate_pct:.2f}%", f"1 in {max(total_sessions / max(purchase_sessions, 1), 1):.1f} sessions convert"),
        ("Average Product-Related Pages", f"{avg_prod_pages:.2f}", f"Median: {df['ProductRelated'].median():.0f} pages"),
        ("Average Product-Related Duration", f"{avg_prod_duration:,.1f} s", f"{avg_prod_duration / 60:.1f} min average"),
    ],
    per_row=3,
)

# =============================================================================
# 3. SIX INTERACTIVE PLOTLY CHARTS (6 DISTINCT VISUALIZATION TYPES)
# =============================================================================
c1, c2 = st.columns(2)

# Chart 1: Donut Chart — Purchase vs. No Purchase distribution
with c1, ui.chart_card("1. Purchase vs. No Purchase Distribution", "Donut chart showing class balance between Revenue = True and False"):
    dist_df = pd.DataFrame([
        {"Outcome": "No Purchase (False)", "Sessions": non_purchase_sessions},
        {"Outcome": "Purchase (True)", "Sessions": purchase_sessions},
    ])
    dist_df = dist_df[dist_df["Sessions"] > 0]
    fig_dist = px.pie(
        dist_df,
        names="Outcome",
        values="Sessions",
        hole=0.55,
        color="Outcome",
        color_discrete_map={"No Purchase (False)": "#607D8B", "Purchase (True)": "#2F855A"},
    )
    fig_dist.update_traces(
        textinfo="percent+label",
        textposition="inside",
        hovertemplate="<b>%{label}</b><br>Sessions: %{value:,}<br>Share: %{percent}<extra></extra>",
    )
    ui.apply_plotly_theme(fig_dist, height=310)
    fig_dist.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        annotations=[
            dict(
                text=f"<b>{total_sessions:,}</b><br>Sessions",
                x=0.5,
                y=0.5,
                font_size=13,
                showarrow=False,
            )
        ],
    )
    st.plotly_chart(fig_dist, use_container_width=True)

# Chart 2: Area / Line Trend Chart — Purchase rate by month
with c2, ui.chart_card("2. Purchase Rate by Month", "Area trend chart tracking seasonal conversion rate across months"):
    m_grp = (
        df.assign(rev_num=df["Revenue"].astype(bool).astype(int))
        .groupby("Month", as_index=False)
        .agg(sessions=("rev_num", "size"), purchases=("rev_num", "sum"), purchase_rate=("rev_num", "mean"))
    )
    m_grp["purchase_rate_pct"] = (m_grp["purchase_rate"] * 100).round(2)
    m_grp["Month"] = pd.Categorical(m_grp["Month"], categories=data_validation.MONTH_ORDER, ordered=True)
    m_grp = m_grp.sort_values("Month")
    fig_month = px.area(
        m_grp,
        x="Month",
        y="purchase_rate_pct",
        markers=True,
        hover_data={"sessions": ":,", "purchases": ":,", "purchase_rate_pct": ":.2f"},
        labels={"purchase_rate_pct": "Purchase Rate (%)"},
    )
    fig_month.update_traces(
        line=dict(color="#153E2D", width=3),
        marker=dict(color="#2F855A", size=8, line=dict(color="#FFFFFF", width=1.5)),
        fillcolor="rgba(47, 133, 90, 0.22)",
    )
    ui.apply_plotly_theme(fig_month, height=310)
    fig_month.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig_month, use_container_width=True)

c3, c4 = st.columns(2)

# Chart 3: Horizontal Bar Chart — Purchase rate by visitor type
with c3, ui.chart_card("3. Purchase Rate by Visitor Type", "Horizontal bar comparison across Returning, New, and Other visitors"):
    v_grp = (
        df.assign(rev_num=df["Revenue"].astype(bool).astype(int))
        .groupby("VisitorType", as_index=False)
        .agg(sessions=("rev_num", "size"), purchases=("rev_num", "sum"), purchase_rate=("rev_num", "mean"))
    )
    v_grp["purchase_rate_pct"] = (v_grp["purchase_rate"] * 100).round(2)
    v_grp = v_grp.sort_values("purchase_rate_pct", ascending=True)
    fig_vis = px.bar(
        v_grp,
        x="purchase_rate_pct",
        y="VisitorType",
        orientation="h",
        color="VisitorType",
        text="purchase_rate_pct",
        hover_data={"sessions": ":,", "purchases": ":,"},
        color_discrete_sequence=["#A7C957", "#2F855A", "#153E2D"],
        labels={"purchase_rate_pct": "Purchase Rate (%)", "VisitorType": ""},
    )
    fig_vis.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    ui.apply_plotly_theme(fig_vis, height=310)
    fig_vis.update_layout(showlegend=False)
    fig_vis.update_xaxes(range=[0, max(v_grp["purchase_rate_pct"].max() * 1.22, 5)])
    st.plotly_chart(fig_vis, use_container_width=True)

# Chart 4: Sunburst Hierarchy Chart — Weekend vs. Weekday & Purchase outcome
with c4, ui.chart_card("4. Weekend vs. Weekday Conversion Split", "Sunburst hierarchy of Day Type (inner) and Purchase Outcome (outer)"):
    w_sun = (
        df.assign(
            DayType=df["Weekend"].astype(bool).map({False: "Weekday", True: "Weekend"}),
            Outcome=df["Revenue"].astype(bool).map({False: "No Purchase", True: "Purchase"}),
        )
        .groupby(["DayType", "Outcome"], as_index=False)
        .size()
        .rename(columns={"size": "Sessions"})
    )
    fig_wk = px.sunburst(
        w_sun,
        path=["DayType", "Outcome"],
        values="Sessions",
        color="Outcome",
        color_discrete_map={
            "(?)": "#153E2D",
            "Weekday": "#2F855A",
            "Weekend": "#A7C957",
            "Purchase": "#2F855A",
            "No Purchase": "#607D8B",
        },
    )
    fig_wk.update_traces(
        textinfo="label+percent parent",
        hovertemplate="<b>%{label}</b><br>Sessions: %{value:,}<br>Share of parent: %{percentParent:.1%}<extra></extra>",
    )
    ui.apply_plotly_theme(fig_wk, height=310)
    st.plotly_chart(fig_wk, use_container_width=True)

c5, c6 = st.columns(2)

# Chart 5: Box Plot — Product-Related pages distribution by outcome
with c5, ui.chart_card("5. Product Browsing Distribution by Outcome", "Box plot showing median, IQR, and mean of Product-Related pages viewed"):
    p_box_df = df.assign(
        Outcome=df["Revenue"].astype(bool).map({False: "No Purchase (False)", True: "Purchase (True)"})
    )
    fig_prod = px.box(
        p_box_df,
        x="Outcome",
        y="ProductRelated",
        color="Outcome",
        points=False,
        color_discrete_map={"No Purchase (False)": "#607D8B", "Purchase (True)": "#2F855A"},
        labels={"ProductRelated": "Product-Related Pages Viewed", "Outcome": ""},
    )
    fig_prod.update_traces(boxmean=True)
    ui.apply_plotly_theme(fig_prod, height=320)
    fig_prod.update_layout(showlegend=False)
    st.plotly_chart(fig_prod, use_container_width=True)

# Chart 6: Radar / Polar Chart — Normalized session behavior profile
with c6, ui.chart_card("6. Session Behavior Profile (Radar)", "Normalized 0-100 comparison of page visits, PageValues, Bounce & Exit rates"):
    s_grp = (
        df.assign(Outcome=df["Revenue"].astype(bool).map({False: "No Purchase (False)", True: "Purchase (True)"}))
        .groupby("Outcome", as_index=False)
        .agg(
            Administrative=("Administrative", "mean"),
            Informational=("Informational", "mean"),
            PageValues=("PageValues", "mean"),
            BounceRates=("BounceRates", lambda s: s.mean() * 100),
            ExitRates=("ExitRates", lambda s: s.mean() * 100),
        )
    )
    metric_cols = ["Administrative", "Informational", "PageValues", "BounceRates", "ExitRates"]
    metric_labels = ["Admin Pages", "Info Pages", "PageValues", "Bounce Rate (%)", "Exit Rate (%)"]

    fig_beh = go.Figure()
    color_map = {
        "No Purchase (False)": ("#607D8B", "rgba(96, 125, 139, 0.22)"),
        "Purchase (True)": ("#2F855A", "rgba(47, 133, 90, 0.28)"),
    }
    for _, row in s_grp.iterrows():
        outcome_label = row["Outcome"]
        raw_vals = [float(row[c]) for c in metric_cols]
        if len(s_grp) > 1:
            norm_vals = [
                round((float(row[c]) / max(float(s_grp[c].max()), 1e-9)) * 100, 1)
                for c in metric_cols
            ]
        else:
            norm_vals = [100.0 for _ in metric_cols]

        line_col, fill_col = color_map.get(outcome_label, ("#2F855A", "rgba(47, 133, 90, 0.25)"))
        fig_beh.add_trace(
            go.Scatterpolar(
                r=norm_vals + [norm_vals[0]],
                theta=metric_labels + [metric_labels[0]],
                fill="toself",
                name=outcome_label,
                line=dict(color=line_col, width=2.5),
                fillcolor=fill_col,
                customdata=raw_vals + [raw_vals[0]],
                hovertemplate="<b>%{theta}</b><br>Relative Index: %{r:.1f}/100<br>Actual Mean: %{customdata:.2f}<extra>"
                + outcome_label
                + "</extra>",
            )
        )

    ui.apply_plotly_theme(fig_beh, height=320)
    fig_beh.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 105], ticksuffix="", showticklabels=True, tickfont=dict(size=10)),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig_beh, use_container_width=True)
