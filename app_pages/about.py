"""
PAGE 6 — About the System:
  Explains the system itself (not the full project implementation):
    - What the system does and who uses it
    - Main features (pages) and what each is used for
    - User roles & access (Admin vs. Staff)
    - Quick start guide
    - Data source, technology stack & system limitations
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import auth, data_loader, data_validation, ui

ui.inject_css()
df_raw = data_loader.require_dataset()
val_report = data_validation.validate_dataset(df_raw)
user = auth.current_user() or {}

ui.page_header(
    title="About the System",
    subtitle="Online Shopping Purchase Intention & Session Segmentation — a web-based analytics tool that helps teams understand shopper behavior and estimate who is likely to buy.",
    category="Page 6 · System Overview",
    badges=[
        (f"{val_report['n_rows']:,} Sessions Loaded", "ok"),
        (f"Signed in: {user.get('role', 'Guest')}", "info"),
        ("Streamlit Web App", "neutral"),
    ],
)

# =============================================================================
# 1. WHAT THE SYSTEM DOES & WHO USES IT
# =============================================================================
c1, c2 = st.columns(2)
with c1, ui.chart_card("What Is This System?", "Purpose and value"):
    st.markdown(
        """
        This system analyzes **online shopping sessions** to answer two business questions:

        1. **Will this session end in a purchase?**  
           It estimates the purchase probability of a session using machine learning.
        2. **What types of shopping behavior exist?**  
           It groups sessions into behavior segments (for example quick browsers vs. engaged shoppers).

        Teams use the results to understand conversion, spot high-intent visitors, and plan marketing actions.
        """
    )

with c2, ui.chart_card("Who Uses It?", "Stakeholders and access levels"):
    st.markdown(
        """
        | Role | Typical user | What they can do |
        |---|---|---|
        | **Admin** | Manager / Data scientist | Everything, plus data preprocessing and the **Admin Panel** (users, login activity, prediction usage) |
        | **Staff** | Marketing / business analyst | View the dashboard, explore data, run purchase predictions, view session segments |
        """
    )
    st.caption("Access is controlled by login. Staff cannot open admin-only pages.")

# =============================================================================
# 2. SYSTEM FEATURES (PAGES)
# =============================================================================
with ui.chart_card("System Features", "What each page is for"):
    features = [
        {"Page": "Dashboard", "Purpose": "Filter sessions and see KPIs and 6 charts: purchase rate, monthly trend, visitor types, weekend split, browsing behavior.", "Roles": "Admin, Staff"},
        {"Page": "Dataset Explorer & EDA", "Purpose": "Browse the raw data, check data quality, and view distributions and correlations.", "Roles": "Admin, Staff"},
        {"Page": "Data Preprocessing", "Purpose": "Prepare the data (for example duplicate handling) before model training.", "Roles": "Admin"},
        {"Page": "Purchase Prediction", "Purpose": "Train and compare models, then enter a session's details to get a purchase probability. Your prediction history is saved per user and can be exported to CSV.", "Roles": "Admin, Staff"},
        {"Page": "Session Segmentation", "Purpose": "Group sessions into behavior segments and compare purchase rates between segments.", "Roles": "Admin, Staff"},
        {"Page": "Admin Panel", "Purpose": "Review user accounts, login/logout activity, and predictions per user.", "Roles": "Admin"},
    ]
    st.dataframe(pd.DataFrame(features), use_container_width=True, hide_index=True)

# =============================================================================
# 3. HOW TO USE
# =============================================================================
h1, h2 = st.columns(2)
with h1, ui.chart_card("Quick Start Guide", "How to use the system"):
    st.markdown(
        """
        1. **Sign in** with your account (or a demo account on localhost).
        2. Open the **Dashboard** and use the filters (Month, Visitor Type, Weekend, Revenue) to focus on a group of sessions.
        3. Go to **Purchase Prediction**, open the *Interactive Purchase Prediction* tab, enter session details, and click **Predict**.
        4. Review past results in the *Prediction History* tab or export them to CSV.
        5. Open **Session Segmentation** to see behavior groups.
        6. Click **Logout** in the sidebar when finished.
        """
    )

with h2, ui.chart_card("Data & Technology", "What powers the system"):
    st.markdown(
        f"""
        - **Data source:** UCI *Online Shoppers Purchasing Intention* dataset — **{val_report['n_rows']:,} sessions**, **{val_report['n_cols']} columns**, licensed CC BY 4.0.
        - **Interface:** Streamlit (Python web app) with interactive Plotly charts.
        - **Machine learning:** scikit-learn models (Logistic Regression, Decision Tree, Random Forest) and K-Means clustering.
        - **Access control:** login with Admin / Staff roles and an activity log.
        """
    )

# =============================================================================
# 4. LIMITATIONS
# =============================================================================
with ui.chart_card("Things to Know", "System limitations"):
    st.markdown(
        """
        - A prediction is a **statistical estimate**, not a confirmed purchase.
        - Each record is one **shopping session**, not a long-term customer profile.
        - Predictions use summaries of completed sessions and are **not designed for real-time interception** during a live visit.
        - The login uses **mock demo accounts** and is intended for local demos.
        """
    )
