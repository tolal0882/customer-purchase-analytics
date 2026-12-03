"""
PAGE 7 — Admin Panel (Admin only):
  - Demo user accounts and roles
  - Login / logout audit log
  - Prediction activity per user
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import auth, prediction, ui

ui.inject_css()

if not auth.is_admin():
    st.error("Access denied. This page is for Admin users only.")
    st.stop()

ui.page_header(
    title="Admin Panel",
    subtitle="Manage who can access the system, review login activity, and monitor prediction usage per user.",
    category="Administration",
    badges=[("Admin only", "warn")],
)

users_df = pd.DataFrame(
    [{"Username": u, "Display Name": r["display_name"], "Role": r["role"], "Pages": len(auth.ROLE_PAGES[r["role"]])} for u, r in auth.USERS.items()]
)
events_df = pd.DataFrame(auth.load_events())
hist_df = pd.DataFrame(prediction.load_prediction_history())

logins = int((events_df["action"] == "Login").sum()) if not events_df.empty else 0
failed = int((events_df["action"] == "Failed login").sum()) if not events_df.empty else 0
ui.kpi_row(
    [
        ("Registered Users", f"{len(users_df)}", "Mock accounts (Admin + Staff)"),
        ("Successful Logins", f"{logins:,}", "Since audit log started"),
        ("Failed Logins", f"{failed:,}", "Wrong username or password"),
    ],
    per_row=3,
)

c1, c2 = st.columns(2)
with c1, ui.chart_card("User Accounts & Roles", "Passwords are stored as salted hashes"):
    st.dataframe(users_df, use_container_width=True, hide_index=True)

with c2, ui.chart_card("Predictions per User", "From local prediction history"):
    if hist_df.empty or "username" not in hist_df.columns:
        st.caption("No user-attributed predictions yet. Run one on the Purchase Prediction page.")
    else:
        per_user = hist_df.groupby("username", as_index=False).size().rename(columns={"size": "Predictions"})
        st.dataframe(per_user, use_container_width=True, hide_index=True)

with ui.chart_card("Login / Logout Audit Log", "Most recent 500 events"):
    if events_df.empty:
        st.caption("No events yet.")
    else:
        st.dataframe(events_df, use_container_width=True, hide_index=True)
