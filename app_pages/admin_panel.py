"""
PAGE 7 — Admin Panel (Admin only):
  Tab 1 · Users          : list, search, add, edit (name / role / status / reset password), delete
  Tab 2 · Activity Log   : filterable login / logout audit trail
  Tab 3 · Usage          : predictions per user
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import auth, prediction, ui

ui.inject_css()

if not auth.is_admin():
    st.error("Access denied. This page is for Admin users only.")
    st.stop()

me = auth.current_user()

# =============================================================================
# DATA LOADING
# =============================================================================
users = auth.load_users()
events_df = pd.DataFrame(auth.load_events())
hist_df = pd.DataFrame(prediction.load_prediction_history())


def _last_login(username: str) -> str:
    if events_df.empty:
        return "Never"
    m = events_df[(events_df["username"] == username) & (events_df["action"].str.startswith("Login"))]
    return m["timestamp"].iloc[0] if not m.empty else "Never"


def _pred_count(username: str) -> int:
    if hist_df.empty or "username" not in hist_df.columns:
        return 0
    return int((hist_df["username"] == username).sum())


def _flash() -> None:
    msg = st.session_state.pop("admin_flash", None)
    if msg:
        st.toast(msg, icon=":material/check_circle:")


_flash()

# =============================================================================
# HEADER & KPI CARDS
# =============================================================================
ui.page_header(
    title="Admin Panel",
    subtitle="Manage user accounts, control who can access the system, and review login and prediction activity.",
    category="Administration",
    badges=[("Admin only", "warn")],
)

n_active = sum(1 for r in users.values() if r.get("active", True))
n_admin = sum(1 for r in users.values() if r["role"] == "Admin")
logins = int(events_df["action"].str.startswith("Login").sum()) if not events_df.empty else 0
failed = int((events_df["action"] == "Failed login").sum()) if not events_df.empty else 0

ui.kpi_row(
    [
        ("Total Users", f"{len(users)}", f"{n_admin} Admin · {len(users) - n_admin} Staff"),
        ("Active Accounts", f"{n_active}", f"{len(users) - n_active} disabled"),
        ("Successful Logins", f"{logins:,}", "From the activity log"),
        ("Failed Logins", f"{failed:,}", "Wrong username or password"),
    ],
    per_row=4,
)

tab_users, tab_log, tab_usage = st.tabs([
    ":material/group: Users",
    ":material/history: Activity Log",
    ":material/analytics: Usage",
])

# =============================================================================
# TAB 1 · USER MANAGEMENT
# =============================================================================
with tab_users:
    table_rows = [
        {
            "Username": u,
            "Display Name": r["display_name"],
            "Role": r["role"],
            "Status": "Active" if r.get("active", True) else "Disabled",
            "Created": r.get("created_at", "-"),
            "Last Login": _last_login(u),
            "Predictions": _pred_count(u),
        }
        for u, r in users.items()
    ]
    users_df = pd.DataFrame(table_rows)

    with ui.chart_card("User Accounts", "Search, then use the forms below to add, edit or delete"):
        q = st.text_input("Search users", placeholder="Search by username or name", label_visibility="collapsed")
        view = users_df
        if q:
            mask = users_df["Username"].str.contains(q, case=False) | users_df["Display Name"].str.contains(q, case=False)
            view = users_df[mask]
        st.dataframe(view, use_container_width=True, hide_index=True)

    add_col, edit_col = st.columns(2)

    # ---- ADD USER ----------------------------------------------------------
    with add_col, ui.chart_card("Add New User", "Create a Staff or Admin account"):
        with st.form("add_user_form", clear_on_submit=True):
            a1, a2 = st.columns(2)
            new_username = a1.text_input("Username", placeholder="e.g. sokha")
            new_display = a2.text_input("Display name", placeholder="e.g. Sokha Chan")
            a3, a4 = st.columns(2)
            new_role = a3.selectbox("Role", auth.ROLES, index=1)
            new_pw = a4.text_input("Password", type="password", placeholder="Min. 6 characters")
            add_btn = st.form_submit_button("Create User", icon=":material/person_add:", type="primary", use_container_width=True)
        if add_btn:
            err = auth.create_user(new_username, new_display, new_role, new_pw)
            if err:
                st.error(err)
            else:
                auth.log_event(me["username"], f"Created user '{new_username.strip().lower()}' ({new_role})")
                st.session_state["admin_flash"] = f"User '{new_username.strip().lower()}' created."
                st.rerun()

    # ---- EDIT USER ---------------------------------------------------------
    with edit_col, ui.chart_card("Edit User", "Change name, role, status, or reset the password"):
        target = st.selectbox("Select user", list(users.keys()), key="edit_target")
        rec = users[target]
        with st.form(f"edit_user_form_{target}"):
            e1, e2 = st.columns(2)
            e_display = e1.text_input("Display name", value=rec["display_name"])
            e_role = e2.selectbox("Role", auth.ROLES, index=auth.ROLES.index(rec["role"]))
            e3, e4 = st.columns(2)
            e_active = e3.toggle("Account active", value=rec.get("active", True))
            e_pw = e4.text_input("New password (optional)", type="password", placeholder="Leave blank to keep")
            save_btn = st.form_submit_button("Save Changes", icon=":material/save:", type="primary", use_container_width=True)
        if save_btn:
            err = auth.update_user(target, e_display, e_role, e_active, e_pw)
            if err:
                st.error(err)
            else:
                auth.log_event(me["username"], f"Edited user '{target}'")
                st.session_state["admin_flash"] = f"User '{target}' updated."
                st.rerun()

    # ---- DELETE USER -------------------------------------------------------
    with ui.chart_card("Delete User", "This permanently removes the account and cannot be undone"):
        d1, d2, d3 = st.columns([1.4, 1.2, 1])
        del_target = d1.selectbox("User to delete", list(users.keys()), key="del_target")
        confirm = d2.checkbox(f"I confirm deleting '{del_target}'", key="del_confirm")
        d3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        if d3.button("Delete User", icon=":material/delete:", use_container_width=True, disabled=not confirm):
            err = auth.delete_user(del_target)
            if err:
                st.error(err)
            else:
                auth.log_event(me["username"], f"Deleted user '{del_target}'")
                st.session_state["admin_flash"] = f"User '{del_target}' deleted."
                st.rerun()
        st.caption("Safeguards: you cannot delete your own account or the last active Admin.")

# =============================================================================
# TAB 2 · ACTIVITY LOG
# =============================================================================
with tab_log:
    with ui.chart_card("Login / Logout & Admin Activity", "Most recent 500 events"):
        if events_df.empty:
            st.caption("No events yet.")
        else:
            f1, f2 = st.columns(2)
            f_user = f1.multiselect("Filter by user", sorted(events_df["username"].unique()))
            f_text = f2.text_input("Filter by action", placeholder="e.g. Login, Failed, Deleted")
            view = events_df
            if f_user:
                view = view[view["username"].isin(f_user)]
            if f_text:
                view = view[view["action"].str.contains(f_text, case=False)]
            st.dataframe(view, use_container_width=True, hide_index=True)
            st.download_button(
                "Export Log (CSV)",
                view.to_csv(index=False).encode("utf-8"),
                file_name="activity_log.csv",
                mime="text/csv",
                icon=":material/download:",
            )

# =============================================================================
# TAB 3 · USAGE
# =============================================================================
with tab_usage:
    with ui.chart_card("Predictions per User", "From the local prediction history"):
        if hist_df.empty or "username" not in hist_df.columns:
            st.caption("No user-attributed predictions yet. Run one on the Purchase Prediction page.")
        else:
            per_user = hist_df.groupby("username", as_index=False).size().rename(columns={"size": "Predictions"})
            st.dataframe(per_user, use_container_width=True, hide_index=True)
