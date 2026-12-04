"""
PAGE 7 — Admin Panel (Admin only):
  Tab 1 · Users          : list, search, add, edit (name / role / status / reset password), delete
  Tab 2 · Activity Log   : filterable login / logout audit trail
  Tab 3 · Usage          : predictions per user
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src import auth, prediction, ui

# =============================================================================
# 1. PAGE ACCESS GUARD (ADMIN ONLY)
# =============================================================================
ui.inject_css()

# Custom red liquid-glass styling for the Delete User button (normal, hover, onHold/active, disabled)
st.markdown(
    """
    <style>
    .st-key-delete_user_btn button {
        background: linear-gradient(145deg, rgba(220, 53, 69, 0.88), rgba(176, 42, 55, 0.78)) !important;
        -webkit-backdrop-filter: blur(14px) saturate(160%);
        backdrop-filter: blur(14px) saturate(160%);
        border: 1px solid rgba(255, 255, 255, 0.45) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border-radius: 14px !important;
        box-shadow:
            0 10px 22px -8px rgba(192, 57, 43, 0.55),
            inset 0 1.5px 0 rgba(255, 255, 255, 0.42),
            inset 0 -2px 4px rgba(0, 0, 0, 0.14) !important;
        transition: all 0.16s cubic-bezier(.2,.8,.2,1) !important;
    }
    .st-key-delete_user_btn button:hover:not(:disabled) {
        background: linear-gradient(145deg, rgba(231, 76, 60, 0.96), rgba(192, 57, 43, 0.88)) !important;
        border-color: rgba(255, 255, 255, 0.70) !important;
        transform: translateY(-2px);
        box-shadow:
            0 14px 28px -8px rgba(192, 57, 43, 0.68),
            inset 0 1.5px 0 rgba(255, 255, 255, 0.55) !important;
    }
    /* OnHold / Pressed state */
    .st-key-delete_user_btn button:active:not(:disabled) {
        background: linear-gradient(145deg, rgba(146, 43, 33, 0.95), rgba(120, 30, 22, 0.92)) !important;
        border-color: rgba(255, 180, 180, 0.55) !important;
        transform: scale(0.965);
        box-shadow:
            inset 0 3px 10px rgba(0, 0, 0, 0.38),
            0 0 0 3px rgba(220, 53, 69, 0.25) !important;
        transition-duration: 0.06s !important;
    }
    .st-key-delete_user_btn button:disabled {
        background: linear-gradient(145deg, rgba(220, 53, 69, 0.28), rgba(176, 42, 55, 0.20)) !important;
        border-color: rgba(220, 53, 69, 0.25) !important;
        color: rgba(146, 43, 33, 0.70) !important;
        box-shadow: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Conditional check: stop non-admin users from viewing this page
if not auth.is_admin():
    st.error("Access denied. This page is for Admin users only.")
    st.stop()

# Data structure: dictionary holding the currently signed-in user's session info
me = auth.current_user()

# =============================================================================
# 2. DATA LOADING (DICTIONARIES & PANDAS DATAFRAMES)
# =============================================================================
# `users` is a nested dictionary: {username: {role, display_name, active, ...}}
users = auth.load_users()
# `events_df` and `hist_df` are Pandas DataFrames built from list[dict] JSON logs
events_df = pd.DataFrame(auth.load_events())
hist_df = pd.DataFrame(prediction.load_prediction_history())


# =============================================================================
# 3. HELPER FUNCTIONS
# =============================================================================
def _last_login(username: str) -> str:
    """Return the most recent login timestamp for a given username."""
    if events_df.empty:
        return "Never"
    # Boolean mask filtering DataFrame rows for matching user + Login action
    m = events_df[(events_df["username"] == username) & (events_df["action"].str.startswith("Login"))]
    return m["timestamp"].iloc[0] if not m.empty else "Never"


def _pred_count(username: str) -> int:
    """Count how many predictions a user has run."""
    if hist_df.empty or "username" not in hist_df.columns:
        return 0
    return int((hist_df["username"] == username).sum())


def _flash() -> None:
    """Show one-time toast notification stored in st.session_state."""
    msg = st.session_state.pop("admin_flash", None)
    if msg:
        st.toast(msg, icon=":material/check_circle:")


_flash()

# =============================================================================
# 4. HEADER & KPI SUMMARY CARDS
# =============================================================================
ui.page_header(
    title="Admin Panel",
    subtitle="Manage user accounts, control who can access the system, and review login and prediction activity.",
    category="Administration",
    badges=[("Admin only", "warn")],
)

# Generator loops over `users.values()` to count active accounts and Admin roles
n_active = sum(1 for r in users.values() if r.get("active", True))
n_admin = sum(1 for r in users.values() if r["role"] == "Admin")
logins = int(events_df["action"].str.startswith("Login").sum()) if not events_df.empty else 0
failed = int((events_df["action"] == "Failed login").sum()) if not events_df.empty else 0

# List of tuples passed to `ui.kpi_row` to render 4 KPI cards in one row
ui.kpi_row(
    [
        ("Total Users", f"{len(users)}", f"{n_admin} Admin · {len(users) - n_admin} Staff"),
        ("Active Accounts", f"{n_active}", f"{len(users) - n_active} disabled"),
        ("Successful Logins", f"{logins:,}", "From the activity log"),
        ("Failed Logins", f"{failed:,}", "Wrong username or password"),
    ],
    per_row=4,
)

# =============================================================================
# 5. MAIN TABS (USERS · ACTIVITY LOG · USAGE)
# =============================================================================
tab_users, tab_log, tab_usage = st.tabs([
    ":material/group: Users",
    ":material/history: Activity Log",
    ":material/analytics: Usage",
])

# =============================================================================
# TAB 1 · USER MANAGEMENT (READ, SEARCH, CREATE, UPDATE, DELETE)
# =============================================================================
with tab_users:
    # Loop (list comprehension) converting the `users` dictionary into a list of row dicts for DataFrame display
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
        # Conditional filter: narrow rows if the search box is non-empty
        if q:
            mask = users_df["Username"].str.contains(q, case=False) | users_df["Display Name"].str.contains(q, case=False)
            view = users_df[mask]
        st.dataframe(view, use_container_width=True, hide_index=True)

    add_col, edit_col = st.columns(2)

    # ---- CREATE (ADD NEW USER FORM) ----------------------------------------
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

    # ---- UPDATE (EDIT EXISTING USER FORM) ----------------------------------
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

    # ---- DELETE (CHECKBOX CONFIRMATION + RED DELETE BUTTON) ----------------
    with ui.chart_card("Delete User", "This permanently removes the account and cannot be undone"):
        d1, d2, d3 = st.columns([1.4, 1.2, 1])
        del_target = d1.selectbox("User to delete", list(users.keys()), key="del_target")
        confirm = d2.checkbox(f"I confirm deleting '{del_target}'", key="del_confirm")
        d3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        if d3.button("Delete User", icon=":material/delete:", use_container_width=True, disabled=not confirm, key="delete_user_btn"):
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

            if not view.empty:
                act_counts = (
                    view.groupby(["action", "username"], as_index=False)
                    .size()
                    .rename(columns={"size": "Count"})
                )
                fig_act = px.bar(
                    act_counts,
                    x="action",
                    y="Count",
                    color="username",
                    barmode="stack",
                    text="Count",
                    color_discrete_sequence=ui.PLOTLY_COLORWAY,
                    labels={"action": "Action", "Count": "Event Count", "username": "User"},
                )
                fig_act.update_traces(textposition="inside")
                ui.apply_plotly_theme(fig_act, height=280)
                st.plotly_chart(fig_act, use_container_width=True)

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
            per_user = (
                hist_df.groupby("username", as_index=False)
                .size()
                .rename(columns={"size": "Predictions"})
                .sort_values("Predictions", ascending=True)
            )
            u_c1, u_c2 = st.columns([1.4, 1])
            with u_c1:
                fig_use = px.bar(
                    per_user,
                    x="Predictions",
                    y="username",
                    orientation="h",
                    text="Predictions",
                    color_discrete_sequence=["#2F855A"],
                    labels={"Predictions": "Total Predictions", "username": "User"},
                )
                fig_use.update_traces(textposition="outside")
                ui.apply_plotly_theme(fig_use, height=280)
                fig_use.update_xaxes(range=[0, max(int(per_user["Predictions"].max()) * 1.2, 3)])
                st.plotly_chart(fig_use, use_container_width=True)
            with u_c2:
                st.dataframe(
                    per_user.sort_values("Predictions", ascending=False),
                    use_container_width=True,
                    hide_index=True,
                )
