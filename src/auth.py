"""
Authentication & Role-Based Access Control (mock login for localhost):
  - Two roles: Admin (all pages + Admin Panel) and Staff (analysis & prediction pages)
  - Passwords are stored as salted PBKDF2-SHA256 hashes (never compared in plain text)
  - Login / logout events are written to a local audit log (temp dir, no file-watcher reruns)

NOTE: This is a MOCK login intended for local demos and classroom projects.
Demo accounts:  admin / admin123   and   staff / staff123
For real deployment, replace DEMO_ACCOUNTS with a database or an identity provider.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st

# =============================================================================
# 1. DEMO ACCOUNTS (mock users) — hashed at import time
# =============================================================================
_ITERATIONS = 120_000


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), _ITERATIONS).hex()


_RAW_DEMO = {
    "admin": {"password": "admin123", "role": "Admin", "display_name": "Long Tola (Admin)"},
    "staff": {"password": "staff123", "role": "Staff", "display_name": "Marketing Staff"},
}

USERS: dict[str, dict] = {}
for _uname, _info in _RAW_DEMO.items():
    _salt = f"uci-shoppers-{_uname}"
    USERS[_uname] = {
        "salt": _salt,
        "password_hash": _hash_password(_info["password"], _salt),
        "role": _info["role"],
        "display_name": _info["display_name"],
    }

# =============================================================================
# 2. ROLE → ALLOWED PAGES (url_path values used in streamlit_app.py)
# =============================================================================
ROLE_PAGES = {
    "Admin": ["dashboard", "dataset_eda", "preprocessing", "purchase_prediction", "session_segmentation", "about", "admin_panel"],
    "Staff": ["dashboard", "dataset_eda", "purchase_prediction", "session_segmentation", "about"],
}

AUDIT_PATH = Path(tempfile.gettempdir()) / "uci_online_shoppers_audit_log.json"


# =============================================================================
# 3. AUTHENTICATION HELPERS
# =============================================================================
def authenticate(username: str, password: str) -> dict | None:
    """Return the user record if credentials are valid, else None."""
    rec = USERS.get((username or "").strip().lower())
    if rec is None:
        return None
    candidate = _hash_password(password or "", rec["salt"])
    if not hmac.compare_digest(candidate, rec["password_hash"]):
        return None
    return {"username": (username or "").strip().lower(), "role": rec["role"], "display_name": rec["display_name"]}


def is_logged_in() -> bool:
    return st.session_state.get("auth_user") is not None


def current_user() -> dict | None:
    return st.session_state.get("auth_user")


def is_admin() -> bool:
    user = current_user()
    return bool(user and user["role"] == "Admin")


def can_access(page_path: str) -> bool:
    user = current_user()
    return bool(user and page_path in ROLE_PAGES.get(user["role"], []))


def logout() -> None:
    user = current_user()
    if user:
        log_event(user["username"], "Logout")
    for key in list(st.session_state.keys()):
        del st.session_state[key]


# =============================================================================
# 4. AUDIT LOG (who logged in / out and when)
# =============================================================================
def load_events() -> list[dict]:
    if not AUDIT_PATH.exists():
        return []
    try:
        return json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def log_event(username: str, action: str) -> None:
    events = load_events()
    events.insert(0, {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "username": username,
        "action": action,
    })
    try:
        AUDIT_PATH.write_text(json.dumps(events[:500], indent=2), encoding="utf-8")
    except Exception:
        pass


# =============================================================================
# 5. LOGIN PAGE UI
# =============================================================================
def render_login_page() -> None:
    _, mid, _ = st.columns([0.9, 1.4, 0.9])
    with mid:
        st.markdown("<div style='height:1.8rem'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                """
                <div style="background:linear-gradient(135deg,#153E2D 0%,#2F855A 100%);
                            border-radius:14px;padding:1.4rem 1.5rem;margin-bottom:1.1rem;color:#FFFFFF;">
                    <div style="font-size:0.72rem;font-weight:700;letter-spacing:0.08em;
                                text-transform:uppercase;color:#A7C957;margin-bottom:0.25rem;">
                        UCI Online Shoppers ML Platform
                    </div>
                    <div style="font-size:1.55rem;font-weight:800;line-height:1.2;color:#FFFFFF;">
                        Welcome Back
                    </div>
                    <div style="font-size:0.86rem;opacity:0.9;margin-top:0.35rem;color:#ECF4EE;">
                        Sign in to access Customer Purchase Analytics, Prediction &amp; Segmentation.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.form("login_form", clear_on_submit=False):
                username = st.text_input("Username", placeholder="Enter username (admin or staff)")
                password = st.text_input("Password", type="password", placeholder="Enter password")
                submitted = st.form_submit_button("Sign In", icon=":material/login:", type="primary", use_container_width=True)
            if submitted:
                user = authenticate(username, password)
                if user:
                    st.session_state["auth_user"] = user
                    log_event(user["username"], "Login")
                    st.rerun()
                else:
                    log_event((username or "unknown").strip().lower() or "unknown", "Failed login")
                    st.error("Invalid username or password.")

            st.markdown(
                "<div style='text-align:center;font-size:0.78rem;color:#5C6F68;margin:0.65rem 0 0.45rem;"
                "font-weight:600;text-transform:uppercase;letter-spacing:0.06em;'>Quick Localhost Demo Login</div>",
                unsafe_allow_html=True,
            )
            d1, d2 = st.columns(2)
            if d1.button("Demo Admin (admin / admin123)", icon=":material/admin_panel_settings:", use_container_width=True):
                user = authenticate("admin", "admin123")
                if user:
                    st.session_state["auth_user"] = user
                    log_event(user["username"], "Login (Demo)")
                    st.rerun()
            if d2.button("Demo Staff (staff / staff123)", icon=":material/person:", use_container_width=True):
                user = authenticate("staff", "staff123")
                if user:
                    st.session_state["auth_user"] = user
                    log_event(user["username"], "Login (Demo)")
                    st.rerun()


def render_sidebar_badge() -> None:
    """Show the signed-in user and a Logout button in the sidebar."""
    user = current_user()
    if not user:
        return
    with st.sidebar:
        st.markdown(
            f"<div class='side-panel'><b>Signed in as</b><br>"
            f"<span style='opacity:0.88'>{user['display_name']} · {user['role']}</span></div>",
            unsafe_allow_html=True,
        )
        if st.button("Logout", icon=":material/logout:", use_container_width=True, key="logout_btn"):
            logout()
            st.rerun()
