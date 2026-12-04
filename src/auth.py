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
import secrets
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

# Users are stored in data/users.json so accounts created in the Admin Panel persist across restarts.
USERS_PATH = Path(__file__).resolve().parent.parent / "data" / "users.json"
ROLES = ["Admin", "Staff"]


def _new_record(password: str, role: str, display_name: str, username: str, active: bool = True) -> dict:
    salt = f"uci-shoppers-{username}-{secrets.token_hex(4)}"
    return {
        "salt": salt,
        "password_hash": _hash_password(password, salt),
        "role": role,
        "display_name": display_name,
        "active": active,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def load_users() -> dict[str, dict]:
    """Load all users from disk; seed the two demo accounts on first run."""
    if USERS_PATH.exists():
        try:
            return json.loads(USERS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    users = {u: _new_record(i["password"], i["role"], i["display_name"], u) for u, i in _RAW_DEMO.items()}
    save_users(users)
    return users


def save_users(users: dict[str, dict]) -> None:
    try:
        USERS_PATH.parent.mkdir(parents=True, exist_ok=True)
        USERS_PATH.write_text(json.dumps(users, indent=2), encoding="utf-8")
    except Exception:
        pass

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
    rec = load_users().get((username or "").strip().lower())
    if rec is None or not rec.get("active", True):
        return None
    candidate = _hash_password(password or "", rec["salt"])
    if not hmac.compare_digest(candidate, rec["password_hash"]):
        return None
    return {"username": (username or "").strip().lower(), "role": rec["role"], "display_name": rec["display_name"]}


# =============================================================================
# 3b. USER MANAGEMENT (used by the Admin Panel): add, edit, reset password, delete
# =============================================================================
def create_user(username: str, display_name: str, role: str, password: str) -> str | None:
    """Create a user. Returns an error message, or None on success."""
    username = (username or "").strip().lower()
    if not username or not username.replace("_", "").replace(".", "").isalnum():
        return "Username may only contain letters, numbers, '_' and '.'."
    if len(password or "") < 6:
        return "Password must be at least 6 characters."
    if role not in ROLES:
        return "Invalid role."
    users = load_users()
    if username in users:
        return f"Username '{username}' already exists."
    users[username] = _new_record(password, role, (display_name or username).strip(), username)
    save_users(users)
    return None


def _active_admins(users: dict[str, dict]) -> list[str]:
    return [u for u, r in users.items() if r["role"] == "Admin" and r.get("active", True)]


def update_user(username: str, display_name: str, role: str, active: bool, new_password: str = "") -> str | None:
    """Edit a user. Blocks removing the last active Admin. Returns an error message or None."""
    users = load_users()
    if username not in users:
        return "User not found."
    if new_password and len(new_password) < 6:
        return "New password must be at least 6 characters."
    was_active_admin = username in _active_admins(users)
    if was_active_admin and (role != "Admin" or not active) and len(_active_admins(users)) <= 1:
        return "You cannot demote or disable the last active Admin."
    rec = users[username]
    rec["display_name"] = (display_name or username).strip()
    rec["role"] = role
    rec["active"] = bool(active)
    if new_password:
        rec["salt"] = f"uci-shoppers-{username}-{secrets.token_hex(4)}"
        rec["password_hash"] = _hash_password(new_password, rec["salt"])
    save_users(users)
    # keep the signed-in session in sync if the admin edited themselves
    me = current_user()
    if me and me["username"] == username:
        st.session_state["auth_user"] = {"username": username, "role": role, "display_name": rec["display_name"]}
    return None


def delete_user(username: str) -> str | None:
    """Delete a user. Blocks deleting yourself or the last active Admin."""
    users = load_users()
    me = current_user()
    if username not in users:
        return "User not found."
    if me and me["username"] == username:
        return "You cannot delete your own account while signed in."
    if username in _active_admins(users) and len(_active_admins(users)) <= 1:
        return "You cannot delete the last active Admin."
    del users[username]
    save_users(users)
    return None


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
    # Hide the sidebar completely (and its toggle) until the user is signed in
    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"],
        div[data-testid="stSidebarCollapsedControl"],
        div[data-testid="collapsedControl"],
        button[data-testid="stExpandSidebarButton"],
        div[data-testid="stSidebarNav"] { display: none !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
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
            def _demo_login(uname: str) -> None:
                """One-click demo login. Re-creates the demo account if it was deleted in the Admin Panel."""
                info = _RAW_DEMO[uname]
                users = load_users()
                if uname not in users:
                    users[uname] = _new_record(info["password"], info["role"], info["display_name"], uname)
                    save_users(users)
                user = authenticate(uname, info["password"])
                if user:
                    st.session_state["auth_user"] = user
                    log_event(user["username"], "Login (Demo)")
                    st.rerun()
                st.error(
                    f"Demo account '{uname}' was changed or disabled in the Admin Panel. "
                    "Sign in with the form above instead."
                )

            d1, d2 = st.columns(2)
            if d1.button("Demo Admin (admin / admin123)", icon=":material/admin_panel_settings:", use_container_width=True):
                _demo_login("admin")
            if d2.button("Demo Staff (staff / staff123)", icon=":material/person:", use_container_width=True):
                _demo_login("staff")


def render_sidebar_badge() -> None:
    """Show one unified account card (avatar, name, role) with a Logout button inside it."""
    user = current_user()
    if not user:
        return
    initial = (user["display_name"][:1] or "U").upper()
    role_color = "#A7C957" if user["role"] == "Admin" else "#8FD3B0"
    with st.sidebar:
        # `key` adds the CSS class .st-key-user_card, styled in src/ui.py
        with st.container(key="user_card"):
            st.markdown(
                f"""
                <div class="uc-row">
                    <div class="uc-avatar">{initial}</div>
                    <div class="uc-info">
                        <div class="uc-label">Signed in as</div>
                        <div class="uc-name">{user['display_name']}</div>
                        <span class="uc-role" style="background:{role_color};">{user['role']}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Logout", icon=":material/logout:", use_container_width=True, key="logout_btn"):
                logout()
                st.rerun()
