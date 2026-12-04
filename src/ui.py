"""
Design System & Reusable Native UI Helpers for the Streamlit Application.

Color Palette (Section 9):
  - Forest Green : #153E2D
  - Primary Green: #2F855A
  - Accent Green : #A7C957
  - Background   : #F3F7F3
  - White        : #FFFFFF
  - Text         : #263238
"""
from __future__ import annotations

import html
from contextlib import contextmanager

import streamlit as st

COLORS = {
    "forest": "#153E2D",
    "primary": "#2F855A",
    "accent": "#A7C957",
    "background": "#F3F7F3",
    "white": "#FFFFFF",
    "text": "#263238",
    "muted": "#5C6F68",
    "border": "#D8E4DC",
    "warning": "#D69E2E",
    "danger": "#C0392B",
}
C = COLORS

PLOTLY_COLORWAY = ["#2F855A", "#153E2D", "#A7C957", "#D69E2E", "#3B7A57", "#607D8B", "#8FBC8F"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp {{
    font-family: 'Plus Jakarta Sans', 'Inter', system-ui, -apple-system, sans-serif;
    color: {C['text']};
}}
.stApp {{
    background:
        radial-gradient(900px 520px at 8% 4%, rgba(167, 201, 87, 0.38), transparent 60%),
        radial-gradient(800px 560px at 96% 10%, rgba(47, 133, 90, 0.30), transparent 60%),
        radial-gradient(900px 640px at 70% 100%, rgba(120, 190, 210, 0.28), transparent 60%),
        radial-gradient(700px 500px at 0% 90%, rgba(21, 62, 45, 0.16), transparent 60%),
        linear-gradient(160deg, #EAF4EC 0%, #F3F8F4 50%, #E6F0EA 100%);
    background-attachment: fixed;
}}
header[data-testid="stHeader"] {{
    background: transparent !important;
}}
[data-testid="stDeployButton"],
[data-testid="stMainMenu"],
#MainMenu {{
    display: none !important;
}}
.block-container {{
    padding-top: 1.5rem !important;
    padding-left: clamp(1rem, 2.5vw, 2.4rem) !important;
    padding-right: clamp(1rem, 2.5vw, 2.4rem) !important;
    padding-bottom: 3rem !important;
    max-width: 100% !important;
}}

/* Sidebar Styling — light frosted glass (macOS-style) */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, rgba(255,255,255,0.68) 0%, rgba(232,244,236,0.58) 100%);
    -webkit-backdrop-filter: blur(32px) saturate(190%);
    backdrop-filter: blur(32px) saturate(190%);
    border-right: 1px solid rgba(255,255,255,0.85);
    box-shadow: 8px 0 32px -12px rgba(21, 62, 45, 0.18), inset -1px 0 0 rgba(21,62,45,0.04);
}}
section[data-testid="stSidebar"] * {{ color: {C['text']}; }}
section[data-testid="stSidebar"] hr {{ border-color: rgba(21,62,45,0.10); }}

/* Sidebar buttons (Logout etc.): white glass pill */
section[data-testid="stSidebar"] button {{
    background: linear-gradient(145deg, rgba(255,255,255,0.92), rgba(255,255,255,0.60)) !important;
    border: 1px solid rgba(255,255,255,0.95) !important;
    color: {C['forest']} !important;
    border-radius: 14px !important;
    font-weight: 700 !important;
    box-shadow: 0 6px 14px -8px rgba(21,62,45,0.35), inset 0 1px 0 #FFFFFF !important;
    transition: all 0.18s cubic-bezier(.2,.8,.2,1) !important;
}}
section[data-testid="stSidebar"] button * {{ color: {C['forest']} !important; }}
section[data-testid="stSidebar"] button:hover {{
    background: linear-gradient(145deg, #FFFFFF, rgba(231,243,235,0.85)) !important;
    border-color: rgba(47,133,90,0.45) !important;
    transform: translateY(-1px);
    box-shadow: 0 10px 20px -8px rgba(21,62,45,0.40), inset 0 1px 0 #FFFFFF !important;
}}
section[data-testid="stSidebar"] button:active {{
    background: linear-gradient(145deg, rgba(47,133,90,0.22), rgba(47,133,90,0.12)) !important;
    border-color: rgba(47,133,90,0.55) !important;
    transform: scale(0.97);
    box-shadow: inset 0 3px 8px rgba(21,62,45,0.22) !important;
    transition-duration: 0.06s !important;
}}

/* Categorized Native Sidebar Navigation with Vector Brand Icon */
section[data-testid="stSidebar"] [data-testid="stSidebarNav"]::before {{
    content: "Online Shoppers ML";
    display: block;
    font-weight: 800;
    font-size: 1.08rem;
    letter-spacing: -0.01em;
    color: {C['forest']};
    padding: 1.05rem 1rem 0.85rem 3.15rem;
    margin: 0.25rem 0.5rem 0.5rem;
    border-bottom: 1px solid rgba(21,62,45,0.10);
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='32' height='32' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='9' fill='%232F855A'/%3E%3Cpath d='M11 12V10a5 5 0 0 1 10 0v2h3a1 1 0 0 1 1 1v11a3 3 0 0 1-3 3H10a3 3 0 0 1-3-3V13a1 1 0 0 1 1-1h3zm2 0h6v-2a3 3 0 0 0-6 0v2z' fill='%23FFFFFF'/%3E%3C/svg%3E");
    background-repeat: no-repeat;
    background-position: 0.55rem 0.75rem;
    background-size: 30px 30px;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"],
section[data-testid="stSidebar"] [data-testid="stSidebarNavItems"] > div > span {{
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-size: 0.68rem !important;
    font-weight: 700 !important;
    color: {C['primary']} !important;
    opacity: 1 !important;
}}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {{
    border-radius: 14px;
    margin: 3px 8px;
    padding: 0.55rem 0.8rem;
    border: 1px solid transparent;
    background: transparent;
    transition: background 0.18s ease, transform 0.15s cubic-bezier(.2,.8,.2,1), box-shadow 0.18s ease, border-color 0.18s ease;
}}
/* NORMAL → HOVER: white frosted pill */
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {{
    background: linear-gradient(145deg, rgba(255,255,255,0.90), rgba(255,255,255,0.55));
    border-color: rgba(255,255,255,0.95);
    transform: translateX(3px);
    box-shadow: 0 8px 18px -10px rgba(21,62,45,0.40), inset 0 1px 0 #FFFFFF;
}}
/* CLICK / HOLD (pressed): tinted green, pushed in */
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:active {{
    background: linear-gradient(145deg, rgba(47,133,90,0.26), rgba(47,133,90,0.14));
    border-color: rgba(47,133,90,0.50);
    transform: scale(0.965);
    box-shadow: inset 0 3px 8px rgba(21,62,45,0.22);
    transition-duration: 0.06s;
}}
/* SELECTED (current page): solid green glass with white text */
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] {{
    background: linear-gradient(145deg, #3A9B6A 0%, {C['primary']} 55%, #25704A 100%) !important;
    border-color: rgba(255,255,255,0.55) !important;
    box-shadow: 0 10px 20px -8px rgba(47,133,90,0.65), inset 0 1.5px 0 rgba(255,255,255,0.45), inset 0 -2px 4px rgba(0,0,0,0.12);
}}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"],
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] * {{
    color: #FFFFFF !important;
    font-weight: 700;
}}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"]:hover {{
    transform: translateX(0);
}}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"]:active {{
    transform: scale(0.97);
}}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:focus-visible {{
    outline: 2px solid {C['primary']};
    outline-offset: 2px;
}}

.side-panel {{
    font-size: 0.80rem;
    line-height: 1.55;
    background: linear-gradient(145deg, rgba(255,255,255,0.85), rgba(255,255,255,0.50));
    border: 1px solid rgba(255,255,255,0.95);
    border-radius: 16px;
    padding: 0.8rem 0.95rem;
    margin: 0;
    box-shadow: 0 8px 18px -12px rgba(21,62,45,0.35), inset 0 1px 0 #FFFFFF;
}}
.side-panel, .side-panel * {{ color: {C['text']} !important; }}
.side-panel b {{ color: {C['forest']} !important; }}

/* Unified account card (avatar + name + role + Logout) */
.st-key-user_card {{
    background: linear-gradient(145deg, rgba(255,255,255,0.88), rgba(255,255,255,0.52));
    border: 1px solid rgba(255,255,255,0.95);
    border-radius: 18px;
    padding: 0.9rem 0.9rem 0.8rem;
    margin-top: 0.75rem;
    box-shadow: 0 12px 24px -14px rgba(21,62,45,0.40), inset 0 1.5px 0 #FFFFFF;
}}
.st-key-user_card .uc-row {{ display: flex; align-items: center; gap: 0.75rem; }}
.st-key-user_card .uc-avatar {{
    width: 42px; height: 42px; min-width: 42px;
    border-radius: 50%;
    background: linear-gradient(145deg, #3A9B6A, {C['forest']});
    color: #FFFFFF !important;
    font-weight: 800; font-size: 1.1rem;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 6px 12px -4px rgba(21,62,45,0.5), inset 0 1px 0 rgba(255,255,255,0.4);
}}
.st-key-user_card .uc-label {{
    font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.07em; opacity: 0.7;
}}
.st-key-user_card .uc-name {{ font-weight: 700; font-size: 0.95rem; line-height: 1.25; color: {C['forest']}; }}
.st-key-user_card .uc-role {{
    display: inline-block; margin-top: 0.25rem;
    padding: 0.08rem 0.6rem; border-radius: 999px;
    font-size: 0.7rem; font-weight: 700; color: {C['forest']} !important;
}}
/* Sidebar Logout Button — soft rose glass -> red liquid glass on hover/hold */
section[data-testid="stSidebar"] .st-key-logout_btn button {{
    background: linear-gradient(145deg, rgba(255, 240, 242, 0.85), rgba(255, 224, 228, 0.58)) !important;
    border: 1px solid rgba(220, 53, 69, 0.28) !important;
    color: #B02A37 !important;
    border-radius: 14px !important;
    font-weight: 700 !important;
    box-shadow: 0 6px 14px -8px rgba(176, 42, 55, 0.25), inset 0 1px 0 rgba(255,255,255,0.9) !important;
    transition: all 0.16s cubic-bezier(.2,.8,.2,1) !important;
}}
section[data-testid="stSidebar"] .st-key-logout_btn button * {{ color: #B02A37 !important; }}
section[data-testid="stSidebar"] .st-key-logout_btn button:hover {{
    background: linear-gradient(145deg, rgba(220, 53, 69, 0.90), rgba(176, 42, 55, 0.82)) !important;
    border-color: rgba(255, 255, 255, 0.55) !important;
    color: #FFFFFF !important;
    transform: translateY(-1px);
    box-shadow: 0 10px 20px -8px rgba(192, 57, 43, 0.55), inset 0 1.5px 0 rgba(255,255,255,0.45) !important;
}}
section[data-testid="stSidebar"] .st-key-logout_btn button:hover * {{ color: #FFFFFF !important; }}
section[data-testid="stSidebar"] .st-key-logout_btn button:active {{
    background: linear-gradient(145deg, rgba(146, 43, 33, 0.95), rgba(120, 30, 22, 0.92)) !important;
    border-color: rgba(255, 180, 180, 0.55) !important;
    color: #FFFFFF !important;
    transform: scale(0.965);
    box-shadow: inset 0 3px 10px rgba(0,0,0,0.35), 0 0 0 3px rgba(220, 53, 69, 0.22) !important;
    transition-duration: 0.06s !important;
}}
section[data-testid="stSidebar"] .st-key-logout_btn button:active * {{ color: #FFFFFF !important; }}

/* Sticky Frosted-Glass Top Navbar (applied to outer Streamlit container so it sticks on body scroll) */
div[data-testid="stElementContainer"]:has(.glass-navbar),
div[data-testid="element-container"]:has(.glass-navbar) {{
    position: sticky !important;
    top: 0.65rem !important;
    z-index: 999 !important;
}}
.glass-navbar {{
    position: relative;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.8rem;
    flex-wrap: wrap;
    background: linear-gradient(135deg, rgba(255,255,255,0.82) 0%, rgba(246,251,247,0.66) 100%);
    -webkit-backdrop-filter: blur(22px) saturate(180%);
    backdrop-filter: blur(22px) saturate(180%);
    border: 1px solid rgba(255,255,255,0.92);
    border-radius: 18px;
    padding: 0.65rem 1.2rem;
    margin-bottom: 1rem;
    box-shadow:
        0 12px 28px -10px rgba(21, 62, 45, 0.18),
        0 2px 6px rgba(21, 62, 45, 0.05),
        inset 0 1.5px 0 rgba(255,255,255,0.98);
}}
.glass-navbar .gn-left {{
    display: flex;
    align-items: center;
    gap: 0.55rem;
    flex-wrap: wrap;
    font-size: 0.85rem;
    color: {C['muted']};
}}
.glass-navbar .gn-brand {{
    font-weight: 800;
    color: {C['forest']};
    letter-spacing: -0.01em;
}}
.glass-navbar .gn-sep {{ opacity: 0.45; }}
.glass-navbar .gn-sec {{ font-weight: 500; color: {C['muted']}; }}
.glass-navbar .gn-active {{
    font-weight: 700;
    color: #FFFFFF;
    background: linear-gradient(145deg, #3A9B6A, {C['primary']});
    border: 1px solid rgba(255,255,255,0.45);
    padding: 0.2rem 0.85rem;
    border-radius: 999px;
    box-shadow: 0 6px 14px -6px rgba(47, 133, 90, 0.65), inset 0 1px 0 rgba(255,255,255,0.4);
}}
.glass-navbar .gn-user {{
    font-size: 0.78rem;
    font-weight: 700;
    color: {C['forest']};
    background: rgba(255,255,255,0.78);
    border: 1px solid rgba(255,255,255,0.95);
    padding: 0.22rem 0.8rem;
    border-radius: 999px;
    box-shadow: 0 2px 6px rgba(21, 62, 45, 0.08), inset 0 1px 0 #FFFFFF;
}}

/* Consistent Page Header Card — liquid glass */
.page-header {{
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, rgba(255,255,255,0.72) 0%, rgba(255,255,255,0.38) 100%);
    -webkit-backdrop-filter: blur(24px) saturate(180%);
    backdrop-filter: blur(24px) saturate(180%);
    border: 1px solid rgba(255,255,255,0.75);
    border-radius: 24px;
    padding: 1.4rem 1.7rem;
    margin-bottom: 1.25rem;
    box-shadow:
        0 18px 40px -12px rgba(21, 62, 45, 0.22),
        0 2px 6px rgba(21, 62, 45, 0.06),
        inset 0 1.5px 0 rgba(255,255,255,0.95),
        inset 0 -1px 0 rgba(21, 62, 45, 0.06);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    flex-wrap: wrap;
}}
.page-header::before {{
    content: "";
    position: absolute;
    top: -60%; left: -10%;
    width: 55%; height: 220%;
    background: linear-gradient(105deg, rgba(255,255,255,0.55), rgba(255,255,255,0) 60%);
    transform: rotate(8deg);
    pointer-events: none;
}}
.page-header .ph-cat {{
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: {C['primary']};
    margin-bottom: 0.25rem;
}}
.page-header h1 {{
    font-size: clamp(1.38rem, 2.1vw, 1.85rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    color: {C['forest']};
    margin: 0;
    padding: 0;
    line-height: 1.18;
}}
.page-header p {{
    color: {C['muted']};
    margin: 0.38rem 0 0;
    font-size: 0.93rem;
    max-width: 960px;
}}
.page-header .badges {{
    display: flex;
    gap: 0.45rem;
    flex-wrap: wrap;
    align-items: center;
}}

/* KPI Cards — 3D liquid glass tiles */
.kpi {{
    position: relative;
    overflow: hidden;
    background: linear-gradient(145deg, rgba(255,255,255,0.78) 0%, rgba(255,255,255,0.40) 100%);
    -webkit-backdrop-filter: blur(22px) saturate(180%);
    backdrop-filter: blur(22px) saturate(180%);
    border: 1px solid rgba(255,255,255,0.8);
    border-radius: 22px;
    padding: 1.1rem 1.3rem;
    box-shadow:
        0 16px 32px -14px rgba(21, 62, 45, 0.28),
        0 3px 8px rgba(21, 62, 45, 0.06),
        inset 0 1.5px 0 rgba(255,255,255,0.95),
        inset 0 -2px 6px rgba(47, 133, 90, 0.08);
    height: 100%;
    margin-bottom: 0.8rem;
    transition: transform 0.25s cubic-bezier(.2,.8,.2,1), box-shadow 0.25s ease;
}}
.kpi::before {{
    content: "";
    position: absolute;
    top: -40%; right: -25%;
    width: 70%; height: 140%;
    background: radial-gradient(circle, rgba(167, 201, 87, 0.40), transparent 65%);
    pointer-events: none;
}}
.kpi::after {{
    content: "";
    position: absolute;
    left: 0; top: 0; right: 0; height: 46%;
    background: linear-gradient(180deg, rgba(255,255,255,0.55), rgba(255,255,255,0));
    border-radius: 22px 22px 0 0;
    pointer-events: none;
}}
.kpi:hover {{
    transform: translateY(-4px) scale(1.012);
    box-shadow:
        0 24px 44px -14px rgba(21, 62, 45, 0.34),
        0 4px 10px rgba(21, 62, 45, 0.08),
        inset 0 1.5px 0 rgba(255,255,255,1),
        inset 0 -2px 6px rgba(47, 133, 90, 0.10);
}}
.kpi .l, .kpi .v, .kpi .h {{ position: relative; z-index: 1; }}
.kpi .l {{
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: {C['muted']};
}}
.kpi .v {{
    font-size: clamp(1.32rem, 1.85vw, 1.75rem);
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    color: {C['forest']};
    margin-top: 0.22rem;
    line-height: 1.18;
}}
.kpi .h {{
    font-size: 0.78rem;
    color: {C['muted']};
    margin-top: 0.25rem;
}}

/* Containers & Chart Cards — frosted glass panels */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: linear-gradient(145deg, rgba(255,255,255,0.74) 0%, rgba(255,255,255,0.46) 100%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(170%);
    backdrop-filter: blur(22px) saturate(170%);
    border-radius: 24px !important;
    border: 1px solid rgba(255,255,255,0.78) !important;
    box-shadow:
        0 18px 38px -16px rgba(21, 62, 45, 0.26),
        0 2px 6px rgba(21, 62, 45, 0.05),
        inset 0 1.5px 0 rgba(255,255,255,0.95),
        inset 0 -1px 0 rgba(21, 62, 45, 0.05);
    transition: transform 0.25s cubic-bezier(.2,.8,.2,1), box-shadow 0.25s ease;
}}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {{
    box-shadow:
        0 26px 48px -16px rgba(21, 62, 45, 0.32),
        0 3px 8px rgba(21, 62, 45, 0.07),
        inset 0 1.5px 0 rgba(255,255,255,1),
        inset 0 -1px 0 rgba(21, 62, 45, 0.05);
}}
div[data-testid="stMetric"] {{
    background: {C['white']};
    border: 1px solid {C['border']};
    border-radius: 16px;
    padding: 0.95rem 1.1rem;
    box-shadow: 0 4px 14px rgba(21, 62, 45, 0.05);
}}
.card-title {{
    font-weight: 700;
    color: {C['forest']};
    font-size: 1.05rem;
    letter-spacing: -0.01em;
    margin-bottom: 0.12rem;
}}
.card-sub {{
    color: {C['muted']};
    font-size: 0.83rem;
    margin-bottom: 0.6rem;
}}

/* Modern Pill Tabs */
div[data-baseweb="tab-list"] {{
    background: #E7F0EA;
    padding: 0.35rem;
    border-radius: 14px;
    gap: 0.35rem;
    border: 1px solid {C['border']};
    margin-bottom: 0.75rem;
}}
button[data-baseweb="tab"] {{
    border-radius: 10px !important;
    padding: 0.5rem 1rem !important;
    font-weight: 600 !important;
    color: {C['forest']} !important;
    transition: all 0.15s ease !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    background: {C['primary']} !important;
    color: #FFFFFF !important;
    box-shadow: 0 3px 10px rgba(47, 133, 90, 0.28) !important;
}}
div[data-baseweb="tab-highlight"] {{
    display: none !important;
}}

/* Status Badges */
.badge {{
    display: inline-block;
    padding: 0.2rem 0.72rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
}}
.badge.ok {{ background: #DDF3E4; color: #153E2D !important; }}
.badge.warn {{ background: #FBF0D0; color: #8A5B00 !important; }}
.badge.info {{ background: #E3EEF4; color: #1E4D63 !important; }}
.badge.neutral {{ background: #E8EEE9; color: #354A3F !important; }}

/* Prediction Banner */
.pred-banner {{
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    color: #FFFFFF !important;
    margin-bottom: 0.85rem;
    box-shadow: 0 6px 16px rgba(21,62,45,0.14);
}}
.pred-banner * {{ color: #FFFFFF !important; }}
.pred-banner.pos {{ background: linear-gradient(135deg, {C['forest']}, {C['primary']}); }}
.pred-banner.neg {{ background: linear-gradient(135deg, #37474F, #607D8B); }}
.pred-banner .lab {{ font-size: 0.74rem; opacity: 0.9; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; }}
.pred-banner .big {{ font-size: 1.75rem; font-weight: 700; margin: 0.2rem 0; }}
.pred-banner .prob {{ font-size: 1.02rem; opacity: 0.95; }}

/* Info / Warning Callouts & Empty States */
.note {{
    background: #EBF4ED;
    border-left: 4px solid {C['primary']};
    padding: 0.75rem 1rem;
    border-radius: 10px;
    font-size: 0.87rem;
    color: {C['text']};
    margin: 0.45rem 0 0.85rem;
}}
.warnbox {{
    background: #FFF7E0;
    border-left: 4px solid {C['warning']};
    padding: 0.75rem 1rem;
    border-radius: 10px;
    font-size: 0.87rem;
    color: {C['text']};
    margin: 0.45rem 0 0.85rem;
}}
.empty {{
    text-align: center;
    padding: 2.2rem 1rem;
    border: 1.5px dashed {C['border']};
    border-radius: 16px;
    background: {C['white']};
}}
.empty .ic {{ font-size: 2.1rem; }}
.empty .tt {{ font-weight: 700; color: {C['forest']}; margin-top: 0.3rem; font-size: 1.05rem; }}
.empty .tx {{ color: {C['muted']}; font-size: 0.88rem; max-width: 600px; margin: 0.3rem auto 0; }}

button[kind="primary"] {{
    background: {C['primary']} !important;
    border-color: {C['primary']} !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}}
button[kind="primary"]:hover {{
    background: {C['forest']} !important;
    border-color: {C['forest']} !important;
}}

/* Responsive Tablet & Mobile Breakpoints */
@media (max-width: 1100px) {{
    div[data-testid="stHorizontalBlock"] {{
        flex-wrap: wrap !important;
        gap: 0.75rem !important;
    }}
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
        flex: 1 1 46% !important;
        min-width: 240px !important;
    }}
}}
@media (max-width: 768px) {{
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
        flex: 1 1 100% !important;
        min-width: 100% !important;
    }}
}}
</style>
"""


# =============================================================================
# 2. REUSABLE UI HELPER FUNCTIONS (PAGE HEADERS, KPI CARDS, CHART CARDS, NOTES)
# =============================================================================
def inject_css() -> None:
    """Inject the Forest Green design system CSS into the current Streamlit page."""
    st.markdown(CSS, unsafe_allow_html=True)


def esc(val) -> str:
    """HTML-escape any dynamic string before rendering inside custom HTML cards."""
    return html.escape(str(val))


def badge(text: str, kind: str = "neutral") -> str:
    """Render a pill-shaped status badge ('ok', 'warn', 'info', or 'neutral')."""
    return f'<span class="badge {kind}">{esc(text)}</span>'


def page_header(
    title: str,
    subtitle: str = "",
    category: str = "UCI Online Shoppers Analytics",
    badges: list[tuple[str, str]] | None = None,
) -> None:
    b_html = "".join(badge(t, k) for t, k in (badges or []))
    b_wrap = f'<div class="badges">{b_html}</div>' if b_html else ""
    st.markdown(
        f'<div class="page-header">'
        f'<div><div class="ph-cat">{esc(category)}</div>'
        f'<h1>{esc(title)}</h1>'
        + (f"<p>{esc(subtitle)}</p>" if subtitle else "")
        + f"</div>{b_wrap}</div>",
        unsafe_allow_html=True,
    )


def kpi_row(items: list[tuple[str, str, str]], per_row: int = 3) -> None:
    """Render styled KPI cards: items = [(label, value, hint), ...]."""
    for i in range(0, len(items), per_row):
        chunk = items[i : i + per_row]
        cols = st.columns(len(chunk))
        for col, (label, value, hint) in zip(cols, chunk):
            col.markdown(
                f'<div class="kpi"><div class="l">{esc(label)}</div>'
                f'<div class="v">{esc(value)}</div>'
                f'<div class="h">{esc(hint)}</div></div>',
                unsafe_allow_html=True,
            )


@contextmanager
def chart_card(title: str, subtitle: str = ""):
    with st.container(border=True):
        st.markdown(
            f'<div class="card-title">{esc(title)}</div>'
            + (f'<div class="card-sub">{esc(subtitle)}</div>' if subtitle else ""),
            unsafe_allow_html=True,
        )
        yield


def note(text: str, warn: bool = False) -> None:
    st.markdown(f'<div class="{"warnbox" if warn else "note"}">{text}</div>', unsafe_allow_html=True)


def empty_state(title: str, text: str, icon: str = "📭") -> None:
    st.markdown(
        f'<div class="empty"><div class="ic">{esc(icon)}</div>'
        f'<div class="tt">{esc(title)}</div><div class="tx">{text}</div></div>',
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig, height: int = 320):
    """Apply consistent Forest Green & clean white styling to any Plotly figure."""
    fig.update_layout(
        height=height,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color=C["text"], size=12),
        margin=dict(l=12, r=12, t=28, b=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor=C["border"])
    fig.update_yaxes(gridcolor="#EEF3EF", linecolor=C["border"])
    return fig
