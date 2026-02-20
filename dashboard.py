"""
PetPooja - Theft Detection & Cash Reconciliation Dashboard
============================================================
Hackathon-ready, real-time Streamlit dashboard.

Run:  streamlit run dashboard.py

Features:
  - Live video feed with bounding box overlays
  - Color-coded status badges (drawer, POS, person, risk)
  - Event timeline with mismatch highlighting
  - Scrolling alert feed with severity levels
  - Explainability panel (why was alert triggered?)
  - Shift-wise Cash Reconciliation & Petty Cash Management
  - Dark security control-room theme
"""

import streamlit as st
import cv2
import numpy as np
import time
import random
import yaml
import os
from datetime import datetime, timedelta
from collections import deque
from PIL import Image

# ---- Load config for reconciliation ----
_config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
if os.path.exists(_config_path):
    with open(_config_path, "r") as _f:
        APP_CONFIG = yaml.safe_load(_f)
else:
    APP_CONFIG = {}
RECON_CONFIG = APP_CONFIG.get("reconciliation", {})
PETTY_REASONS = RECON_CONFIG.get("petty_cash_reasons", [
    "Change for customer", "Milk / Tea / Snacks", "Delivery tip",
    "Office supplies", "Emergency / Medical", "Other"
])

# ---- Import reconciliation engine ----
from reconciliation.reconciliation_engine import ReconciliationEngine

# ==============================================================
# PAGE CONFIG
# ==============================================================
st.set_page_config(
    page_title="PetPooja - Theft Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================
# CUSTOM CSS
# ==============================================================
st.markdown("""
<style>
    /* Global */
    .stApp { background-color: #0a0e17; color: #c9d1d9; }
    header[data-testid="stHeader"] { background-color: #0a0e17 !important; }
    .block-container { padding-top: 1rem !important; padding-bottom: 0 !important; }

    /* Top Bar */
    .top-bar {
        background: linear-gradient(135deg, #0d1525 0%, #131b2e 100%);
        border: 1px solid #1e2d4a; border-radius: 14px;
        padding: 14px 28px; display: flex;
        justify-content: space-between; align-items: center; margin-bottom: 18px;
    }
    .top-bar-left { display: flex; align-items: center; gap: 14px; }
    .top-bar-title { font-size: 1.45rem; font-weight: 700; color: #e2e8f0; letter-spacing: 0.4px; }
    .top-bar-title span { color: #f97316; }
    .live-badge {
        background: #dc2626; color: white; padding: 5px 16px;
        border-radius: 20px; font-size: 0.72rem; font-weight: 700;
        letter-spacing: 1.5px; animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; box-shadow: 0 0 0 0 rgba(220,38,38,0.5); }
        50% { opacity: 0.85; box-shadow: 0 0 14px 5px rgba(220,38,38,0.2); }
    }
    .top-bar-time { color: #64748b; font-size: 0.85rem; font-family: 'Consolas', monospace; }

    /* Cards */
    .metric-card {
        background: linear-gradient(135deg, #111827 0%, #0f172a 100%);
        border: 1px solid #1e293b; border-radius: 12px;
        padding: 16px 18px; text-align: center; transition: border-color 0.3s;
    }
    .metric-card:hover { border-color: #334155; }
    .metric-label {
        font-size: 0.7rem; text-transform: uppercase; letter-spacing: 1.2px;
        color: #64748b; margin-bottom: 6px; font-weight: 600;
    }
    .metric-value { font-size: 1.15rem; font-weight: 700; letter-spacing: 0.5px; }

    /* Badges */
    .badge-safe { color: #22c55e; text-shadow: 0 0 8px rgba(34,197,94,0.3); }
    .badge-warn { color: #f59e0b; text-shadow: 0 0 8px rgba(245,158,11,0.3); }
    .badge-danger { color: #ef4444; text-shadow: 0 0 8px rgba(239,68,68,0.3); }
    .badge-info { color: #3b82f6; text-shadow: 0 0 8px rgba(59,130,246,0.3); }

    /* Section Headers */
    .section-header {
        font-size: 0.8rem; text-transform: uppercase; letter-spacing: 1.5px;
        color: #475569; font-weight: 700; margin: 18px 0 10px 0;
        padding-bottom: 6px; border-bottom: 1px solid #1e293b;
    }

    /* Timeline */
    .timeline-item {
        background: #0f172a; border-left: 3px solid #1e293b;
        padding: 10px 14px; margin-bottom: 6px;
        border-radius: 0 8px 8px 0; font-size: 0.82rem;
    }
    .timeline-match { border-left-color: #22c55e; }
    .timeline-mismatch { border-left-color: #ef4444; background: #1a0a0a; }
    .timeline-time { color: #475569; font-family: 'Consolas', monospace; font-size: 0.72rem; margin-right: 10px; }

    /* Alert Feed */
    .alert-item {
        padding: 10px 14px; border-radius: 10px; margin-bottom: 6px;
        font-size: 0.82rem; display: flex; align-items: flex-start; gap: 10px;
    }
    .alert-critical { background: linear-gradient(135deg, #1a0808 0%, #200a0a 100%); border: 1px solid #7f1d1d; }
    .alert-warning { background: linear-gradient(135deg, #1a1508 0%, #201a0a 100%); border: 1px solid #78350f; }
    .alert-info-card { background: linear-gradient(135deg, #081a1a 0%, #0a1520 100%); border: 1px solid #0e4429; }
    .alert-icon { font-size: 1.1rem; margin-top: 1px; }
    .alert-time { color: #475569; font-size: 0.7rem; font-family: 'Consolas', monospace; }
    .alert-text { color: #e2e8f0; }

    /* Explain Panel */
    .explain-box {
        background: linear-gradient(135deg, #0f172a 0%, #111827 100%);
        border: 1px solid #1e293b; border-radius: 12px; padding: 18px; margin-top: 8px;
    }
    .explain-rule {
        background: #1e293b; border-radius: 8px; padding: 8px 12px;
        margin: 5px 0; font-size: 0.8rem; color: #e2e8f0;
        border-left: 3px solid #f97316;
    }

    /* Reconciliation Cards */
    .recon-card {
        background: linear-gradient(135deg, #111827 0%, #0f172a 100%);
        border: 1px solid #1e293b; border-radius: 12px; padding: 18px;
    }
    .recon-label { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 1.2px; color: #64748b; margin-bottom: 4px; }
    .recon-value { font-size: 1.3rem; font-weight: 700; }
    .recon-positive { color: #22c55e; }
    .recon-negative { color: #ef4444; }
    .recon-neutral { color: #94a3b8; }
    .recon-badge {
        display: inline-block; padding: 4px 14px; border-radius: 20px;
        font-size: 0.72rem; font-weight: 700; letter-spacing: 1px;
    }
    .badge-balanced { background: #064e3b; color: #34d399; }
    .badge-minor { background: #78350f; color: #fbbf24; }
    .badge-loss { background: #7f1d1d; color: #fca5a5; }
    .badge-surplus { background: #1e3a5f; color: #93c5fd; }
    .badge-active { background: #1e293b; color: #94a3b8; }

    /* Petty Cash Table */
    .petty-row {
        background: #0f172a; border: 1px solid #1e293b; border-radius: 8px;
        padding: 8px 14px; margin-bottom: 4px; font-size: 0.8rem;
        display: flex; justify-content: space-between; align-items: center;
    }
    .petty-amount { color: #f59e0b; font-weight: 700; }
    .petty-reason { color: #94a3b8; }
    .petty-time { color: #475569; font-size: 0.7rem; font-family: 'Consolas', monospace; }

    /* Footer */
    .footer { text-align: center; color: #334155; font-size: 0.7rem; padding: 16px 0 8px 0; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    .stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)


# ==============================================================
# MOCK DATA ENGINE (existing detection scenarios)
# ==============================================================

def get_mock_scenario(tick: int) -> dict:
    cycle = tick % 40
    if cycle < 15:
        return {
            "drawer_state": "CLOSED", "drawer_confidence": 0.95,
            "pos_authorized": True, "person_detected": True, "person_count": 1,
            "hand_activity": "Standard Handling",
            "suspicion_score": round(random.uniform(0.02, 0.12), 2),
            "risk_level": "LOW", "alert_type": "NONE", "is_anomaly": False,
        }
    elif cycle < 20:
        return {
            "drawer_state": "OPEN", "drawer_confidence": 0.92,
            "pos_authorized": True, "person_detected": True, "person_count": 1,
            "hand_activity": "Standard Handling",
            "suspicion_score": round(random.uniform(0.05, 0.15), 2),
            "risk_level": "LOW", "alert_type": "NONE", "is_anomaly": False,
        }
    elif cycle < 25:
        return {
            "drawer_state": "OPEN", "drawer_confidence": 0.88,
            "pos_authorized": True, "person_detected": True, "person_count": 1,
            "hand_activity": "Hand to Pocket" if cycle < 23 else "Concealment",
            "suspicion_score": round(random.uniform(0.65, 0.90), 2),
            "risk_level": "HIGH", "alert_type": "BEHAVIORAL_ANOMALY", "is_anomaly": True,
        }
    elif cycle < 30:
        return {
            "drawer_state": "OPEN", "drawer_confidence": 0.91,
            "pos_authorized": False, "person_detected": True, "person_count": 1,
            "hand_activity": "Reaching into Drawer",
            "suspicion_score": round(random.uniform(0.80, 0.95), 2),
            "risk_level": "HIGH", "alert_type": "LOGICAL_ANOMALY", "is_anomaly": True,
        }
    elif cycle < 35:
        return {
            "drawer_state": "OPEN", "drawer_confidence": 0.85,
            "pos_authorized": False, "person_detected": False, "person_count": 0,
            "hand_activity": "N/A",
            "suspicion_score": round(random.uniform(0.90, 0.99), 2),
            "risk_level": "CRITICAL", "alert_type": "PHYSICAL_ANOMALY", "is_anomaly": True,
        }
    else:
        return {
            "drawer_state": "CLOSED", "drawer_confidence": 0.96,
            "pos_authorized": True, "person_detected": True, "person_count": 1,
            "hand_activity": "Idle",
            "suspicion_score": round(random.uniform(0.02, 0.08), 2),
            "risk_level": "LOW", "alert_type": "NONE", "is_anomaly": False,
        }


def generate_mock_frame(data: dict, tick: int) -> np.ndarray:
    W, H = 800, 500
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    cv2.rectangle(frame, (0, 0), (W, H), (20, 22, 28), -1)
    cv2.rectangle(frame, (0, 380), (W, H), (30, 32, 38), -1)
    cv2.rectangle(frame, (50, 280), (750, 380), (45, 48, 58), -1)
    cv2.rectangle(frame, (50, 280), (750, 380), (60, 65, 75), 2)
    cv2.rectangle(frame, (550, 180), (700, 280), (50, 55, 65), -1)
    cv2.rectangle(frame, (550, 180), (700, 280), (80, 85, 95), 2)
    cv2.rectangle(frame, (565, 195), (685, 265), (30, 120, 200), -1)
    cv2.putText(frame, "POS", (600, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 230, 255), 1, cv2.LINE_AA)
    drawer_color = (0, 0, 180) if data["drawer_state"] == "OPEN" else (0, 130, 0)
    drawer_y = 310 if data["drawer_state"] == "OPEN" else 320
    cv2.rectangle(frame, (250, drawer_y), (500, 370), drawer_color, -1)
    cv2.rectangle(frame, (250, drawer_y), (500, 370), (180, 180, 180), 2)
    state_text = data["drawer_state"]
    cv2.putText(frame, f"DRAWER: {state_text}", (290, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if data["person_detected"]:
        cx, cy = 200, 200
        cv2.ellipse(frame, (cx, cy - 60), (25, 30), 0, 0, 360, (100, 130, 180), -1)
        cv2.rectangle(frame, (cx - 30, cy - 30), (cx + 30, cy + 80), (80, 100, 150), -1)
        cv2.line(frame, (cx - 30, cy), (cx - 60, cy + 60), (80, 100, 150), 6)
        cv2.line(frame, (cx + 30, cy), (cx + 60, cy + 60), (80, 100, 150), 6)
        bbox_color = (0, 255, 0) if data["risk_level"] == "LOW" else (0, 0, 255)
        cv2.rectangle(frame, (130, 100), (280, 290), bbox_color, 2)
        cv2.putText(frame, "BILLER", (135, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bbox_color, 1, cv2.LINE_AA)
        if data["hand_activity"] in ("Hand to Pocket", "Concealment"):
            hand_x = cx + 30 + (tick % 5) * 5
            hand_y = cy + 50 + (tick % 5) * 3
            cv2.circle(frame, (hand_x, hand_y), 8, (0, 0, 255), -1)
            cv2.putText(frame, "SUSPICIOUS", (hand_x + 12, hand_y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
    roi_color = (0, 255, 0) if data["drawer_state"] == "CLOSED" else (0, 0, 255)
    cv2.rectangle(frame, (240, 300), (510, 375), roi_color, 1)
    cv2.putText(frame, "DRAWER ROI", (245, 296), cv2.FONT_HERSHEY_SIMPLEX, 0.35, roi_color, 1, cv2.LINE_AA)
    overlay_bg = frame.copy()
    cv2.rectangle(overlay_bg, (10, 10), (230, 145), (0, 0, 0), -1)
    cv2.addWeighted(overlay_bg, 0.6, frame, 0.4, 0, frame)
    y_offset = 30
    items = [
        ("Drawer", data["drawer_state"], (0, 255, 0) if data["drawer_state"] == "CLOSED" else (0, 0, 255)),
        ("POS Auth", "YES" if data["pos_authorized"] else "NO", (0, 255, 0) if data["pos_authorized"] else (0, 0, 255)),
        ("Person", "YES" if data["person_detected"] else "NO", (0, 255, 0) if data["person_detected"] else (0, 165, 255)),
        ("Risk", data["risk_level"], (0, 255, 0) if data["risk_level"] == "LOW" else (0, 0, 255)),
    ]
    for label, value, color in items:
        cv2.putText(frame, f"{label}:", (18, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 160, 170), 1, cv2.LINE_AA)
        cv2.putText(frame, value, (110, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        y_offset += 28
    if data["is_anomaly"]:
        banner_color = (0, 0, 200) if data["risk_level"] == "CRITICAL" else (0, 0, 180)
        cv2.rectangle(frame, (0, H - 50), (W, H), banner_color, -1)
        alert_text = f"ALERT: {data['alert_type'].replace('_', ' ')}"
        cv2.putText(frame, alert_text, (20, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Score: {data['suspicion_score']:.2f}", (W - 180, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 200), 1, cv2.LINE_AA)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.") + f"{tick % 1000:03d}"
    cv2.putText(frame, ts, (W - 260, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 110, 120), 1, cv2.LINE_AA)
    cv2.putText(frame, "CAM-01 | BILLING COUNTER", (W - 260, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (70, 75, 85), 1, cv2.LINE_AA)
    return frame


def get_badge_class(risk_level: str) -> str:
    return {"LOW": "badge-safe", "MEDIUM": "badge-warn", "HIGH": "badge-danger", "CRITICAL": "badge-danger"}.get(risk_level, "badge-info")


# ==============================================================
# SESSION STATE
# ==============================================================
if "tick" not in st.session_state:
    st.session_state.tick = 0
if "alerts" not in st.session_state:
    st.session_state.alerts = deque(maxlen=50)
if "timeline" not in st.session_state:
    st.session_state.timeline = deque(maxlen=30)
if "last_alert_type" not in st.session_state:
    st.session_state.last_alert_type = None

# ---- Reconciliation state ----
if "recon_engine" not in st.session_state:
    st.session_state.recon_engine = ReconciliationEngine(RECON_CONFIG)
if "shift_active" not in st.session_state:
    st.session_state.shift_active = False
if "shift_result" not in st.session_state:
    st.session_state.shift_result = None
if "mock_cash_sales" not in st.session_state:
    st.session_state.mock_cash_sales = 0.0
if "recon_alerts" not in st.session_state:
    st.session_state.recon_alerts = []


# ==============================================================
# SIDEBAR — Shift Management & Petty Cash
# ==============================================================
with st.sidebar:
    st.markdown("### 💰 Shift & Cash Management")
    st.markdown("---")

    engine: ReconciliationEngine = st.session_state.recon_engine

    # ---- Start / End Shift ----
    if not st.session_state.shift_active:
        st.markdown("**Start New Shift**")
        cashier_id = st.text_input("Cashier ID", value="B001", key="sid_cashier")
        opening_cash = st.number_input("Opening Cash (Rs)", value=2000.0,
                                        min_value=0.0, step=100.0, key="sid_opening")
        if st.button("▶ Start Shift", type="primary", use_container_width=True):
            engine.start_shift(cashier_id, opening_cash)
            st.session_state.shift_active = True
            st.session_state.shift_result = None
            st.session_state.mock_cash_sales = 0.0
            st.session_state.recon_alerts = []
            st.rerun()
    else:
        shift = engine.get_current_shift()
        if shift:
            st.markdown(f"**Active Shift:** `{shift['shift_id']}`")
            st.markdown(f"**Cashier:** `{shift['cashier_id']}`")
            st.markdown(f"**Since:** `{shift['start_time']}`")
            st.markdown(f"**Opening:** `Rs {shift['opening_cash']:.2f}`")

        # Simulate cash sales accumulating
        st.session_state.mock_cash_sales += random.choice([0, 0, 0, 150, 250, 320, 0, 0, 480])

        st.markdown("---")

        # ---- Petty Cash Entry ----
        st.markdown("### 🧾 Petty Cash / Cash Used")
        pc_amount = st.number_input("Amount (Rs)", value=0.0, min_value=0.0,
                                     step=10.0, key="pc_amount")
        pc_reason = st.selectbox("Reason", PETTY_REASONS, key="pc_reason")
        pc_note = st.text_input("Note (optional)", key="pc_note")

        if st.button("💸 Log Petty Cash", use_container_width=True):
            if pc_amount > 0:
                entry = engine.add_petty_cash(pc_amount, pc_reason, pc_note)
                st.success(f"Logged Rs{pc_amount:.2f} — {pc_reason}")
                # Add to main timeline
                st.session_state.timeline.appendleft({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "event": f"Petty Cash: Rs{pc_amount:.2f} ({pc_reason})",
                    "match": True,
                    "source": "MANUAL ENTRY",
                })
            else:
                st.warning("Enter an amount > 0")

        st.markdown("---")

        # ---- End Shift ----
        st.markdown("### 🏁 End Shift")
        actual_cash = st.number_input("Actual Cash in Drawer (Rs)",
                                       value=0.0, min_value=0.0,
                                       step=50.0, key="end_actual")
        if st.button("⏹ End Shift & Reconcile", type="primary", use_container_width=True):
            result = engine.reconcile_shift(
                actual_cash=actual_cash,
                total_cash_sales=st.session_state.mock_cash_sales,
            )
            st.session_state.shift_result = result
            st.session_state.shift_active = False
            st.session_state.recon_alerts = result.get("alerts", [])

            # Add reconciliation alerts to the main alert feed
            for alert in result.get("alerts", []):
                st.session_state.alerts.appendleft({
                    "time": datetime.now().strftime("%H:%M:%S.") + f"{st.session_state.tick % 1000:03d}",
                    "severity": alert["severity"],
                    "type": alert["type"],
                    "description": alert["description"],
                    "rules": [alert.get("rule", "")],
                    "score": alert.get("score", 0),
                })
            st.rerun()


# ==============================================================
# GET CURRENT DETECTION DATA
# ==============================================================
data = get_mock_scenario(st.session_state.tick)
frame = generate_mock_frame(data, st.session_state.tick)
now = datetime.now()

# ---- Add timeline events ----
if st.session_state.tick % 3 == 0:
    if data["drawer_state"] == "OPEN":
        is_match = data["pos_authorized"]
        st.session_state.timeline.appendleft({
            "time": now.strftime("%H:%M:%S"),
            "event": ("CASH_SALE -> Drawer Open (Authorized)" if is_match
                      else "Drawer Opened -> NO POS MATCH"),
            "match": is_match, "source": "VIDEO + POS" if is_match else "VIDEO ONLY",
        })
    elif data["hand_activity"] in ("Hand to Pocket", "Concealment"):
        st.session_state.timeline.appendleft({
            "time": now.strftime("%H:%M:%S"),
            "event": f"Suspicious: {data['hand_activity']}",
            "match": False, "source": "VIDEO",
        })

# ---- Accumulate mock cash sales if shift active ----
if st.session_state.shift_active and data["pos_authorized"] and data["drawer_state"] == "OPEN":
    if st.session_state.tick % 5 == 0:
        st.session_state.mock_cash_sales += random.choice([120, 250, 340, 480, 560])

# ---- Add alert if anomaly detected ----
if data["is_anomaly"] and data["alert_type"] != st.session_state.last_alert_type:
    severity_map = {
        "LOGICAL_ANOMALY": "CRITICAL", "PHYSICAL_ANOMALY": "CRITICAL",
        "BEHAVIORAL_ANOMALY": "WARNING",
    }
    descriptions = {
        "LOGICAL_ANOMALY": "Cash drawer opened without corresponding POS command.",
        "PHYSICAL_ANOMALY": "Cash drawer accessed while station is unattended.",
        "BEHAVIORAL_ANOMALY": f"Suspicious hand movement ('{data['hand_activity']}') during authorized access.",
    }
    rules_violated = {
        "LOGICAL_ANOMALY": ["Drawer Open <-> POS Command Mismatch", "No event within +/-2s window"],
        "PHYSICAL_ANOMALY": ["Unattended Station + Drawer Access", "No biller at counter"],
        "BEHAVIORAL_ANOMALY": [f"Suspicious Hand Movement: {data['hand_activity']}", f"Suspicion: {data['suspicion_score']:.2f} > 0.50"],
    }
    st.session_state.alerts.appendleft({
        "time": now.strftime("%H:%M:%S.") + f"{st.session_state.tick % 1000:03d}",
        "severity": severity_map.get(data["alert_type"], "INFO"),
        "type": data["alert_type"],
        "description": descriptions.get(data["alert_type"], "Unknown anomaly"),
        "rules": rules_violated.get(data["alert_type"], []),
        "score": data["suspicion_score"],
    })
    st.session_state.last_alert_type = data["alert_type"]

    # Cross-check: video anomaly + no petty cash? => UNAUTHORIZED_REMOVAL
    if st.session_state.shift_active and data["hand_activity"] in ("Hand to Pocket", "Concealment"):
        shift = engine.get_current_shift()
        if shift:
            has_pc = engine.petty_cash_mgr.has_recent_entry(shift["shift_id"])
            if not has_pc:
                st.session_state.alerts.appendleft({
                    "time": now.strftime("%H:%M:%S.") + f"{st.session_state.tick % 1000:03d}",
                    "severity": "HIGH",
                    "type": "UNAUTHORIZED_REMOVAL",
                    "description": (
                        f"CCTV detected cash removal ('{data['hand_activity']}') "
                        f"but NO petty cash entry logged. Unauthorized removal!"
                    ),
                    "rules": ["Cash Removal Without Petty Cash Entry"],
                    "score": 0.88,
                })

if not data["is_anomaly"]:
    st.session_state.last_alert_type = None


# ==============================================================
# TOP BAR
# ==============================================================
st.markdown(f"""
<div class="top-bar">
    <div class="top-bar-left">
        <div class="top-bar-title">🛡️ Pet<span>Pooja</span> - Theft Detection & Cash Reconciliation</div>
        <div class="live-badge">● LIVE</div>
    </div>
    <div class="top-bar-time">{now.strftime("%A, %b %d %Y  -  %H:%M:%S")}</div>
</div>
""", unsafe_allow_html=True)

# ==============================================================
# TAB LAYOUT — Detection | Reconciliation
# ==============================================================
tab_detection, tab_recon = st.tabs(["🎥 Live Detection", "💰 Cash Reconciliation"])

# ==============================================================
# TAB 1: LIVE DETECTION (existing)
# ==============================================================
with tab_detection:
    col_video, col_status = st.columns([3, 2], gap="medium")

    with col_video:
        st.markdown('<div class="section-header">📷 LIVE VIDEO FEED - CAM-01</div>', unsafe_allow_html=True)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        st.image(img, use_container_width=True)

    with col_status:
        st.markdown('<div class="section-header">📊 SYSTEM STATUS</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            badge = "badge-safe" if data["drawer_state"] == "CLOSED" else "badge-danger"
            icon = "🔒" if data["drawer_state"] == "CLOSED" else "🔓"
            st.markdown(f'<div class="metric-card"><div class="metric-label">Drawer Status</div><div class="metric-value {badge}">{icon} {data["drawer_state"]}</div></div>', unsafe_allow_html=True)
        with c2:
            badge = "badge-safe" if data["pos_authorized"] else "badge-danger"
            icon = "✅" if data["pos_authorized"] else "❌"
            label = "AUTHORIZED" if data["pos_authorized"] else "UNAUTHORIZED"
            st.markdown(f'<div class="metric-card"><div class="metric-label">POS Match</div><div class="metric-value {badge}">{icon} {label}</div></div>', unsafe_allow_html=True)

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        with c3:
            badge = "badge-safe" if data["person_detected"] else "badge-warn"
            icon = "👤" if data["person_detected"] else "⚠️"
            label = "DETECTED" if data["person_detected"] else "ABSENT"
            st.markdown(f'<div class="metric-card"><div class="metric-label">Person Presence</div><div class="metric-value {badge}">{icon} {label}</div></div>', unsafe_allow_html=True)
        with c4:
            badge = get_badge_class(data["risk_level"])
            risk_icons = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🔴", "CRITICAL": "🚨"}
            icon = risk_icons.get(data["risk_level"], "⚪")
            st.markdown(f'<div class="metric-card"><div class="metric-label">Risk Level</div><div class="metric-value {badge}">{icon} {data["risk_level"]}</div></div>', unsafe_allow_html=True)

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        c5, c6 = st.columns(2)
        with c5:
            act = data["hand_activity"]
            is_sus = act in ("Hand to Pocket", "Concealment", "Reaching into Drawer")
            badge = "badge-danger" if is_sus else "badge-safe"
            icon = "🤚" if is_sus else "✋"
            st.markdown(f'<div class="metric-card"><div class="metric-label">Hand Activity</div><div class="metric-value {badge}">{icon} {act}</div></div>', unsafe_allow_html=True)
        with c6:
            alert = data["alert_type"]
            if alert == "NONE":
                badge, icon, display = "badge-safe", "✅", "ALL CLEAR"
            else:
                badge, icon = "badge-danger", "🚨"
                display = alert.replace("_", " ")
            st.markdown(f'<div class="metric-card"><div class="metric-label">Alert Type</div><div class="metric-value {badge}">{icon} {display}</div></div>', unsafe_allow_html=True)

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        score = data["suspicion_score"]
        bar_color = "#22c55e" if score < 0.3 else "#f59e0b" if score < 0.65 else "#ef4444"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Suspicion Score</div>
            <div style="display:flex;align-items:center;gap:12px;justify-content:center;margin-top:6px;">
                <div style="flex:1;background:#1e293b;border-radius:6px;height:12px;overflow:hidden;">
                    <div style="width:{score*100:.0f}%;height:100%;background:{bar_color};border-radius:6px;transition:width 0.3s;"></div>
                </div>
                <div class="metric-value" style="color:{bar_color};min-width:50px;">{score:.2f}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ---- Bottom: Timeline | Alerts | Explainability ----
    col_timeline, col_alerts, col_explain = st.columns([2, 2, 2], gap="medium")

    with col_timeline:
        st.markdown('<div class="section-header">📜 EVENT TIMELINE</div>', unsafe_allow_html=True)
        if st.session_state.timeline:
            html = ""
            for event in list(st.session_state.timeline)[:8]:
                css = "timeline-match" if event["match"] else "timeline-mismatch"
                icon = "✅" if event["match"] else "🔴"
                html += f'<div class="timeline-item {css}"><span class="timeline-time">{event["time"]}</span> {icon} {event["event"]}<br><span style="color:#475569;font-size:0.68rem;">Source: {event["source"]}</span></div>'
            st.markdown(html, unsafe_allow_html=True)
        else:
            st.markdown('<div class="timeline-item"><span style="color:#475569;">Waiting for events...</span></div>', unsafe_allow_html=True)

    with col_alerts:
        st.markdown('<div class="section-header">🚨 ALERT FEED</div>', unsafe_allow_html=True)
        if st.session_state.alerts:
            html = ""
            for alert in list(st.session_state.alerts)[:6]:
                sev = alert["severity"]
                css = "alert-critical" if sev == "CRITICAL" else "alert-warning" if sev == "WARNING" else "alert-info-card"
                icon = "🔴" if sev == "CRITICAL" else "🟡" if sev == "WARNING" else "🔵"
                html += f'<div class="alert-item {css}"><div class="alert-icon">{icon}</div><div><div class="alert-time">{alert["time"]} - {sev}</div><div class="alert-text">{alert["description"]}</div><div style="color:#64748b;font-size:0.7rem;margin-top:2px;">Score: {alert["score"]:.2f}</div></div></div>'
            st.markdown(html, unsafe_allow_html=True)
        else:
            st.markdown('<div class="alert-item alert-info-card"><div class="alert-icon">✅</div><div class="alert-text" style="color:#22c55e;">No alerts - system operating normally.</div></div>', unsafe_allow_html=True)

    with col_explain:
        st.markdown('<div class="section-header">🧠 ALERT EXPLAINABILITY</div>', unsafe_allow_html=True)
        if st.session_state.alerts:
            latest = list(st.session_state.alerts)[0]
            alert_type_display = latest["type"].replace("_", " ")
            sev_color = "#ef4444" if latest["severity"] == "CRITICAL" else "#f59e0b" if latest["severity"] == "WARNING" else "#3b82f6"
            rules_html = ""
            for rule in latest.get("rules", []):
                rules_html += f'<div class="explain-rule">⚡ {rule}</div>'
            st.markdown(f"""
            <div class="explain-box">
                <div style="font-size:0.75rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;">Latest Alert Analysis</div>
                <div style="font-size:1.05rem;font-weight:700;color:{sev_color};margin-bottom:4px;">{alert_type_display}</div>
                <div style="font-size:0.8rem;color:#94a3b8;margin-bottom:12px;">{latest['description']}</div>
                <div style="font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px;">Rules Violated</div>
                {rules_html}
                <div style="margin-top:12px;padding:8px 12px;background:#1e293b;border-radius:8px;font-size:0.78rem;display:flex;justify-content:space-between;">
                    <span style="color:#64748b;">Anomaly Score</span>
                    <span style="color:{sev_color};font-weight:700;">{latest['score']:.2f} / 1.00</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="explain-box">
                <div style="text-align:center;padding:20px;color:#334155;">
                    <div style="font-size:2rem;margin-bottom:8px;">✅</div>
                    <div style="font-size:0.85rem;">No anomalies to explain.</div>
                    <div style="font-size:0.75rem;color:#475569;margin-top:4px;">System is monitoring normally.</div>
                </div>
            </div>
            """, unsafe_allow_html=True)


# ==============================================================
# TAB 2: CASH RECONCILIATION
# ==============================================================
with tab_recon:
    st.markdown('<div class="section-header">💰 SHIFT-WISE CASH RECONCILIATION</div>', unsafe_allow_html=True)

    # ---- If shift is active, show live summary ----
    if st.session_state.shift_active:
        summary = engine.get_shift_summary()
        if summary:
            st.markdown(f"""
            <div style="display:flex;gap:6px;align-items:center;margin-bottom:16px;">
                <div class="recon-badge badge-active">SHIFT ACTIVE</div>
                <span style="color:#64748b;font-size:0.82rem;">
                    {summary['shift_id']} | Cashier: {summary['cashier_id']} | Since {summary['start_time']}
                </span>
            </div>
            """, unsafe_allow_html=True)

            opening = summary["opening_cash"]
            cash_sales = st.session_state.mock_cash_sales
            petty_total = summary["total_petty_cash"]
            expected = opening + cash_sales - petty_total

            # Summary cards
            rc1, rc2, rc3, rc4 = st.columns(4)
            with rc1:
                st.markdown(f"""
                <div class="recon-card">
                    <div class="recon-label">💵 Cash Sales (POS)</div>
                    <div class="recon-value recon-positive">Rs {cash_sales:,.2f}</div>
                </div>""", unsafe_allow_html=True)
            with rc2:
                st.markdown(f"""
                <div class="recon-card">
                    <div class="recon-label">🧾 Petty Cash Used</div>
                    <div class="recon-value recon-negative">Rs {petty_total:,.2f}</div>
                </div>""", unsafe_allow_html=True)
            with rc3:
                st.markdown(f"""
                <div class="recon-card">
                    <div class="recon-label">📊 Expected Cash</div>
                    <div class="recon-value recon-neutral">Rs {expected:,.2f}</div>
                </div>""", unsafe_allow_html=True)
            with rc4:
                st.markdown(f"""
                <div class="recon-card">
                    <div class="recon-label">🏦 Opening Float</div>
                    <div class="recon-value recon-neutral">Rs {opening:,.2f}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

            # Petty Cash Log Table
            st.markdown('<div class="section-header">🧾 PETTY CASH LOG (This Shift)</div>', unsafe_allow_html=True)
            petty_entries = summary.get("petty_entries", [])
            if petty_entries:
                for entry in petty_entries:
                    ts = entry["timestamp"][11:19]
                    st.markdown(f"""
                    <div class="petty-row">
                        <div>
                            <span class="petty-time">{ts}</span>
                            <span class="petty-reason"> {entry['reason']}</span>
                            {f"<span style='color:#475569;font-size:0.72rem;'> — {entry['note']}</span>" if entry.get('note') else ""}
                        </div>
                        <div class="petty-amount">- Rs {entry['amount']:.2f}</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="petty-row">
                    <span style="color:#475569;">No petty cash entries this shift.</span>
                </div>
                """, unsafe_allow_html=True)

            # Formula display
            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
            st.markdown(f"""
            <div class="explain-box">
                <div style="font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;">
                    Live Calculation Formula
                </div>
                <div class="explain-rule">
                    Expected = Opening(Rs{opening:,.2f}) + CashSales(Rs{cash_sales:,.2f}) - PettyCash(Rs{petty_total:,.2f}) = <strong>Rs{expected:,.2f}</strong>
                </div>
                <div style="font-size:0.78rem;color:#475569;margin-top:8px;">
                    Use the sidebar to log petty cash or end the shift for full reconciliation.
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.info("Shift data unavailable.")

    # ---- If we have a completed reconciliation result ----
    elif st.session_state.shift_result:
        result = st.session_state.shift_result
        shift = result["shift_record"]
        explain = result["explainability"]
        alerts = result["alerts"]

        status = shift["status"]
        status_badge_map = {
            "BALANCED": "badge-balanced", "MINOR_VARIANCE": "badge-minor",
            "UNEXPLAINED_LOSS": "badge-loss", "UNEXPLAINED_SURPLUS": "badge-surplus",
        }
        badge_css = status_badge_map.get(status, "badge-active")

        st.markdown(f"""
        <div style="display:flex;gap:10px;align-items:center;margin-bottom:16px;">
            <div class="recon-badge {badge_css}">{status.replace('_', ' ')}</div>
            <span style="color:#64748b;font-size:0.82rem;">
                {shift['shift_id']} | Cashier: {shift['cashier_id']} |
                {shift['start_time']} to {shift['end_time']}
            </span>
        </div>
        """, unsafe_allow_html=True)

        # Summary cards
        opening = float(shift["opening_cash"])
        cash_sales = float(shift["total_cash_sales"])
        petty_total = float(shift["total_petty_cash"])
        expected = float(shift["expected_cash"])
        actual = float(shift["closing_cash_actual"])
        difference = float(shift["difference"])

        rc1, rc2, rc3, rc4, rc5 = st.columns(5)
        with rc1:
            st.markdown(f"""
            <div class="recon-card">
                <div class="recon-label">💵 Cash Sales</div>
                <div class="recon-value recon-positive">Rs {cash_sales:,.2f}</div>
            </div>""", unsafe_allow_html=True)
        with rc2:
            st.markdown(f"""
            <div class="recon-card">
                <div class="recon-label">🧾 Petty Cash</div>
                <div class="recon-value" style="color:#f59e0b;">Rs {petty_total:,.2f}</div>
            </div>""", unsafe_allow_html=True)
        with rc3:
            st.markdown(f"""
            <div class="recon-card">
                <div class="recon-label">📊 Expected</div>
                <div class="recon-value recon-neutral">Rs {expected:,.2f}</div>
            </div>""", unsafe_allow_html=True)
        with rc4:
            st.markdown(f"""
            <div class="recon-card">
                <div class="recon-label">🏦 Actual</div>
                <div class="recon-value recon-neutral">Rs {actual:,.2f}</div>
            </div>""", unsafe_allow_html=True)
        with rc5:
            diff_color = "recon-positive" if difference >= 0 else "recon-negative"
            diff_sign = "+" if difference >= 0 else ""
            st.markdown(f"""
            <div class="recon-card">
                <div class="recon-label">📉 Difference</div>
                <div class="recon-value {diff_color}">{diff_sign}Rs {difference:,.2f}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

        # Explainability
        col_exp, col_alert = st.columns([3, 2], gap="medium")

        with col_exp:
            st.markdown('<div class="section-header">📋 RECONCILIATION BREAKDOWN</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="explain-box">
                <div style="font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;">Summary</div>
                <div style="color:#e2e8f0;font-size:0.88rem;margin-bottom:8px;">{explain['summary']}</div>
                <div class="explain-rule">📐 {explain['formula']}</div>
                <div class="explain-rule">⚖️ {explain['actual_vs_expected']}</div>
                <div style="font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin:12px 0 6px 0;">Petty Cash Breakdown</div>
            """, unsafe_allow_html=True)

            petty_html = ""
            for line in explain.get("petty_cash_breakdown", ["  (none)"]):
                petty_html += f'<div class="explain-rule">🧾 {line.strip()}</div>'

            st.markdown(f"""
                {petty_html}
                <div style="margin-top:12px;padding:10px 14px;background:#1e293b;border-radius:8px;">
                    <div style="font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">Verdict</div>
                    <div style="font-size:0.88rem;color:{'#22c55e' if status == 'BALANCED' else '#ef4444' if 'LOSS' in status else '#f59e0b'};">
                        {explain['verdict']}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_alert:
            st.markdown('<div class="section-header">🚨 RECONCILIATION ALERTS</div>', unsafe_allow_html=True)
            if alerts:
                for alert in alerts:
                    sev = alert["severity"]
                    css = "alert-critical" if sev == "CRITICAL" else "alert-warning" if sev == "WARNING" else "alert-info-card"
                    icon = "🔴" if sev == "CRITICAL" else "🟡" if sev == "WARNING" else "🔵"
                    st.markdown(f"""
                    <div class="alert-item {css}">
                        <div class="alert-icon">{icon}</div>
                        <div>
                            <div class="alert-time">{sev} | {alert['type'].replace('_', ' ')}</div>
                            <div class="alert-text">{alert['description']}</div>
                            <div style="color:#475569;font-size:0.7rem;margin-top:2px;">Rule: {alert.get('rule', 'N/A')}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    if "calculation" in alert:
                        calc = alert["calculation"]
                        st.markdown(f"""
                        <div style="background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:10px;margin:4px 0 10px 0;font-size:0.75rem;font-family:'Consolas',monospace;">
                            Opening:    Rs {calc.get('opening', 0):>10,.2f}<br>
                            + Sales:    Rs {calc.get('cash_sales', 0):>10,.2f}<br>
                            - Petty:    Rs {calc.get('petty_cash', 0):>10,.2f}<br>
                            ─────────────────────<br>
                            Expected:   Rs {calc.get('expected', 0):>10,.2f}<br>
                            Actual:     Rs {calc.get('actual', 0):>10,.2f}<br>
                            <strong style="color:#ef4444;">Difference: Rs {calc.get('difference', 0):>10,.2f}</strong>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="alert-item alert-info-card">
                    <div class="alert-icon">✅</div>
                    <div class="alert-text" style="color:#22c55e;">No reconciliation alerts. Cash tallies!</div>
                </div>
                """, unsafe_allow_html=True)

        # Button to start new shift
        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        if st.button("🔄 Start New Shift", use_container_width=True):
            st.session_state.shift_result = None
            st.rerun()

    # ---- No shift active, no result ----
    else:
        st.markdown("""
        <div class="explain-box" style="text-align:center;padding:40px;">
            <div style="font-size:2.5rem;margin-bottom:12px;">💰</div>
            <div style="font-size:1.1rem;color:#e2e8f0;margin-bottom:8px;">No Active Shift</div>
            <div style="font-size:0.85rem;color:#475569;">
                Use the sidebar to <strong>Start a Shift</strong>. During the shift you can
                log petty cash entries and at the end, reconcile the cash drawer.
            </div>
        </div>
        """, unsafe_allow_html=True)


# ==============================================================
# FOOTER
# ==============================================================
st.markdown("""
<div class="footer">
    PetPooja Theft Detection & Cash Reconciliation System v2.0 &nbsp;-&nbsp;
    Powered by YOLOv8 + MediaPipe + OpenCV &nbsp;-&nbsp;
    Hackathon 2026
</div>
""", unsafe_allow_html=True)

# ==============================================================
# AUTO-REFRESH
# ==============================================================
st.session_state.tick += 1
time.sleep(1.2)
st.rerun()
