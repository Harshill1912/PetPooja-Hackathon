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
import tempfile

# ---- Import AI subsystems ----
from video_processor.ai_bridge import DashboardAIBridge
from video_processor.note_detector import NoteDetector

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

# Initialize AI Bridge
if "ai_bridge" not in st.session_state:
    st.session_state.ai_bridge = DashboardAIBridge(APP_CONFIG)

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

    /* Transaction Tracker Cards */
    .txn-card {
        background: linear-gradient(135deg, #111827 0%, #0f172a 100%);
        border: 1px solid #1e293b; border-radius: 12px;
        padding: 16px 18px; margin-bottom: 8px;
    }
    .txn-card-skimming {
        border-color: #7f1d1d !important;
        background: linear-gradient(135deg, #1a0808 0%, #200a0a 100%) !important;
    }
    .txn-card-ok {
        border-color: #064e3b !important;
    }
    .txn-header {
        display: flex; justify-content: space-between; align-items: center;
        margin-bottom: 10px;
    }
    .txn-id { font-size: 0.78rem; color: #94a3b8; font-family: 'Consolas', monospace; }
    .txn-amount { font-size: 1.1rem; font-weight: 700; }
    .txn-bar-container {
        background: #1e293b; border-radius: 6px; height: 24px; overflow: hidden;
        display: flex; margin: 6px 0;
    }
    .txn-bar-deposit {
        background: linear-gradient(90deg, #059669, #34d399);
        height: 100%; display: flex; align-items: center; justify-content: center;
        font-size: 0.68rem; font-weight: 700; color: #064e3b;
    }
    .txn-bar-divert {
        background: linear-gradient(90deg, #dc2626, #f87171);
        height: 100%; display: flex; align-items: center; justify-content: center;
        font-size: 0.68rem; font-weight: 700; color: #7f1d1d;
    }
    .txn-detail-row {
        display: flex; justify-content: space-between; font-size: 0.78rem;
        padding: 3px 0; color: #94a3b8;
    }
    .txn-live-pulse {
        display: inline-block; width: 8px; height: 8px; background: #f59e0b;
        border-radius: 50%; margin-right: 6px; animation: pulse 1s infinite;
    }

    /* Signal Cards */
    .signal-ok { border-left: 3px solid #22c55e; }
    .signal-warn { border-left: 3px solid #f59e0b; }
    .signal-danger { border-left: 3px solid #ef4444; }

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
# MOCK DATA: Per-Transaction Cash Tracking
# ==============================================================

DEMO_DENOMINATIONS = [10, 20, 50, 100, 200, 500]
DENOM_COLOURS = {
    10: "#8B5E3C", 20: "#7CB342", 50: "#2196F3",
    100: "#CE93D8", 200: "#FFD600", 500: "#90A4AE",
}
DENOM_LABELS = {
    10: "Rs10 Brown", 20: "Rs20 Green", 50: "Rs50 Blue",
    100: "Rs100 Lavender", 200: "Rs200 Yellow", 500: "Rs500 Grey",
}


def _make_notes_for_amount(amount: int) -> list:
    """
    Simulate realistic Indian currency notes for a given amount.
    E.g., Rs400 → [100, 100, 100, 100] or [200, 100, 100] etc.
    """
    notes = []
    remaining = amount
    for denom in [500, 200, 100, 50, 20, 10]:
        while remaining >= denom:
            notes.append(denom)
            remaining -= denom
            if random.random() < 0.3 and remaining >= 10:
                break  # occasionally use smaller notes
    return notes


def generate_mock_transaction(tick: int) -> dict | None:
    """
    Simulate a per-transaction cash tracking result WITH denomination breakdown.
    Returns a completed transaction every ~8 ticks (some normal, some skimming).

    Example skimming: POS=Rs400, customer gives 4x Rs100
      → 3 notes (Rs300) deposited, 1 note (Rs100) stolen
    """
    if tick % 8 != 0:
        return None

    txn_id = f"TXN-{tick:04d}"
    pos_amount = random.choice([120, 250, 350, 400, 480, 560, 680, 800, 1000])

    # Generate realistic notes
    all_notes = _make_notes_for_amount(pos_amount)
    notes_total = len(all_notes)

    # ~25% chance of skimming scenario
    if random.random() < 0.25 and notes_total >= 2:
        # Steal 1-3 notes
        steal_count = random.randint(1, min(3, notes_total - 1))
        random.shuffle(all_notes)
        diverted_notes = all_notes[:steal_count]
        deposited_notes = all_notes[steal_count:]
        is_skimming = True
    else:
        deposited_notes = all_notes
        diverted_notes = []
        is_skimming = False

    notes_deposited = len(deposited_notes)
    notes_diverted = len(diverted_notes)
    rupees_deposited = sum(deposited_notes)
    rupees_diverted = sum(diverted_notes)

    deposit_ratio = round(notes_deposited / max(notes_total, 1), 2)
    divert_ratio = round(notes_diverted / max(notes_total, 1), 2)

    # Build denomination log
    denom_log = []
    for d in deposited_notes:
        denom_log.append({"denomination": d, "location": "drawer", "timestamp_ms": time.time() * 1000})
    for d in diverted_notes:
        denom_log.append({"denomination": d, "location": "diverted", "timestamp_ms": time.time() * 1000})

    return {
        "transaction_id": txn_id,
        "pos_amount": pos_amount,
        "notes_deposited": notes_deposited,
        "notes_diverted": notes_diverted,
        "total_notes_seen": notes_total,
        "deposit_events": notes_deposited,
        "divert_events": notes_diverted,
        "deposit_ratio": deposit_ratio,
        "divert_ratio": divert_ratio,
        "estimated_deposit": rupees_deposited,
        "estimated_theft": rupees_diverted,
        "rupees_deposited": rupees_deposited,
        "rupees_diverted": rupees_diverted,
        "denomination_log": denom_log,
        "deposited_notes": deposited_notes,
        "diverted_notes": diverted_notes,
        "estimation_method": "denomination",
        "is_skimming": is_skimming,
        "close_reason": "timeout",
        "duration_sec": round(random.uniform(5, 15), 1),
        "timestamp": time.time(),
    }


def get_mock_live_tracking(tick: int) -> dict | None:
    """Simulate a live in-progress transaction being tracked with denominations."""
    phase = tick % 8
    if phase == 0 or phase > 6:
        return None
    pos_amount = random.choice([250, 350, 400, 600])
    all_notes = _make_notes_for_amount(pos_amount)
    notes_so_far = min(phase, len(all_notes))
    deposited_notes = all_notes[:max(1, notes_so_far - (1 if phase > 4 else 0))]
    diverted_notes = all_notes[len(deposited_notes):notes_so_far]
    deposited = len(deposited_notes)
    diverted = len(diverted_notes)
    total = deposited + diverted
    return {
        "transaction_id": f"TXN-{tick - phase:04d}",
        "pos_amount": pos_amount,
        "notes_deposited": deposited,
        "notes_diverted": diverted,
        "total_notes": total,
        "deposit_ratio": round(deposited / max(total, 1), 2),
        "divert_ratio": round(diverted / max(total, 1), 2),
        "estimated_deposit": sum(deposited_notes),
        "estimated_theft": sum(diverted_notes),
        "rupees_deposited": sum(deposited_notes),
        "rupees_diverted": sum(diverted_notes),
        "deposited_notes": deposited_notes,
        "diverted_notes": diverted_notes,
        "elapsed_sec": round(phase * 2.0, 1),
        "remaining_sec": round((7 - phase) * 2.0, 1),
        "status": "TRACKING",
    }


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

# ---- Transaction tracking state ----
if "txn_history" not in st.session_state:
    st.session_state.txn_history = deque(maxlen=50)
if "txn_theft_total" not in st.session_state:
    st.session_state.txn_theft_total = 0.0
if "txn_count" not in st.session_state:
    st.session_state.txn_count = 0
if "txn_skimming_count" not in st.session_state:
    st.session_state.txn_skimming_count = 0

# ---- Real-time Transaction Tracking State ----
if "realtime_tracker" not in st.session_state:
    from anomaly_engine.transaction_tracker import TransactionTracker
    st.session_state.realtime_tracker = TransactionTracker(APP_CONFIG)

# ---- Note Detection State ----
if "note_detector" not in st.session_state:
    st.session_state.note_detector = NoteDetector()
if "note_detection_result" not in st.session_state:
    st.session_state.note_detection_result = None
if "note_batch_result" not in st.session_state:
    st.session_state.note_batch_result = None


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
        if st.button("▶ Start Shift", type="primary", width="stretch"):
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

        if st.button("💸 Log Petty Cash", width="stretch"):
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
        if st.button("⏹ End Shift & Reconcile", type="primary", width="stretch"):
            if st.session_state.shift_active:
                try:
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
                except ValueError as e:
                    st.error(f"Error: {e}")
            else:
                st.warning("No active shift found. Please start a shift first.")

    st.markdown("---")
    st.markdown("### 📽️ Video Source")
    source_type = st.radio("Select Source", [
        "Simulation (Demo)", "Live Webcam", "Dataset Videos", "Upload Video"
    ], label_visibility="collapsed")

    video_source = None
    if source_type == "Live Webcam":
        video_source = 0
    elif source_type == "Dataset Videos":
        # Load videos from the dataset folder
        _dataset_dir = r"C:\Users\hhars\OneDrive\Desktop\dataset"
        if os.path.isdir(_dataset_dir):
            _dataset_files = sorted([
                f for f in os.listdir(_dataset_dir)
                if f.lower().endswith((".mp4", ".avi", ".mov"))
            ])
            if _dataset_files:
                _short_names = []
                for _f in _dataset_files:
                    _sn = _f.replace("WhatsApp Video ", "").replace(".mp4", "")
                    _short_names.append(_sn)
                selected_idx = st.selectbox(
                    "Select Dataset Video",
                    range(len(_dataset_files)),
                    format_func=lambda i: _short_names[i],
                    key="dataset_video_select",
                )
                video_source = os.path.join(_dataset_dir, _dataset_files[selected_idx])
                st.caption(f"📁 {_dataset_files[selected_idx]}")
            else:
                st.warning("No video files found in dataset folder.")
        else:
            st.error(f"Dataset folder not found: {_dataset_dir}")
    elif source_type == "Upload Video":
        uploaded_file = st.file_uploader("Upload a store footage", type=["mp4", "mov", "avi"])
        if uploaded_file:
            file_changed = ("last_uploaded_name" not in st.session_state or 
                            st.session_state.last_uploaded_name != uploaded_file.name)
            
            if file_changed:
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tfile.write(uploaded_file.read())
                tfile.flush()
                st.session_state.uploaded_video_path = tfile.name
                st.session_state.last_uploaded_name = uploaded_file.name
            
            video_source = st.session_state.uploaded_video_path
        else:
            video_source = None
            if "cap" in st.session_state:
                st.session_state.cap.release()
                del st.session_state.cap
                st.session_state.last_source = None

    if video_source is not None:
        if "cap" not in st.session_state or st.session_state.get("last_source") != video_source:
            if "cap" in st.session_state:
                st.session_state.cap.release()
            st.session_state.cap = cv2.VideoCapture(video_source)
            st.session_state.last_source = video_source
            # RESET STATE for new source
            st.session_state.alerts = deque(maxlen=50)
            st.session_state.timeline = deque(maxlen=50)
            st.session_state.txn_history = deque(maxlen=50)
            st.session_state.txn_theft_total = 0.0
            st.session_state.txn_count = 0
            st.session_state.txn_skimming_count = 0
            st.session_state.ai_bridge.reset_for_new_source()
            from anomaly_engine.transaction_tracker import TransactionTracker
            st.session_state.realtime_tracker = TransactionTracker(APP_CONFIG)
            st.session_state.note_detector = NoteDetector()
            st.session_state.note_detection_result = None
            if source_type == "Live Webcam":
                _src_label = "Laptop Webcam"
            elif source_type == "Dataset Videos":
                _src_label = f"Dataset: {os.path.basename(str(video_source))}"
            else:
                _src_label = "Uploaded File"
            st.success(f"Video source loaded: {_src_label}")
    elif source_type != "Simulation (Demo)" and video_source is not None:
        pass

    is_realtime = source_type != "Simulation (Demo)" and st.session_state.get("cap") is not None

    if is_realtime:
        st.markdown("---")
        st.markdown("### 🚥 POS Simulation")
        sim_amount = st.selectbox("Simulate POS Sale Amount", [100, 200, 300, 400, 500, 1000], index=3)
        assumed_denom = st.selectbox("Assumed Denomination", [100, 200, 500], index=0, key="assumed_denom")
        if st.button("🛒 Send POS CASH_SALE", width="stretch"):
            txn_id = f"LIVE-{int(time.time())}"
            pos_event = {
                "event_type": "CASH_SALE",
                "transaction_id": txn_id,
                "amount": sim_amount,
                "assumed_denomination": assumed_denom,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            st.session_state.realtime_tracker.on_pos_event(pos_event)
            # Forward to AI bridge + currency pipeline
            st.session_state.ai_bridge.on_pos_event(pos_event)
            st.success(f"POS Event Sent: {txn_id} (Rs {sim_amount}, {assumed_denom}/note)")
            st.session_state.timeline.appendleft({
                "time": datetime.now().strftime("%H:%M:%S"),
                "event": f"POS: CASH_SALE Rs{sim_amount} ({txn_id})",
                "match": True,
                "source": "REALTIME POS",
            })


# ==============================================================
# GET CURRENT DETECTION DATA
# ==============================================================

if is_realtime:
    cap = st.session_state.cap
    
    # Check if camera is still open
    if not cap.isOpened():
        cap.open(st.session_state.last_source)
    
    ret, frame_raw = cap.read()
    if not ret:
        if source_type in ("Upload Video", "Dataset Videos"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame_raw = cap.read()
            st.session_state.ai_bridge.note_detector.reset()
            st.session_state.note_detection_result = None
        elif source_type == "Live Webcam":
            # Webcam frame drop — retry once
            ret, frame_raw = cap.read()
            if not ret:
                cap.release()
                cap = cv2.VideoCapture(st.session_state.last_source)
                st.session_state.cap = cap
                ret, frame_raw = cap.read()

    if ret:
        # PROCESS with AI Bridge
        ai_result = st.session_state.ai_bridge.process_frame(frame_raw)
        frame = st.session_state.ai_bridge.get_annotated_frame(frame_raw, ai_result)
        
        # Store full AI result for cross-tab use
        st.session_state.last_ai_result = ai_result

        # Map AI result to dashboard 'data' object
        _action = ai_result.get("action") or {}
        _pose = ai_result.get("pose_anomaly") or {}
        _pos_ov = ai_result.get("pos_overlay") or {}
        data = {
            "drawer_state": ai_result["drawer"]["state"].upper(),
            "drawer_confidence": ai_result["drawer"].get("confidence", 0.9),
            "drawer_method": ai_result["drawer"].get("method", ""),
            "drawer_ssim": ai_result["drawer"].get("ssim", 0),
            "drawer_edge_change": ai_result["drawer"].get("edge_change", 0),
            "drawer_motion": ai_result["drawer"].get("motion", 0),
            "drawer_ftf_diff": ai_result["drawer"].get("ftf_diff", 0),
            "drawer_content": ai_result["drawer"].get("content", 0),
            "pos_authorized": st.session_state.ai_bridge.pos_authorized,
            "person_detected": ai_result["person"]["present"],
            "person_count": ai_result["person"].get("count", 0),
            "person_in_zone": ai_result["person"].get("in_cashier_zone", False),
            "hand_activity": _action.get("action", "idle").replace("_", " ").title(),
            "hands_visible": _action.get("hands_visible", False),
            "hand_velocity": _action.get("velocity", 0.0),
            "hand_direction": _action.get("direction", "static"),
            "is_gripping": _action.get("is_gripping", False),
            "grip_confidence": _action.get("grip_confidence", 0.0),
            "two_hand_alert": _action.get("two_hand_alert", False),
            "suspicion_score": ai_result["suspicion_score"],
            "risk_level": ai_result["risk_level"],
            "alert_type": ai_result["alerts"][0]["type"] if ai_result["alerts"] else "NONE",
            "is_anomaly": len(ai_result["alerts"]) > 0 or ai_result["risk_level"] == "CRITICAL",
            # PoseLift pose anomaly
            "pose_anomaly_score": _pose.get("anomaly_score", 0.0),
            "pose_anomaly_type": _pose.get("anomaly_type", "NO_POSE"),
            "pose_calibrated": _pose.get("is_calibrated", False),
            "pose_calibration_pct": _pose.get("calibration_progress", 0),
            # POS overlay (Envysion/Genetec)
            "pos_active_txn": _pos_ov.get("active_txn"),
            "pos_recent_events": _pos_ov.get("recent_events", []),
        }

        # Sync bridge alerts to dashboard feed
        for alert in ai_result["alerts"]:
             st.session_state.alerts.appendleft({
                "time": datetime.fromtimestamp(alert["time"]).strftime("%H:%M:%S"),
                "severity": alert["severity"],
                "type": alert["type"],
                "description": alert["description"],
                "rules": [f"AI Score: {alert['score']}"],
                "score": alert["score"],
            })
        
        # UPDATE Real-time Tracker with cash count
        st.session_state.realtime_tracker.on_video_frame(ai_result["cash"])
        
        # CHECK for completed real-time transactions
        rt_completed = st.session_state.realtime_tracker.get_all_completed()
        for rt_txn in rt_completed:
            st.session_state.txn_history.appendleft(rt_txn)
            st.session_state.txn_count += 1
            if rt_txn["is_skimming"]:
                st.session_state.txn_skimming_count += 1
                st.session_state.txn_theft_total += rt_txn["estimated_theft"]
                # Display alert for real skimming
                st.session_state.alerts.appendleft({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "severity": "CRITICAL" if rt_txn["estimated_theft"] >= 300 else "HIGH",
                    "type": "CASH_SKIMMING",
                    "description": f"LIVE SKIMMING: {rt_txn['transaction_id']} | Stolen Rs{rt_txn['estimated_theft']}",
                    "rules": ["Real-time note diversion detection"],
                    "score": rt_txn["divert_ratio"]
                })
        
        # (alerts already synced above — no duplicate push)

        # ── Note Detection (denomination identification) — from AI Bridge ──
        nd_result = ai_result.get("note_detection", {})
        st.session_state.note_detection_result = nd_result
        # Sync bridge's note detector to session state for tab access
        st.session_state.note_detector = st.session_state.ai_bridge.note_detector

        if nd_result.get("new_deposit"):
            dep = nd_result["new_deposit"]
            st.session_state.timeline.appendleft({
                "time": datetime.now().strftime("%H:%M:%S"),
                "event": f"NOTE DETECTED: {dep['label']} ({dep['confidence']:.0%}) deposited (Total: Rs {nd_result['total_amount']})",
                "match": True,
                "source": "CURRENCY AI",
            })

        # Get live tracking info for the UI
        mock_live = st.session_state.realtime_tracker.get_live_status()
    else:
        # Fallback to mock if camera fails
        data = get_mock_scenario(st.session_state.tick)
        frame = generate_mock_frame(data, st.session_state.tick)
        mock_live = None
        st.session_state.last_ai_result = None
else:
    # Simulation Mode
    data = get_mock_scenario(st.session_state.tick)
    frame = generate_mock_frame(data, st.session_state.tick)
    mock_live = None
    st.session_state.last_ai_result = None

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
        "TWO_HAND_THEFT": "CRITICAL", "FAST_GRAB_ANOMALY": "HIGH",
        "CONCEALMENT_ANOMALY": "WARNING", "CASH_SKIMMING": "CRITICAL",
        "PARTIAL_CASH_DEPOSIT_ALERT": "HIGH", "UNAUTHORIZED_REMOVAL": "HIGH",
        "POSE_ANOMALY": "HIGH",
    }
    descriptions = {
        "LOGICAL_ANOMALY": "Cash drawer opened without corresponding POS command.",
        "PHYSICAL_ANOMALY": "Cash drawer accessed while station is unattended.",
        "BEHAVIORAL_ANOMALY": f"Suspicious hand movement ('{data['hand_activity']}') during authorized access.",
        "TWO_HAND_THEFT": f"Two-hand theft pattern detected! One hand at drawer, other at pocket. Grip: {data.get('is_gripping', False)}",
        "FAST_GRAB_ANOMALY": f"Fast grab from drawer! Velocity: {data.get('hand_velocity', 0):.2f}, Direction: {data.get('hand_direction', 'unknown')}",
        "CONCEALMENT_ANOMALY": "Hands hidden for extended period — possible concealment of stolen cash.",
        "CASH_SKIMMING": f"Cash skimming detected — estimated theft amount flagged.",
        "PARTIAL_CASH_DEPOSIT_ALERT": "Fewer notes deposited than expected from POS amount.",
        "POSE_ANOMALY": f"PoseLift: Body pose deviation ({data.get('pose_anomaly_type', 'unknown')}) — z-score {data.get('pose_anomaly_score', 0):.2f} exceeds threshold.",
    }
    rules_violated = {
        "LOGICAL_ANOMALY": ["Drawer Open <-> POS Command Mismatch", "No event within +/-2s window"],
        "PHYSICAL_ANOMALY": ["Unattended Station + Drawer Access", "No biller at counter"],
        "BEHAVIORAL_ANOMALY": [f"Suspicious Hand Movement: {data['hand_activity']}", f"Suspicion: {data['suspicion_score']:.2f} > 0.50"],
        "TWO_HAND_THEFT": ["One hand in drawer region", "Other hand in pocket region", f"Grip: {data.get('is_gripping', False)}"],
        "FAST_GRAB_ANOMALY": [f"High velocity: {data.get('hand_velocity', 0):.2f}", f"Direction: {data.get('hand_direction', 'unknown')}", "Recent hand near drawer"],
        "CONCEALMENT_ANOMALY": ["Hands not visible for >0.8s", "Possible cash concealment"],
        "CASH_SKIMMING": ["Divert ratio exceeds threshold", "Absolute theft amount exceeds minimum"],
        "PARTIAL_CASH_DEPOSIT_ALERT": ["Detected insertions < expected", "POS correlation shortfall"],
        "POSE_ANOMALY": [f"PoseLift z-score: {data.get('pose_anomaly_score', 0):.2f}", f"Type: {data.get('pose_anomaly_type', 'unknown')}", "Statistical deviation from learned normal pose"],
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

# ---- Generate mock transaction results (ONLY in simulation mode) ----
if not is_realtime:
    mock_txn = generate_mock_transaction(st.session_state.tick)
    if mock_txn:
        st.session_state.txn_history.appendleft(mock_txn)
        st.session_state.txn_count += 1
        if mock_txn["is_skimming"]:
            st.session_state.txn_skimming_count += 1
            st.session_state.txn_theft_total += mock_txn["estimated_theft"]
            dep_str = "+".join(f"Rs{d}" for d in mock_txn.get("deposited_notes", []))
            div_str = "+".join(f"Rs{d}" for d in mock_txn.get("diverted_notes", []))
            st.session_state.alerts.appendleft({
                "time": now.strftime("%H:%M:%S.") + f"{st.session_state.tick % 1000:03d}",
                "severity": "CRITICAL" if mock_txn["estimated_theft"] >= 300 else "HIGH",
                "type": "CASH_SKIMMING",
                "description": (
                    f"Cash skimming in {mock_txn['transaction_id']}: "
                    f"POS Rs{mock_txn['pos_amount']:.0f}, deposited Rs{mock_txn['estimated_deposit']:.0f} [{dep_str}], "
                    f"STOLEN Rs{mock_txn['estimated_theft']:.0f} [{div_str}]"
                ),
                "rules": [
                    f"Deposited: {mock_txn['notes_deposited']} notes [{dep_str}] = Rs{mock_txn['estimated_deposit']:.0f}",
                    f"Stolen: {mock_txn['notes_diverted']} notes [{div_str}] = Rs{mock_txn['estimated_theft']:.0f}",
                    f"Divert ratio: {mock_txn['divert_ratio']:.0%} (threshold: 20%)",
                ],
                "score": min(mock_txn["divert_ratio"] + 0.3, 1.0),
            })
    # Mock live tracking only in simulation mode
    if mock_live is None:
        mock_live = get_mock_live_tracking(st.session_state.tick)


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
# TAB LAYOUT — Detection | Cash Tracking | Reconciliation
# ==============================================================
tab_detection, tab_txn, tab_notes, tab_currency, tab_recon = st.tabs([
    "🎥 Live Detection",
    "💸 Cash Tracking",
    "🪙 Note Detection",
    "🔍 Currency Pipeline",
    "💰 Reconciliation",
])

# ==============================================================
# TAB 1: LIVE DETECTION (existing)
# ==============================================================
with tab_detection:
    col_video, col_status = st.columns([3, 2], gap="medium")

    with col_video:
        st.markdown('<div class="section-header">📷 LIVE VIDEO FEED - CAM-01</div>', unsafe_allow_html=True)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        st.image(img, width="stretch")

    with col_status:
        st.markdown('<div class="section-header">📊 SYSTEM STATUS</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            badge = "badge-safe" if data["drawer_state"] == "CLOSED" else "badge-danger"
            icon = "🔒" if data["drawer_state"] == "CLOSED" else "🔓"
            method_str = f' [{data.get("drawer_method", "")}]' if is_realtime and data.get("drawer_method") else ""
            st.markdown(f'<div class="metric-card"><div class="metric-label">Drawer Status</div><div class="metric-value {badge}">{icon} {data["drawer_state"]}{method_str}</div></div>', unsafe_allow_html=True)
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
            zone_txt = " (IN ZONE)" if data.get("person_in_zone") else ""
            label = f"DETECTED{zone_txt}" if data["person_detected"] else "ABSENT"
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
            SUS_ACTIONS = ("Hand To Pocket", "Concealment", "Reaching Into Drawer",
                           "Fast Grab", "Two Hand Theft")
            is_sus = act in SUS_ACTIONS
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

        # ── PRODUCTION AI SIGNALS (only in real-time mode) ──
        if is_realtime:
            st.markdown('<div class="section-header" style="margin-top:10px;">🧠 AI DETECTION SIGNALS</div>', unsafe_allow_html=True)

            vel = data.get("hand_velocity", 0.0)
            direction = data.get("hand_direction", "static")
            gripping = data.get("is_gripping", False)
            grip_conf = data.get("grip_confidence", 0.0)
            two_hand = data.get("two_hand_alert", False)
            hands_vis = data.get("hands_visible", False)

            vel_col = "#ef4444" if vel > 0.3 else "#f59e0b" if vel > 0.1 else "#22c55e"
            grip_col = "#ef4444" if gripping else "#22c55e"
            two_col = "#ef4444" if two_hand else "#22c55e"
            hand_col = "#22c55e" if hands_vis else "#f59e0b"

            st.markdown(f"""
            <div style="background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:12px;font-size:0.78rem;">
                <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                    <span style="color:#64748b;">Hands</span>
                    <span style="color:{hand_col};font-weight:700;">{'VISIBLE' if hands_vis else 'HIDDEN'}</span>
                </div>
                <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                    <span style="color:#64748b;">Velocity</span>
                    <span style="color:{vel_col};font-weight:700;">{vel:.3f} [{direction}]</span>
                </div>
                <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                    <span style="color:#64748b;">Grip Detected</span>
                    <span style="color:{grip_col};font-weight:700;">{'YES' if gripping else 'NO'} ({grip_conf:.0%})</span>
                </div>
                <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                    <span style="color:#64748b;">Two-Hand Alert</span>
                    <span style="color:{two_col};font-weight:700;">{'ALERT' if two_hand else 'OK'}</span>
                </div>
                <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                    <span style="color:#64748b;">Drawer Method</span>
                    <span style="color:#94a3b8;font-weight:600;">{data.get('drawer_method', 'N/A').upper()}</span>
                </div>
                <div style="display:flex;justify-content:space-between;margin-bottom:6px;">
                    <span style="color:#64748b;">Pose Anomaly</span>
                    <span style="color:{'#ef4444' if data.get('pose_anomaly_score',0)>2.5 else '#22c55e'};font-weight:700;">
                        {data.get('pose_anomaly_type','N/A')} ({data.get('pose_anomaly_score',0):.1f})
                    </span>
                </div>
                <div style="display:flex;justify-content:space-between;">
                    <span style="color:#64748b;">POS Corr.</span>
                    <span style="color:#22c55e;font-weight:600;">
                        {'ACTIVE' if data.get('pos_active_txn') else 'IDLE'}
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Production AI Detection Breakdown (real-time only) ──
    if is_realtime and st.session_state.get("last_ai_result"):
        st.markdown('<div class="section-header">🔬 PRODUCTION AI — 10-SIGNAL DETECTION BREAKDOWN (PoseLift + Envysion + Genetec)</div>', unsafe_allow_html=True)
        _air = st.session_state.last_ai_result

        def _signal_card(title, value, status_ok, detail=""):
            col_ok = "#22c55e" if status_ok else "#ef4444"
            icon = "✅" if status_ok else "⚠️"
            return f"""<div class="metric-card" style="padding:10px 8px;">
                <div class="metric-label" style="font-size:0.58rem;">{title}</div>
                <div class="metric-value" style="color:{col_ok};font-size:0.88rem;">{icon} {value}</div>
                <div style="color:#475569;font-size:0.58rem;margin-top:2px;">{detail}</div>
            </div>"""

        _drawer = _air["drawer"]
        _person = _air["person"]
        _action = _air.get("action") or {}
        _currency = _air.get("currency") or {}
        _pose_a = _air.get("pose_anomaly") or {}
        _pos_ov = _air.get("pos_overlay") or {}

        # Row 1: 5 signals
        s1, s2, s3, s4, s5 = st.columns(5)
        with s1:
            ok = _drawer["state"] == "closed" or (data["pos_authorized"] and _drawer["state"] == "open")
            st.markdown(_signal_card(
                "1. Drawer (5-sig)",
                _drawer["state"].upper(),
                ok,
                f"Conf: {_drawer.get('confidence', 0):.0%} | {_drawer.get('method', '')}"
            ), unsafe_allow_html=True)
        with s2:
            st.markdown(_signal_card(
                "2. Person (Zone)",
                f"{_person.get('count', 0)} in zone",
                _person["present"],
                f"YOLOv8n + Zone filter"
            ), unsafe_allow_html=True)
        with s3:
            _act = _action.get("action", "idle")
            ok = _act in ("standard_handling", "idle", "cash_handling", "no_mediapipe")
            st.markdown(_signal_card(
                "3. Hand Action",
                _act.replace("_", " ").title(),
                ok,
                f"Score: {_action.get('suspicion_score', 0):.2f}"
            ), unsafe_allow_html=True)
        with s4:
            vel = _action.get("velocity", 0)
            ok = vel < 0.3
            st.markdown(_signal_card(
                "4. Velocity",
                f"{vel:.3f}",
                ok,
                _action.get("direction", "static")
            ), unsafe_allow_html=True)
        with s5:
            grip = _action.get("is_gripping", False)
            st.markdown(_signal_card(
                "5. Grip Detect",
                "GRIPPING" if grip else "OPEN",
                not grip,
                f"Conf: {_action.get('grip_confidence', 0):.0%}"
            ), unsafe_allow_html=True)

        # Row 2: 5 more signals
        s6, s7, s8, s9, s10 = st.columns(5)
        with s6:
            two = _action.get("two_hand_alert", False)
            st.markdown(_signal_card(
                "6. Two-Hand",
                "ALERT" if two else "OK",
                not two,
                "drawer+pocket" if two else "normal"
            ), unsafe_allow_html=True)
        with s7:
            ins = _currency.get("total_insertions", 0)
            trks = _currency.get("confirmed_tracks", 0)
            st.markdown(_signal_card(
                "7. Currency",
                f"{ins} inserted",
                True,
                f"Tracks: {trks}"
            ), unsafe_allow_html=True)
        with s8:
            pa_score = _pose_a.get("anomaly_score", 0)
            pa_type = _pose_a.get("anomaly_type", "NO_POSE")
            pa_cal = _pose_a.get("is_calibrated", False)
            if not pa_cal:
                pa_val = f"Cal {_pose_a.get('calibration_progress', 0):.0%}"
                pa_ok = True
                pa_detail = "PoseLift learning..."
            else:
                pa_val = pa_type
                pa_ok = pa_type == "NORMAL"
                pa_detail = f"Z-score: {pa_score:.2f}"
            st.markdown(_signal_card(
                "8. Pose (PoseLift)",
                pa_val,
                pa_ok,
                pa_detail
            ), unsafe_allow_html=True)
        with s9:
            pos_txn = _pos_ov.get("active_txn")
            if pos_txn:
                pos_val = f"Rs{pos_txn['amount']}"
                pos_detail = pos_txn["transaction_id"]
            else:
                pos_val = "IDLE"
                pos_detail = "No active transaction"
            st.markdown(_signal_card(
                "9. POS Overlay",
                pos_val,
                True,
                pos_detail
            ), unsafe_allow_html=True)
        with s10:
            _nd_res = st.session_state.get("note_detection_result") or {}
            nd_total = _nd_res.get("total_amount", 0)
            nd_notes = _nd_res.get("total_notes", 0)
            st.markdown(_signal_card(
                "10. Note Detect",
                f"Rs{nd_total}" if nd_total > 0 else "SCANNING",
                True,
                f"{nd_notes} notes identified"
            ), unsafe_allow_html=True)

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
# TAB 2: REAL-TIME CASH TRACKING (Per-Transaction Skimming)
# ==============================================================
with tab_txn:
    st.markdown('<div class="section-header">💸 REAL-TIME PER-TRANSACTION CASH SKIMMING DETECTION</div>', unsafe_allow_html=True)

    # ── Summary metrics ──
    tc1, tc2, tc3, tc4 = st.columns(4)
    with tc1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Transactions</div>
            <div class="metric-value badge-info">{st.session_state.txn_count}</div>
        </div>""", unsafe_allow_html=True)
    with tc2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Skimming Detected</div>
            <div class="metric-value badge-danger">{st.session_state.txn_skimming_count}</div>
        </div>""", unsafe_allow_html=True)
    with tc3:
        theft_pct = (st.session_state.txn_skimming_count / max(st.session_state.txn_count, 1)) * 100
        badge = "badge-safe" if theft_pct < 10 else "badge-warn" if theft_pct < 25 else "badge-danger"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Skimming Rate</div>
            <div class="metric-value {badge}">{theft_pct:.0f}%</div>
        </div>""", unsafe_allow_html=True)
    with tc4:
        theft_total = st.session_state.txn_theft_total
        badge = "badge-safe" if theft_total < 100 else "badge-warn" if theft_total < 500 else "badge-danger"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Estimated Theft</div>
            <div class="metric-value {badge}">Rs {theft_total:,.0f}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # ── Live tracking panel ──
    col_live, col_history = st.columns([2, 3], gap="medium")

    with col_live:
        st.markdown('<div class="section-header">🔴 LIVE TRACKING</div>', unsafe_allow_html=True)
        if mock_live:
            deposit_pct = mock_live.get("deposit_ratio", 0) * 100
            divert_pct = mock_live.get("divert_ratio", 0) * 100
            total_time = mock_live.get("elapsed_sec", 0) + mock_live.get("remaining_sec", 0)
            progress_pct = mock_live["elapsed_sec"] / total_time * 100 if total_time > 0 else 0
            est_dep = mock_live.get("estimated_deposit", mock_live.get("rupees_deposited", 0))
            est_theft = mock_live.get("estimated_theft", mock_live.get("rupees_diverted", 0))
            n_dep = mock_live.get("notes_deposited", 0)
            n_div = mock_live.get("notes_diverted", 0)

            live_dep_pills = ""
            for d in mock_live.get("deposited_notes", []):
                clr = DENOM_COLOURS.get(d, "#94a3b8")
                live_dep_pills += f'<span style="background:{clr};color:#000;padding:1px 6px;border-radius:10px;font-size:0.62rem;font-weight:700;margin:1px;">Rs{d}</span> '

            live_div_pills = ""
            for d in mock_live.get("diverted_notes", []):
                clr = DENOM_COLOURS.get(d, "#94a3b8")
                live_div_pills += f'<span style="background:{clr};color:#000;padding:1px 6px;border-radius:10px;font-size:0.62rem;font-weight:700;margin:1px;">Rs{d}</span> '

            st.markdown(f"""
            <div class="txn-card" style="border-color:#f59e0b;">
                <div class="txn-header">
                    <div>
                        <span class="txn-live-pulse"></span>
                        <span class="txn-id">{mock_live['transaction_id']}</span>
                    </div>
                    <div class="txn-amount" style="color:#f59e0b;">Rs {mock_live['pos_amount']:.0f}</div>
                </div>
                <div style="font-size:0.72rem;color:#64748b;margin-bottom:6px;">
                    POS Cash Sale — Tracking for {mock_live.get('remaining_sec', 0):.0f}s more
                </div>
                <div style="background:#1e293b;border-radius:6px;height:6px;overflow:hidden;margin-bottom:10px;">
                    <div style="width:{progress_pct:.0f}%;height:100%;background:#f59e0b;border-radius:6px;transition:width 0.3s;"></div>
                </div>
                <div class="txn-bar-container">
                    <div class="txn-bar-deposit" style="width:{max(deposit_pct, 5):.0f}%;">
                        Rs{est_dep:.0f} in drawer
                    </div>
                    {"<div class='txn-bar-divert' style='width:" + f"{max(divert_pct, 5):.0f}" + "%;'>Rs" + f"{est_theft:.0f}" + " diverted</div>" if n_div > 0 else ""}
                </div>
                <div class="txn-detail-row">
                    <span>Deposited</span>
                    <span style="color:#22c55e;">Rs {est_dep:.0f} ({n_dep} notes)</span>
                </div>
                <div class="txn-detail-row">
                    <span>Diverted</span>
                    <span style="color:#ef4444;">Rs {est_theft:.0f} ({n_div} notes)</span>
                </div>
                <div style="margin-top:6px;font-size:0.7rem;">
                    <span style="color:#475569;">Notes in drawer: </span>{live_dep_pills if live_dep_pills else '<span style="color:#334155;">detecting...</span>'}
                </div>
                {"<div style='font-size:0.7rem;'><span style='color:#ef4444;'>Diverted: </span>" + live_div_pills + "</div>" if live_div_pills else ""}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="txn-card" style="text-align:center;padding:30px;">
                <div style="font-size:1.5rem;margin-bottom:8px;">⏳</div>
                <div style="color:#475569;font-size:0.85rem;">
                    Waiting for next cash transaction...
                </div>
                <div style="color:#334155;font-size:0.75rem;margin-top:4px;">
                    A POS CASH_SALE event will trigger tracking.
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── How it works panel (production-grade) ──
        st.markdown('<div class="section-header">🧠 PRODUCTION DETECTION PIPELINE</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="explain-box" style="font-size:0.78rem;">
            <div class="explain-rule">1. <b>POS Event</b> → Opens 15s tracking window</div>
            <div class="explain-rule">2. <b>Drawer Detection</b> → SSIM + Edge + MOG2 (hybrid)</div>
            <div class="explain-rule">3. <b>Person Detection</b> → YOLOv8n + Cashier Zone filter</div>
            <div class="explain-rule">4. <b>Hand Tracking</b> → MediaPipe landmarks + velocity + direction</div>
            <div class="explain-rule">5. <b>Grip Detection</b> → Finger curl analysis (closed fist = holding)</div>
            <div class="explain-rule">6. <b>Two-Hand Check</b> → Drawer + Pocket = CRITICAL alert</div>
            <div class="explain-rule">7. <b>Currency Pipeline</b> → YOLO/Contour → ROI → Hand → Geometry → ByteTrack</div>
            <div class="explain-rule" style="border-left-color:#ef4444;">
                8. <b>Dual Threshold</b> → Divert ratio ≥ 20% OR Theft ≥ Rs50 → CASH SKIMMING
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_history:
        st.markdown('<div class="section-header">📋 TRANSACTION HISTORY</div>', unsafe_allow_html=True)

        txn_list = list(st.session_state.txn_history)[:10]
        if txn_list:
            for txn in txn_list:
                is_skim = txn.get("is_skimming", False)
                card_css = "txn-card-skimming" if is_skim else "txn-card-ok"
                dep_pct = txn.get("deposit_ratio", 0) * 100
                div_pct = txn.get("divert_ratio", 0) * 100
                est_dep = txn.get("estimated_deposit", txn.get("rupees_deposited", 0))
                est_theft = txn.get("estimated_theft", txn.get("rupees_diverted", 0))
                notes_seen = txn.get("total_notes_seen", txn.get("notes_deposited", 0) + txn.get("notes_diverted", 0))
                n_div = txn.get("notes_diverted", 0)
                dur = txn.get("duration_sec", 0)
                method = txn.get("method", txn.get("estimation_method", "ratio"))

                status_icon = "🚨" if is_skim else "✅"
                status_text = "SKIMMING DETECTED" if is_skim else "NORMAL"
                status_color = "#ef4444" if is_skim else "#22c55e"

                ts = datetime.fromtimestamp(txn.get("timestamp", time.time())).strftime("%H:%M:%S")

                dep_notes = txn.get("deposited_notes", [])
                div_notes = txn.get("diverted_notes", [])

                dep_pills = ""
                for d in dep_notes:
                    clr = DENOM_COLOURS.get(d, "#94a3b8")
                    dep_pills += f'<span style="background:{clr};color:#000;padding:1px 6px;border-radius:10px;font-size:0.62rem;font-weight:700;margin:1px;">Rs{d}</span> '

                div_pills = ""
                for d in div_notes:
                    clr = DENOM_COLOURS.get(d, "#94a3b8")
                    div_pills += f'<span style="background:{clr};color:#000;padding:1px 6px;border-radius:10px;font-size:0.62rem;font-weight:700;margin:1px;text-decoration:line-through;">Rs{d}</span> '

                bar_html = f'<div class="txn-bar-deposit" style="width:{max(dep_pct, 5):.0f}%;">Rs{est_dep:.0f} in</div>'
                if n_div > 0:
                    bar_html += f'<div class="txn-bar-divert" style="width:{max(div_pct, 5):.0f}%;">Rs{est_theft:.0f} stolen</div>'

                st.markdown(f"""
                <div class="txn-card {card_css}">
                    <div class="txn-header">
                        <div>
                            <span class="txn-id">{txn.get('transaction_id', 'N/A')}</span>
                            <span style="color:#475569;font-size:0.7rem;margin-left:8px;">{ts}</span>
                            <span style="color:#334155;font-size:0.6rem;margin-left:6px;">[{method}]</span>
                        </div>
                        <div style="display:flex;align-items:center;gap:8px;">
                            <span style="color:{status_color};font-size:0.72rem;font-weight:700;">{status_icon} {status_text}</span>
                            <span class="txn-amount" style="color:{'#ef4444' if is_skim else '#22c55e'};">Rs {txn.get('pos_amount', 0):.0f}</span>
                        </div>
                    </div>
                    <div class="txn-bar-container">{bar_html}</div>
                    <div style="display:flex;gap:16px;font-size:0.75rem;">
                        <div class="txn-detail-row" style="flex:1;">
                            <span>Deposited</span>
                            <span style="color:#22c55e;">Rs {est_dep:.0f} ({dep_pct:.0f}%)</span>
                        </div>
                        <div class="txn-detail-row" style="flex:1;">
                            <span>Stolen</span>
                            <span style="color:#ef4444;">Rs {est_theft:.0f} ({div_pct:.0f}%)</span>
                        </div>
                        <div class="txn-detail-row" style="flex:1;">
                            <span>Notes</span>
                            <span>{notes_seen} total | {dur:.0f}s</span>
                        </div>
                    </div>
                    <div style="margin-top:6px;font-size:0.7rem;">
                        <span style="color:#475569;">Deposited: </span>{dep_pills if dep_pills else '<span style="color:#334155;">—</span>'}
                    </div>
                    {"<div style='font-size:0.7rem;'><span style='color:#475569;'>Stolen: </span>" + div_pills + "</div>" if div_pills else ""}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="txn-card" style="text-align:center;padding:30px;">
                <div style="font-size:1.5rem;margin-bottom:8px;">📋</div>
                <div style="color:#475569;font-size:0.85rem;">
                    No transactions tracked yet.
                </div>
                <div style="color:#334155;font-size:0.75rem;margin-top:4px;">
                    Transactions will appear here as POS cash sales are processed.
                </div>
            </div>
            """, unsafe_allow_html=True)


# ==============================================================
# TAB 3: NOTE DETECTION (Denomination Identification)
# ==============================================================
with tab_notes:
    st.markdown('<div class="section-header">🪙 CURRENCY NOTE DETECTION — DENOMINATION IDENTIFICATION</div>', unsafe_allow_html=True)

    nd = st.session_state.note_detector
    nd_result = st.session_state.note_detection_result or {}

    # ── Mode selector ──
    note_mode = "real-time" if is_realtime else "upload"

    if note_mode == "real-time":
        # ── Real-time note detection results ──
        nc1, nc2, nc3, nc4 = st.columns(4)
        with nc1:
            total_rs = nd.total_amount
            badge = "badge-safe" if total_rs > 0 else "badge-info"
            st.markdown(f'''<div class="metric-card">
                <div class="metric-label">Total in Drawer</div>
                <div class="metric-value {badge}">Rs {total_rs:,}</div>
            </div>''', unsafe_allow_html=True)
        with nc2:
            st.markdown(f'''<div class="metric-card">
                <div class="metric-label">Notes Deposited</div>
                <div class="metric-value badge-info">{nd.total_notes}</div>
            </div>''', unsafe_allow_html=True)
        with nc3:
            notes_in_frame = len(nd_result.get("notes_in_drawer", []))
            st.markdown(f'''<div class="metric-card">
                <div class="metric-label">Notes Visible (Frame)</div>
                <div class="metric-value badge-info">{notes_in_frame}</div>
            </div>''', unsafe_allow_html=True)
        with nc4:
            roi = nd_result.get("container_roi")
            roi_txt = "LOCKED" if nd.roi_locked else "SEARCHING"
            roi_badge = "badge-safe" if nd.roi_locked else "badge-warn"
            st.markdown(f'''<div class="metric-card">
                <div class="metric-label">Drawer ROI</div>
                <div class="metric-value {roi_badge}">{roi_txt}</div>
            </div>''', unsafe_allow_html=True)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        col_denom, col_timeline_nd = st.columns([2, 3], gap="medium")

        with col_denom:
            st.markdown('<div class="section-header">💰 DENOMINATION BREAKDOWN</div>', unsafe_allow_html=True)
            breakdown = nd.get_denomination_breakdown()
            if breakdown:
                denom_html = '<div class="explain-box">'
                for denom, count in breakdown.items():
                    subtotal = denom * count
                    clr = {10: "#8B5E3C", 20: "#7CB342", 50: "#2196F3",
                           100: "#CE93D8", 200: "#FFD600", 500: "#90A4AE"}.get(denom, "#94a3b8")
                    denom_html += f'''
                    <div style="display:flex;justify-content:space-between;align-items:center;
                                padding:8px 12px;margin:4px 0;background:#1e293b;border-radius:8px;
                                border-left:4px solid {clr};">
                        <div style="display:flex;align-items:center;gap:10px;">
                            <span style="background:{clr};color:#000;padding:2px 10px;border-radius:12px;
                                         font-size:0.72rem;font-weight:700;">Rs {denom}</span>
                            <span style="color:#94a3b8;font-size:0.8rem;">x {count}</span>
                        </div>
                        <span style="color:#e2e8f0;font-weight:700;font-size:0.9rem;">Rs {subtotal}</span>
                    </div>'''
                denom_html += f'''
                <div style="display:flex;justify-content:space-between;padding:12px;
                            margin-top:8px;border-top:1px solid #334155;">
                    <span style="color:#64748b;font-weight:700;text-transform:uppercase;
                                 letter-spacing:1px;font-size:0.75rem;">TOTAL</span>
                    <span style="color:#22c55e;font-weight:700;font-size:1.1rem;">Rs {nd.total_amount:,}</span>
                </div></div>'''
                st.markdown(denom_html, unsafe_allow_html=True)
            else:
                st.markdown('''<div class="explain-box" style="text-align:center;padding:30px;">
                    <div style="font-size:2rem;margin-bottom:8px;">🪙</div>
                    <div style="color:#475569;">No notes detected yet.</div>
                    <div style="color:#334155;font-size:0.75rem;margin-top:4px;">
                        Play a video showing notes being placed into a drawer/container.
                    </div>
                </div>''', unsafe_allow_html=True)

            st.markdown('<div class="section-header" style="margin-top:16px;">🧠 MULTI-FEATURE CURRENCY MATCHING ENGINE</div>', unsafe_allow_html=True)
            st.markdown('''<div class="explain-box" style="font-size:0.78rem;">
                <div class="explain-rule">1. <b>Container Detection</b> — HSV segmentation finds drawer ROI</div>
                <div class="explain-rule">2. <b>Frame Differencing</b> — Detects when new note enters drawer</div>
                <div class="explain-rule">3. <b>Skin/White/Dark Masking</b> — Removes interference pixels</div>
                <div class="explain-rule" style="border-left-color:#3b82f6;"><b>5-Signal Matching vs Stored Reference Profiles:</b></div>
                <div class="explain-rule" style="border-left-color:#8b5cf6;">a) HSV Histogram Match (25%) — Bhattacharyya distance</div>
                <div class="explain-rule" style="border-left-color:#ec4899;">b) Dominant Color Distance (30%) — median H,S vs stored</div>
                <div class="explain-rule" style="border-left-color:#f59e0b;">c) Pixel-in-Range % (25%) — % pixels in denomination range</div>
                <div class="explain-rule" style="border-left-color:#06b6d4;">d) Size Ratio (10%) — aspect ratio vs physical dimensions</div>
                <div class="explain-rule" style="border-left-color:#22c55e;">e) Saturation Profile (10%) — H,S range check</div>
                <div style="margin-top:8px;border-top:1px solid #334155;padding-top:8px;">
                <div class="explain-rule" style="border-left-color:#8B5E3C;">Rs 10: Brown (123x63mm, H~14 S~110)</div>
                <div class="explain-rule" style="border-left-color:#7CB342;">Rs 20: Green-Yellow (129x63mm, H~38 S~120)</div>
                <div class="explain-rule" style="border-left-color:#2196F3;">Rs 50: Blue (135x66mm, H~105 S~100)</div>
                <div class="explain-rule" style="border-left-color:#CE93D8;">Rs 100: Lavender (142x66mm, H~135 S~55)</div>
                <div class="explain-rule" style="border-left-color:#FFD600;">Rs 200: Orange (146x66mm, H~12 S~175)</div>
                <div class="explain-rule" style="border-left-color:#90A4AE;">Rs 500: Grey (150x66mm, H~45 S~35)</div>
                </div>
                <div class="explain-rule">4. <b>Ensemble Winner</b> — Weighted sum picks best denomination</div>
                <div class="explain-rule">5. <b>Cooldown</b> — 1.8s between deposits to prevent double-count</div>
                <div style="margin-top:10px;padding:8px 12px;background:#1e293b;border-radius:8px;border-left:3px solid #3b82f6;">
                    <div style="color:#3b82f6;font-weight:700;font-size:0.72rem;margin-bottom:4px;">RESEARCH REFERENCES</div>
                    <div style="color:#94a3b8;font-size:0.68rem;">
                        PoseLift (WACV 2025) — Pose anomaly for retail theft<br>
                        Envysion — Video + POS data correlation<br>
                        Genetec Security Center — Transaction overlay on video
                    </div>
                </div>
            </div>''', unsafe_allow_html=True)

        with col_timeline_nd:
            st.markdown('<div class="section-header">📜 DEPOSIT TIMELINE</div>', unsafe_allow_html=True)
            deposits = nd.deposits
            if deposits:
                for i, dep in enumerate(reversed(deposits[-15:]), 1):
                    clr = {10: "#8B5E3C", 20: "#7CB342", 50: "#2196F3",
                           100: "#CE93D8", 200: "#FFD600", 500: "#90A4AE"}.get(dep["value"], "#94a3b8")
                    running_total = sum(d["value"] for d in deposits[:len(deposits) - i + 1])
                    ts = time.strftime("%H:%M:%S", time.localtime(dep.get("timestamp", time.time())))
                    method_tag = dep.get("method", "match")
                    conf_pct = dep.get("confidence", 0) * 100
                    st.markdown(f'''
                    <div class="timeline-item timeline-match" style="border-left-color:{clr};">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <div>
                                <span class="timeline-time">{dep["time"]:.1f}s</span>
                                <span style="background:{clr};color:#000;padding:2px 8px;border-radius:10px;
                                             font-size:0.68rem;font-weight:700;margin:0 6px;">{dep["label"]}</span>
                                <span style="color:#94a3b8;font-size:0.68rem;">
                                    {conf_pct:.0f}% match
                                </span>
                            </div>
                            <div style="color:#22c55e;font-weight:700;font-size:0.82rem;">
                                Rs {running_total:,}
                            </div>
                        </div>
                    </div>''', unsafe_allow_html=True)
            else:
                st.markdown('''<div class="timeline-item" style="text-align:center;padding:20px;">
                    <span style="color:#475569;">Waiting for note deposits...</span>
                </div>''', unsafe_allow_html=True)

            # Notes currently visible in drawer
            notes_in_drawer = nd_result.get("notes_in_drawer", [])
            if notes_in_drawer:
                st.markdown('<div class="section-header" style="margin-top:16px;">👁 NOTES VISIBLE IN DRAWER (THIS FRAME)</div>', unsafe_allow_html=True)
                pills_html = '<div style="display:flex;flex-wrap:wrap;gap:6px;padding:8px;">'
                for note in notes_in_drawer:
                    clr = {10: "#8B5E3C", 20: "#7CB342", 50: "#2196F3",
                           100: "#CE93D8", 200: "#FFD600", 500: "#90A4AE"}.get(note["value"], "#94a3b8")
                    pills_html += f'''<span style="background:{clr};color:#000;padding:4px 12px;
                                               border-radius:14px;font-size:0.75rem;font-weight:700;">
                        {note["label"]} ({note["confidence"]:.0%})</span>'''
                pills_html += '</div>'
                st.markdown(pills_html, unsafe_allow_html=True)

    else:
        # ── Offline mode: batch process a video (Upload OR Dataset) ──
        st.markdown('''<div class="explain-box" style="text-align:center;padding:20px;">
            <div style="font-size:1.2rem;margin-bottom:8px;">📹 Analyze Currency Notes from Video</div>
            <div style="color:#475569;font-size:0.85rem;">
                Upload a video or pick one from the dataset folder, then click Analyze.
            </div>
        </div>''', unsafe_allow_html=True)

        note_src_type = st.radio("Video Source", ["Upload Video", "Dataset Videos"],
                                  horizontal=True, key="note_src_type")

        _note_video_path = None

        if note_src_type == "Upload Video":
            note_video = st.file_uploader("Upload video for note detection",
                                           type=["mp4", "mov", "avi"],
                                           key="note_video_upload")
            if note_video:
                import tempfile
                _ntf = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                _ntf.write(note_video.read())
                _ntf.flush()
                _note_video_path = _ntf.name
        else:
            _nd_dataset_dir = r"C:\Users\hhars\OneDrive\Desktop\dataset"
            if os.path.isdir(_nd_dataset_dir):
                _nd_files = sorted([
                    f for f in os.listdir(_nd_dataset_dir)
                    if f.lower().endswith((".mp4", ".avi", ".mov"))
                ])
                if _nd_files:
                    _nd_short = [f.replace("WhatsApp Video ", "").replace(".mp4", "") for f in _nd_files]
                    _nd_sel = st.selectbox("Select Dataset Video", range(len(_nd_files)),
                                           format_func=lambda i: _nd_short[i],
                                           key="note_dataset_select")
                    _note_video_path = os.path.join(_nd_dataset_dir, _nd_files[_nd_sel])
                    st.caption(f"📁 {_nd_files[_nd_sel]}")
                else:
                    st.warning("No video files found in dataset folder.")
            else:
                st.error(f"Dataset folder not found: {_nd_dataset_dir}")

        if _note_video_path:
            if st.button("🔍 Analyze Currency Notes", type="primary", key="note_analyze_btn"):
                progress_bar = st.progress(0, text="Detecting currency notes...")
                detector = NoteDetector()

                def update_progress(pct):
                    progress_bar.progress(pct, text=f"Processing: {pct:.0%}")

                batch_result = detector.batch_process_video(_note_video_path, update_progress)
                st.session_state.note_batch_result = batch_result
                progress_bar.progress(1.0, text="Detection complete!")

        # Show batch results
        if st.session_state.note_batch_result:
            br = st.session_state.note_batch_result
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

            bc1, bc2, bc3 = st.columns(3)
            with bc1:
                st.markdown(f'''<div class="metric-card">
                    <div class="metric-label">Total Deposited</div>
                    <div class="metric-value badge-safe">Rs {br["total_amount"]:,}</div>
                </div>''', unsafe_allow_html=True)
            with bc2:
                st.markdown(f'''<div class="metric-card">
                    <div class="metric-label">Notes Detected</div>
                    <div class="metric-value badge-info">{br["total_notes"]}</div>
                </div>''', unsafe_allow_html=True)
            with bc3:
                st.markdown(f'''<div class="metric-card">
                    <div class="metric-label">Duration</div>
                    <div class="metric-value badge-info">{br["duration"]:.1f}s</div>
                </div>''', unsafe_allow_html=True)

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

            bcol1, bcol2 = st.columns([2, 3], gap="medium")
            with bcol1:
                st.markdown('<div class="section-header">💰 DENOMINATION BREAKDOWN</div>', unsafe_allow_html=True)
                breakdown = br["breakdown"]
                if breakdown:
                    bhtml = '<div class="explain-box">'
                    for denom, count in breakdown.items():
                        subtotal = denom * count
                        clr = {10: "#8B5E3C", 20: "#7CB342", 50: "#2196F3",
                               100: "#CE93D8", 200: "#FFD600", 500: "#90A4AE"}.get(denom, "#94a3b8")
                        bhtml += f'''
                        <div style="display:flex;justify-content:space-between;align-items:center;
                                    padding:8px 12px;margin:4px 0;background:#1e293b;border-radius:8px;
                                    border-left:4px solid {clr};">
                            <div style="display:flex;align-items:center;gap:10px;">
                                <span style="background:{clr};color:#000;padding:2px 10px;border-radius:12px;
                                             font-size:0.72rem;font-weight:700;">Rs {denom}</span>
                                <span style="color:#94a3b8;font-size:0.8rem;">x {count}</span>
                            </div>
                            <span style="color:#e2e8f0;font-weight:700;">Rs {subtotal}</span>
                        </div>'''
                    bhtml += f'''
                    <div style="display:flex;justify-content:space-between;padding:12px;
                                margin-top:8px;border-top:1px solid #334155;">
                        <span style="color:#64748b;font-weight:700;">TOTAL</span>
                        <span style="color:#22c55e;font-weight:700;font-size:1.1rem;">Rs {br["total_amount"]:,}</span>
                    </div></div>'''
                    st.markdown(bhtml, unsafe_allow_html=True)

            with bcol2:
                st.markdown('<div class="section-header">📜 DEPOSIT TIMELINE</div>', unsafe_allow_html=True)
                for i, dep in enumerate(br["deposits"], 1):
                    clr = {10: "#8B5E3C", 20: "#7CB342", 50: "#2196F3",
                           100: "#CE93D8", 200: "#FFD600", 500: "#90A4AE"}.get(dep["value"], "#94a3b8")
                    running = sum(d["value"] for d in br["deposits"][:i])
                    st.markdown(f'''
                    <div class="timeline-item timeline-match" style="border-left-color:{clr};">
                        <div style="display:flex;justify-content:space-between;">
                            <div>
                                <span class="timeline-time">{dep["time"]:.1f}s</span>
                                <span style="background:{clr};color:#000;padding:2px 8px;border-radius:10px;
                                             font-size:0.68rem;font-weight:700;">{dep["label"]}</span>
                                <span style="color:#94a3b8;font-size:0.75rem;">deposited</span>
                            </div>
                            <span style="color:#22c55e;font-weight:700;">Rs {running:,}</span>
                        </div>
                    </div>''', unsafe_allow_html=True)


# ==============================================================
# TAB 4: CURRENCY INSERTION VERIFICATION PIPELINE
# ==============================================================
with tab_currency:
    st.markdown('<div class="section-header">🔍 CURRENCY INSERTION VERIFICATION PIPELINE</div>', unsafe_allow_html=True)

    # Get pipeline result from latest frame (if available)
    cv_result = {}
    if is_realtime and "ai_bridge" in st.session_state:
        pipeline = st.session_state.ai_bridge.currency_pipeline
        cv_result = {
            "total_insertions": pipeline.crossing.total_insertions,
            "total_alerts": len(pipeline.alert_events),
            "active_tracking": pipeline.correlator.is_tracking,
            "history_count": len(pipeline.correlator.history),
        }

    col_cv_status, col_cv_pipeline = st.columns([1, 2], gap="medium")

    with col_cv_status:
        st.markdown('<div class="section-header">📊 PIPELINE STATUS</div>', unsafe_allow_html=True)

        total_ins = cv_result.get("total_insertions", 0)
        total_alerts = cv_result.get("total_alerts", 0)
        is_tracking = cv_result.get("active_tracking", False)

        ins_badge = "badge-info" if total_ins > 0 else "badge-safe"
        alert_badge = "badge-danger" if total_alerts > 0 else "badge-safe"
        track_badge = "badge-warn" if is_tracking else "badge-safe"

        st.markdown(f"""
        <div class="metric-card" style="margin-bottom:8px;">
            <div class="metric-label">Total Notes Inserted</div>
            <div class="metric-value {ins_badge}">📝 {total_ins}</div>
        </div>
        <div class="metric-card" style="margin-bottom:8px;">
            <div class="metric-label">Partial Deposit Alerts</div>
            <div class="metric-value {alert_badge}">🚨 {total_alerts}</div>
        </div>
        <div class="metric-card" style="margin-bottom:8px;">
            <div class="metric-label">POS Correlation</div>
            <div class="metric-value {track_badge}">{"⏳ TRACKING" if is_tracking else "⏹ IDLE"}</div>
        </div>
        """, unsafe_allow_html=True)

        # Live POS correlation status
        if is_realtime and "ai_bridge" in st.session_state:
            pos_live = pipeline.correlator.get_live_status()
            if pos_live:
                det = pos_live["detected_insert_count"]
                exp = pos_live["expected_insert_count"]
                shortfall = pos_live["shortfall_count"]
                remaining = pos_live["remaining_sec"]
                elapsed = pos_live["elapsed_sec"]
                progress = elapsed / (elapsed + remaining) * 100 if (elapsed + remaining) > 0 else 0

                shortfall_col = "#22c55e" if shortfall == 0 else "#f59e0b" if shortfall <= 1 else "#ef4444"

                pos_card = (
                    f'<div class="txn-card" style="border-color:#f59e0b;margin-top:12px;">'
                    f'<div class="txn-header"><div>'
                    f'<span class="txn-live-pulse"></span>'
                    f'<span class="txn-id">{pos_live["transaction_id"]}</span>'
                    f'</div><div class="txn-amount" style="color:#f59e0b;">Rs {pos_live["bill_amount"]:.0f}</div></div>'
                    f'<div style="font-size:0.72rem;color:#64748b;margin-bottom:6px;">Tracking for {remaining:.0f}s | Denomination: Rs{pos_live["assumed_denomination"]:.0f}</div>'
                    f'<div style="background:#1e293b;border-radius:6px;height:6px;overflow:hidden;margin-bottom:10px;">'
                    f'<div style="width:{progress:.0f}%;height:100%;background:#f59e0b;border-radius:6px;"></div></div>'
                    f'<div class="txn-detail-row"><span>Expected Notes</span><span style="color:#94a3b8;">{exp}</span></div>'
                    f'<div class="txn-detail-row"><span>Detected Insertions</span><span style="color:#22c55e;">{det}</span></div>'
                    f'<div class="txn-detail-row"><span>Shortfall</span><span style="color:{shortfall_col};font-weight:700;">{shortfall}</span></div>'
                    f'</div>'
                )
                st.markdown(pos_card, unsafe_allow_html=True)

    with col_cv_pipeline:
        st.markdown('<div class="section-header">🔗 PIPELINE STAGES (Last Frame)</div>', unsafe_allow_html=True)

        # Get latest frame's currency result
        last_cv = {}
        if is_realtime and "ai_bridge" in st.session_state:
            try:
                # ai_result is computed above in the real-time block
                last_cv = ai_result.get("currency", {})
            except NameError:
                last_cv = {}
                

        raw = last_cv.get("candidates_raw", 0)
        roi = last_cv.get("candidates_roi", 0)
        hand = last_cv.get("candidates_hand", 0)
        geo = last_cv.get("candidates_geo", 0)
        active = last_cv.get("active_tracks", 0)
        confirmed = last_cv.get("confirmed_tracks", 0)

        # Pipeline funnel visualization
        stages = [
            ("1. Candidate Detection", raw, "#3b82f6", "YOLO/Contour detections"),
            ("2. ROI Filtering", roi, "#8b5cf6", "Inside drawer region only"),
            ("3. Hand Association", hand, "#ec4899", "Overlapping with hand"),
            ("4. Geometry Filtering", geo, "#f59e0b", "Aspect ratio 2.0-3.0"),
            ("5. Tracking", active, "#06b6d4", "IoU-based ByteTrack"),
            ("6. Confirmed Tracks", confirmed, "#22c55e", "Stable >= 3 frames"),
        ]

        rows = []
        for label, count, color, desc in stages:
            bar_w = min(count * 25, 100)
            bw = max(bar_w, 2)
            rows.append(
                f'<div style="display:flex;align-items:center;gap:12px;margin-bottom:10px;">'
                f'<div style="width:180px;font-size:0.75rem;color:{color};font-weight:600;">{label}</div>'
                f'<div style="flex:1;background:#1e293b;border-radius:4px;height:20px;overflow:hidden;">'
                f'<div style="width:{bw}%;height:100%;background:{color};border-radius:4px;display:flex;align-items:center;padding-left:6px;font-size:0.65rem;color:#000;font-weight:700;">{count}</div>'
                f'</div>'
                f'<div style="width:160px;font-size:0.65rem;color:#475569;">{desc}</div>'
                f'</div>'
            )
        funnel_html = '<div style="background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:16px;">' + ''.join(rows) + '</div>'
        st.markdown(funnel_html, unsafe_allow_html=True)

        # Recent insertion events
        st.markdown('<div class="section-header" style="margin-top:16px;">📋 INSERTION EVENTS</div>', unsafe_allow_html=True)

        if is_realtime and "ai_bridge" in st.session_state:
            events = list(pipeline.insertion_events)[-10:]
            events.reverse()
            if events:
                ev_parts = []
                for ev in events:
                    ts = time.strftime("%H:%M:%S", time.localtime(ev.timestamp))
                    ev_parts.append(
                        f'<div class="timeline-item timeline-match" style="display:flex;justify-content:space-between;">'
                        f'<span><span class="timeline-time">{ts}</span> CURRENCY_INSERTED (Track #{ev.track_id})</span>'
                        f'<span style="color:#22c55e;font-size:0.72rem;">conf: {ev.confidence:.2f}</span>'
                        f'</div>'
                    )
                st.markdown(''.join(ev_parts), unsafe_allow_html=True)
            else:
                st.markdown('<div class="timeline-item" style="text-align:center;padding:20px;"><span style="color:#475569;">No insertions detected yet. Open the drawer and insert notes.</span></div>', unsafe_allow_html=True)

        # Completed POS correlations
        st.markdown('<div class="section-header" style="margin-top:16px;">📊 POS CORRELATION HISTORY</div>', unsafe_allow_html=True)

        if is_realtime and "ai_bridge" in st.session_state:
            history = list(pipeline.correlator.history)[-10:]
            history.reverse()
            if history:
                for comp in history:
                    is_alert = comp.get("is_partial_deposit", False)
                    card_css = "txn-card-skimming" if is_alert else "txn-card-ok"
                    status_icon = "🚨" if is_alert else "✅"
                    status_text = "PARTIAL DEPOSIT" if is_alert else "FULL DEPOSIT"
                    status_color = "#ef4444" if is_alert else "#22c55e"

                    ts = time.strftime("%H:%M:%S", time.localtime(comp.get("timestamp", 0)))
                    missing = comp.get("estimated_missing_amount", 0)
                    shortfall_col = "#ef4444" if comp.get("shortfall_count", 0) > 0 else "#22c55e"
                    amount_col = "#ef4444" if is_alert else "#22c55e"
                    missing_html = (
                        f"<div class='txn-detail-row'><span>Estimated Missing</span>"
                        f"<span style='color:#ef4444;font-weight:700;'>Rs {missing:.0f}</span></div>"
                        if is_alert else ""
                    )

                    comp_html = (
                        f'<div class="txn-card {card_css}">'
                        f'<div class="txn-header"><div>'
                        f'<span class="txn-id">{comp["transaction_id"]}</span>'
                        f'<span style="color:#475569;font-size:0.7rem;margin-left:8px;">{ts}</span>'
                        f'</div><div style="display:flex;align-items:center;gap:8px;">'
                        f'<span style="color:{status_color};font-size:0.72rem;font-weight:700;">{status_icon} {status_text}</span>'
                        f'<span class="txn-amount" style="color:{amount_col};">Rs {comp["bill_amount"]:.0f}</span>'
                        f'</div></div>'
                        f'<div class="txn-detail-row"><span>Expected Notes</span><span>{comp["expected_insert_count"]}</span></div>'
                        f'<div class="txn-detail-row"><span>Detected Insertions</span><span style="color:#22c55e;">{comp["detected_insert_count"]}</span></div>'
                        f'<div class="txn-detail-row"><span>Shortfall</span><span style="color:{shortfall_col};font-weight:700;">{comp.get("shortfall_count", 0)} notes</span></div>'
                        f'{missing_html}'
                        f'<div class="txn-detail-row"><span>Close Reason</span><span style="color:#475569;">{comp.get("close_reason", "N/A")} | {comp.get("duration_sec", 0):.0f}s</span></div>'
                        f'</div>'
                    )
                    st.markdown(comp_html, unsafe_allow_html=True)
            else:
                st.markdown('<div class="txn-card" style="text-align:center;padding:30px;"><div style="font-size:1.5rem;margin-bottom:8px;">📋</div><div style="color:#475569;font-size:0.85rem;">No POS correlations completed yet.</div><div style="color:#334155;font-size:0.75rem;margin-top:4px;">Send a POS CASH_SALE to start tracking currency insertions.</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="txn-card" style="text-align:center;padding:30px;"><div style="font-size:1.5rem;margin-bottom:8px;">🎥</div><div style="color:#475569;font-size:0.85rem;">Connect a video source to activate the currency verification pipeline.</div></div>', unsafe_allow_html=True)

    # ── Pipeline Architecture Explanation ──
    st.markdown('<div class="section-header">🧠 PIPELINE ARCHITECTURE</div>', unsafe_allow_html=True)
    arch_html = (
        '<div class="explain-box" style="font-size:0.78rem;">'
        '<div class="explain-rule">1. <b>Candidate Detection</b> — YOLO single-class or contour fallback</div>'
        '<div class="explain-rule">2. <b>ROI Filtering</b> — Only drawer-region detections pass</div>'
        '<div class="explain-rule">3. <b>Hand Association</b> — Must overlap with MediaPipe hand bbox (min IoU 2%)</div>'
        '<div class="explain-rule">4. <b>Geometry Filtering</b> — Aspect ratio 2.0-3.0, area bounds checked</div>'
        '<div class="explain-rule">5. <b>ByteTrack-Lite</b> — IoU-based multi-object tracking, unique track IDs</div>'
        '<div class="explain-rule">6. <b>Temporal Consistency</b> — Object must appear 3+ consecutive frames</div>'
        '<div class="explain-rule">7. <b>Drawer-Entry Logic</b> — Count only when track crosses INTO drawer interior</div>'
        '<div class="explain-rule">8. <b>Reference Features</b> — HSV histogram + edge density confidence boost</div>'
        '<div class="explain-rule" style="border-left-color:#ef4444;">9. <b>POS Correlation</b> — expected = bill / denomination. If detected &lt; expected → PARTIAL_CASH_DEPOSIT_ALERT</div>'
        '</div>'
    )
    st.markdown(arch_html, unsafe_allow_html=True)


# ==============================================================
# TAB 5: CASH RECONCILIATION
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
        if st.button("🔄 Start New Shift", width="stretch"):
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

    # ── SHIFT HISTORY TABLE (always visible) ──
    st.markdown('<div class="section-header" style="margin-top:20px;">📊 SHIFT HISTORY (ALL CASHIERS)</div>', unsafe_allow_html=True)

    _all_shifts = engine.shift_mgr.get_all_shifts()
    if _all_shifts:
        # Summary stats
        _total_shifts = len(_all_shifts)
        _balanced = sum(1 for s in _all_shifts if s.get("status") == "BALANCED")
        _losses = sum(1 for s in _all_shifts if s.get("status") == "UNEXPLAINED_LOSS")
        _total_loss = sum(abs(float(s.get("difference", 0))) for s in _all_shifts if s.get("status") == "UNEXPLAINED_LOSS")
        _cashiers = len(set(s.get("cashier_id", "") for s in _all_shifts))

        hc1, hc2, hc3, hc4, hc5 = st.columns(5)
        with hc1:
            st.markdown(f'''<div class="metric-card">
                <div class="metric-label">Total Shifts</div>
                <div class="metric-value badge-info">{_total_shifts}</div>
            </div>''', unsafe_allow_html=True)
        with hc2:
            st.markdown(f'''<div class="metric-card">
                <div class="metric-label">Balanced</div>
                <div class="metric-value badge-safe">{_balanced}</div>
            </div>''', unsafe_allow_html=True)
        with hc3:
            st.markdown(f'''<div class="metric-card">
                <div class="metric-label">Loss Events</div>
                <div class="metric-value badge-danger">{_losses}</div>
            </div>''', unsafe_allow_html=True)
        with hc4:
            st.markdown(f'''<div class="metric-card">
                <div class="metric-label">Total Loss</div>
                <div class="metric-value badge-danger">Rs {_total_loss:,.0f}</div>
            </div>''', unsafe_allow_html=True)
        with hc5:
            st.markdown(f'''<div class="metric-card">
                <div class="metric-label">Cashiers</div>
                <div class="metric-value badge-info">{_cashiers}</div>
            </div>''', unsafe_allow_html=True)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        # Shift rows
        for shift in reversed(_all_shifts):
            _sid = shift.get("shift_id", "")
            _cid = shift.get("cashier_id", "")
            _start = shift.get("start_time", "")[:16]
            _end = shift.get("end_time", "")[:16]
            _status = shift.get("status", "")
            _opening = float(shift.get("opening_cash", 0))
            _sales = float(shift.get("total_cash_sales", 0))
            _petty = float(shift.get("total_petty_cash", 0))
            _expected = float(shift.get("expected_cash", 0))
            _actual = float(shift.get("closing_cash_actual", 0))
            _diff = float(shift.get("difference", 0))

            if _status == "BALANCED":
                _s_col = "#22c55e"
                _s_bg = "#064e3b"
                _s_icon = "✅"
            elif _status == "MINOR_VARIANCE":
                _s_col = "#fbbf24"
                _s_bg = "#78350f"
                _s_icon = "⚠️"
            elif _status == "UNEXPLAINED_LOSS":
                _s_col = "#fca5a5"
                _s_bg = "#7f1d1d"
                _s_icon = "🚨"
            else:
                _s_col = "#93c5fd"
                _s_bg = "#1e3a5f"
                _s_icon = "ℹ️"

            _diff_col = "#22c55e" if _diff >= 0 else "#ef4444"
            _diff_sign = "+" if _diff >= 0 else ""

            st.markdown(f'''
            <div style="background:linear-gradient(135deg,#111827,#0f172a);border:1px solid #1e293b;
                        border-radius:10px;padding:14px 18px;margin-bottom:8px;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                    <div style="display:flex;align-items:center;gap:10px;">
                        <span style="background:{_s_bg};color:{_s_col};padding:3px 12px;border-radius:14px;
                                     font-size:0.68rem;font-weight:700;">{_s_icon} {_status.replace("_"," ")}</span>
                        <span style="color:#94a3b8;font-family:Consolas,monospace;font-size:0.72rem;">{_sid}</span>
                        <span style="color:#64748b;font-size:0.72rem;">Cashier: <b style="color:#e2e8f0;">{_cid}</b></span>
                    </div>
                    <span style="color:{_diff_col};font-weight:700;font-size:0.95rem;">{_diff_sign}Rs {_diff:,.2f}</span>
                </div>
                <div style="display:flex;gap:24px;font-size:0.72rem;color:#94a3b8;">
                    <span>🕐 {_start} → {_end}</span>
                    <span>💵 Sales: Rs {_sales:,.0f}</span>
                    <span>🧾 Petty: Rs {_petty:,.0f}</span>
                    <span>📊 Expected: Rs {_expected:,.0f}</span>
                    <span>🏦 Actual: Rs {_actual:,.0f}</span>
                </div>
            </div>''', unsafe_allow_html=True)
    else:
        st.markdown('''<div class="explain-box" style="text-align:center;padding:20px;">
            <div style="color:#475569;">No shift history yet. Start and end a shift to see records here.</div>
        </div>''', unsafe_allow_html=True)


# ==============================================================
# FOOTER
# ==============================================================
st.markdown("""
<div class="footer">
    PetPooja v5.0 (Production) &nbsp;|&nbsp;
    10-Signal Pipeline: SSIM Drawer + YOLOv8 Person + MediaPipe Hands + Velocity/Grip/Two-Hand + ByteTrack Currency + PoseLift Pose Anomaly + Envysion POS Overlay + Note Detection &nbsp;|&nbsp;
    Trained on PoseLift (WACV 2025) + Envysion + Genetec Security Center &nbsp;|&nbsp;
    Hackathon 2026
</div>
""", unsafe_allow_html=True)

# ==============================================================
# AUTO-REFRESH
# ==============================================================
st.session_state.tick += 1
# Refresh faster in real-time modes
if is_realtime:
    time.sleep(0.05) 
else:
    time.sleep(1.2)
st.rerun()
