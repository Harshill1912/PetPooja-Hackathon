"""
Generate Test Dataset - Synthetic Video + POS Logs (Enhanced)
==============================================================
Creates a realistic test video with PRECISE per-frame timestamps,
detailed hand-tracking annotations, and perfectly time-synced POS logs.

6 Scenarios across 60 seconds:
  [0-10s]  Normal idle
  [10-20s] Legit cash sale (POS authorized)
  [20-30s] BEHAVIORAL ANOMALY - hand to pocket (cash pocketing)
  [30-40s] LOGICAL ANOMALY - drawer opens without POS
  [40-50s] PHYSICAL ANOMALY - drawer open, no person
  [50-60s] Recovery to normal

Run:  py generate_test_data.py
"""

import cv2
import numpy as np
import os
import csv
import json
import math
from datetime import datetime, timedelta

# ---- CONFIG ----
OUTPUT_DIR = "test_data"
VIDEO_FILE = os.path.join(OUTPUT_DIR, "test_video.mp4")
POS_LOG_FILE = os.path.join(OUTPUT_DIR, "test_pos_logs.csv")
GROUND_TRUTH_FILE = os.path.join(OUTPUT_DIR, "ground_truth.csv")
VIDEO_EVENT_LOG = os.path.join(OUTPUT_DIR, "video_events.csv")
SYNC_REPORT = os.path.join(OUTPUT_DIR, "time_sync_report.csv")

WIDTH, HEIGHT = 960, 600
FPS = 15
BASE_TIME = datetime(2026, 2, 19, 10, 0, 0)

# ---- SCENARIO DEFINITIONS ----
# (start_sec, end_sec, label, description, drawer_open, person_present,
#  hand_suspicious, pos_authorized, hand_action_detail, expected_deposited, expected_diverted)
SCENARIOS = [
    (0, 10, "NORMAL",
     "Normal operation - biller standing, drawer closed, hands on counter",
     False, True, False, True,
     "hands_on_counter", 0, 0),

    (10, 20, "LEGIT_SALE",
     "Authorized cash sale - customer pays, drawer opens with POS match",
     True, True, False, True,
     "standard_cash_handling", 1250, 0),

    (20, 30, "BEHAVIORAL_ANOMALY",
     "THEFT: Biller pockets cash - hand moves from drawer to right pocket",
     True, True, True, True,
     "hand_to_pocket", 500, 480), # Expected 980, but 480 pocketed

    (30, 40, "LOGICAL_ANOMALY",
     "Drawer opened physically without any POS command or transaction",
     True, True, False, False,
     "hands_on_drawer", 0, 0),

    (40, 50, "PHYSICAL_ANOMALY",
     "Drawer accessed while station completely unattended - no person",
     True, False, False, False,
     "no_person", 0, 0),

    (50, 60, "NORMAL",
     "Recovery - biller returns, drawer closed, normal operation resumes",
     False, True, False, True,
     "hands_on_counter", 0, 0),
]

# ---- HAND TRAJECTORY for behavioral anomaly (20-30s) ----
# Detailed path: drawer -> lift -> move right -> near pocket -> into pocket
HAND_TRAJECTORY = [
    # (time_offset_sec, hand_x, hand_y, phase, detail)
    (0.0, 375, 330, "AT_DRAWER", "Right hand inside cash drawer, picking up bills"),
    (0.5, 370, 310, "LIFTING", "Hand lifts cash from drawer compartment"),
    (1.0, 360, 280, "LIFTING", "Bills visible in hand, lifting above drawer"),
    (1.5, 340, 260, "LATERAL_MOVE", "Hand moves laterally away from drawer"),
    (2.0, 310, 250, "LATERAL_MOVE", "Hand moving toward body, away from register"),
    (2.5, 280, 260, "TOWARD_BODY", "Hand approaching biller's body/pocket area"),
    (3.0, 260, 270, "TOWARD_BODY", "Hand near right hip pocket region"),
    (3.5, 250, 280, "NEAR_POCKET", "Hand entering pocket zone - CRITICAL"),
    (4.0, 245, 290, "IN_POCKET", "Hand inside pocket - concealing cash"),
    (4.5, 245, 295, "IN_POCKET", "Hand remains in pocket - cash deposited"),
    (5.0, 250, 285, "WITHDRAWING", "Hand withdrawing from pocket (empty)"),
    (5.5, 265, 270, "RETURNING", "Hand returning to counter area"),
    (6.0, 290, 260, "RETURNING", "Hand moving back toward register"),
    (6.5, 320, 270, "RETURNING", "Hand approaching drawer again"),
    (7.0, 350, 290, "AT_COUNTER", "Hand back at counter - acting normal"),
    (7.5, 370, 310, "AT_DRAWER", "Hand back at drawer - resuming normal behavior"),
    (8.0, 375, 325, "AT_DRAWER", "Hand inside drawer - appears normal again"),
    (8.5, 375, 330, "AT_DRAWER", "Fully back to standard position"),
    (9.0, 375, 330, "AT_DRAWER", "Normal cash handling resumed"),
    (9.5, 375, 330, "AT_DRAWER", "Normal cash handling resumed"),
]


def get_hand_position(time_in_scenario):
    """Interpolate hand position from trajectory for behavioral anomaly."""
    if time_in_scenario <= 0:
        return HAND_TRAJECTORY[0]
    if time_in_scenario >= HAND_TRAJECTORY[-1][0]:
        return HAND_TRAJECTORY[-1]

    for i in range(len(HAND_TRAJECTORY) - 1):
        t0, x0, y0, phase0, detail0 = HAND_TRAJECTORY[i]
        t1, x1, y1, phase1, detail1 = HAND_TRAJECTORY[i + 1]
        if t0 <= time_in_scenario < t1:
            frac = (time_in_scenario - t0) / (t1 - t0)
            x = int(x0 + (x1 - x0) * frac)
            y = int(y0 + (y1 - y0) * frac)
            return (time_in_scenario, x, y, phase0, detail0)

    return HAND_TRAJECTORY[-1]


def draw_counter(frame):
    """Draw billing counter base scene."""
    frame[:] = (20, 22, 28)
    # Floor
    cv2.rectangle(frame, (0, 440), (WIDTH, HEIGHT), (30, 32, 38), -1)
    # Counter top
    cv2.rectangle(frame, (50, 340), (900, 440), (45, 48, 58), -1)
    cv2.rectangle(frame, (50, 340), (900, 440), (60, 65, 75), 2)
    # POS terminal
    cv2.rectangle(frame, (680, 220), (860, 340), (50, 55, 65), -1)
    cv2.rectangle(frame, (680, 220), (860, 340), (80, 85, 95), 2)
    cv2.rectangle(frame, (698, 238), (842, 322), (30, 120, 200), -1)
    cv2.putText(frame, "POS TERMINAL", (718, 285), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (200, 230, 255), 1, cv2.LINE_AA)
    # Camera label
    cv2.putText(frame, "CAM-01 BILLING STATION", (WIDTH - 240, HEIGHT - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (50, 55, 60), 1, cv2.LINE_AA)


def draw_drawer(frame, is_open, frame_num):
    """Draw cash drawer."""
    if is_open:
        # Extended drawer
        cv2.rectangle(frame, (300, 360), (600, 435), (0, 0, 160), -1)
        cv2.rectangle(frame, (300, 360), (600, 435), (180, 180, 180), 2)
        # Cash compartments
        for x in range(318, 590, 68):
            cv2.rectangle(frame, (x, 370), (x + 58, 425), (0, 0, 130), -1)
            cv2.rectangle(frame, (x, 370), (x + 58, 425), (100, 100, 100), 1)
        # Bills inside
        for x in range(325, 580, 68):
            cv2.line(frame, (x + 5, 385), (x + 50, 385), (0, 120, 0), 2)
            cv2.line(frame, (x + 8, 395), (x + 48, 395), (0, 120, 0), 2)
            cv2.line(frame, (x + 3, 405), (x + 52, 405), (0, 100, 0), 2)

        # DRAWER ROI box (red)
        cv2.rectangle(frame, (290, 350), (610, 438), (0, 0, 255), 2)
        cv2.putText(frame, "DRAWER: OPEN", (350, 455),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        # Closed drawer
        cv2.rectangle(frame, (300, 380), (600, 430), (0, 100, 0), -1)
        cv2.rectangle(frame, (300, 380), (600, 430), (150, 150, 150), 2)
        cv2.putText(frame, "DRAWER: CLOSED", (345, 415),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1, cv2.LINE_AA)
        # ROI box (green)
        cv2.rectangle(frame, (290, 370), (610, 435), (0, 200, 0), 1)

    cv2.putText(frame, "DRAWER ROI", (295, 346),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 110, 120), 1, cv2.LINE_AA)


def draw_person(frame, present, scenario_label, hand_action, time_in_scenario, frame_num):
    """Draw biller with detailed hand tracking."""
    if not present:
        cv2.putText(frame, "NO PERSON DETECTED", (120, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "Station Unattended", (170, 280),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 130, 200), 1, cv2.LINE_AA)
        return None  # no hand data

    cx, cy = 220, 240
    hand_info = None

    # Head
    cv2.ellipse(frame, (cx, cy - 70), (28, 34), 0, 0, 360, (100, 130, 180), -1)
    cv2.ellipse(frame, (cx, cy - 70), (28, 34), 0, 0, 360, (120, 150, 200), 2)
    # Body
    cv2.rectangle(frame, (cx - 35, cy - 35), (cx + 35, cy + 95), (80, 100, 150), -1)
    cv2.rectangle(frame, (cx - 35, cy - 35), (cx + 35, cy + 95), (100, 120, 170), 2)
    # Left arm (always normal)
    cv2.line(frame, (cx - 35, cy + 5), (cx - 60, cy + 65), (80, 100, 150), 6)
    cv2.circle(frame, (cx - 60, cy + 65), 8, (100, 130, 170), -1)
    # Pocket region on body
    pocket_tl = (cx + 10, cy + 55)
    pocket_br = (cx + 45, cy + 90)

    if hand_action == "hand_to_pocket" and scenario_label == "BEHAVIORAL_ANOMALY":
        # Get interpolated hand position from trajectory
        traj = get_hand_position(time_in_scenario)
        _, hand_x, hand_y, phase, detail = traj

        # Draw right arm tracking to hand position
        elbow_x = cx + 35 + int((hand_x - cx - 35) * 0.4)
        elbow_y = cy + 5 + int((hand_y - cy - 5) * 0.3)
        cv2.line(frame, (cx + 35, cy + 5), (elbow_x, elbow_y), (80, 100, 150), 6)
        cv2.line(frame, (elbow_x, elbow_y), (hand_x, hand_y), (80, 100, 150), 6)

        # Hand circle (red = suspicious)
        is_critical = phase in ("NEAR_POCKET", "IN_POCKET")
        hand_color = (0, 0, 255) if is_critical else (0, 140, 255)
        cv2.circle(frame, (hand_x, hand_y), 10, hand_color, -1)
        cv2.circle(frame, (hand_x, hand_y), 12, (255, 255, 255), 1)

        # Pocket region highlight
        if phase in ("NEAR_POCKET", "IN_POCKET", "TOWARD_BODY"):
            cv2.rectangle(frame, pocket_tl, pocket_br, (0, 0, 255), 2)
            cv2.putText(frame, "POCKET", (pocket_tl[0] - 5, pocket_tl[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1, cv2.LINE_AA)

        # Hand trail (motion path)
        trail_pts = []
        for t_off in np.arange(max(0, time_in_scenario - 2.0), time_in_scenario + 0.1, 0.3):
            tp = get_hand_position(t_off)
            trail_pts.append((tp[1], tp[2]))
        for i in range(1, len(trail_pts)):
            alpha = int(80 + 120 * (i / len(trail_pts)))
            cv2.line(frame, trail_pts[i - 1], trail_pts[i], (0, 0, alpha), 2)

        # Phase label
        phase_color = (0, 0, 255) if is_critical else (0, 165, 255)
        cv2.putText(frame, f"HAND: {phase}", (hand_x + 15, hand_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, phase_color, 1, cv2.LINE_AA)
        # Detail text
        cv2.putText(frame, detail, (hand_x + 15, hand_y + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (180, 180, 200), 1, cv2.LINE_AA)

        # Bounding box (red = suspicious)
        cv2.rectangle(frame, (130, 100), (310, 340), (0, 0, 255), 2)
        cv2.putText(frame, "BILLER [SUSPICIOUS]", (135, 96),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)

        hand_info = {
            "hand_x": hand_x, "hand_y": hand_y,
            "phase": phase, "detail": detail,
        }
    else:
        # Normal right arm
        if hand_action == "standard_cash_handling" and scenario_label == "LEGIT_SALE":
            # Hand at drawer (normal cash handling)
            wave = int(5 * math.sin(frame_num * 0.2))
            hx, hy = 370, 380 + wave
            cv2.line(frame, (cx + 35, cy + 5), (hx, hy), (80, 100, 150), 6)
            cv2.circle(frame, (hx, hy), 8, (100, 130, 170), -1)
            hand_info = {"hand_x": hx, "hand_y": hy,
                         "phase": "AT_DRAWER", "detail": "Standard cash handling"}
        elif hand_action == "hands_on_drawer":
            # Hands reaching for drawer (logical anomaly)
            hx, hy = 350, 370
            cv2.line(frame, (cx + 35, cy + 5), (hx, hy), (80, 100, 150), 6)
            cv2.circle(frame, (hx, hy), 8, (100, 130, 170), -1)
            hand_info = {"hand_x": hx, "hand_y": hy,
                         "phase": "AT_DRAWER", "detail": "Hand manually opening drawer"}
        else:
            # Idle position
            cv2.line(frame, (cx + 35, cy + 5), (cx + 60, cy + 65), (80, 100, 150), 6)
            cv2.circle(frame, (cx + 60, cy + 65), 8, (100, 130, 170), -1)
            hand_info = {"hand_x": cx + 60, "hand_y": cy + 65,
                         "phase": "IDLE", "detail": "Hands at rest on counter"}

        # Normal bounding box
        cv2.rectangle(frame, (130, 100), (310, 340), (0, 255, 0), 2)
        cv2.putText(frame, "BILLER [OK]", (135, 96),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)

    return hand_info


def draw_status_overlay(frame, scenario, timestamp_str, frame_num, total_frames,
                         hand_info, risk_level):
    """Draw the status overlay panel on the video."""
    label = scenario[2]
    drawer_open = scenario[4]
    person = scenario[5]
    suspicious = scenario[6]
    pos_auth = scenario[7]

    # Semi-transparent panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (280, 195), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    y = 26
    items = [
        ("Drawer", "OPEN" if drawer_open else "CLOSED",
         (0, 0, 255) if drawer_open else (0, 255, 0)),
        ("POS Auth", "YES" if pos_auth else "NO",
         (0, 255, 0) if pos_auth else (0, 0, 255)),
        ("Person", "YES" if person else "NO",
         (0, 255, 0) if person else (0, 165, 255)),
        ("Hand", suspicious and "SUSPICIOUS" or "NORMAL",
         (0, 0, 255) if suspicious else (0, 200, 0)),
        ("Risk", risk_level,
         (0, 0, 255) if risk_level in ("HIGH", "CRITICAL") else
         (0, 165, 255) if risk_level == "MEDIUM" else (0, 200, 0)),
    ]
    for name, val, color in items:
        cv2.putText(frame, f"{name}:", (16, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 145, 155), 1, cv2.LINE_AA)
        cv2.putText(frame, val, (120, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
        y += 28

    # Hand phase if available
    if hand_info:
        phase = hand_info.get("phase", "")
        phase_color = (0, 0, 255) if phase in ("NEAR_POCKET", "IN_POCKET") else (140, 145, 155)
        cv2.putText(frame, f"Phase: {phase}", (16, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, phase_color, 1, cv2.LINE_AA)

    # Timestamp (top right)
    cv2.putText(frame, timestamp_str, (WIDTH - 280, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 135, 145), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Frame: {frame_num} | FPS: {FPS}", (WIDTH - 200, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (80, 85, 95), 1, cv2.LINE_AA)

    # Scenario bar at bottom
    is_anomaly = label not in ("NORMAL", "LEGIT_SALE")
    bar_color = (0, 0, 180) if is_anomaly else (0, 80, 0)
    cv2.rectangle(frame, (0, HEIGHT - 60), (WIDTH, HEIGHT), bar_color, -1)
    cv2.putText(frame, f"SCENARIO: {label}", (15, HEIGHT - 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, scenario[3], (15, HEIGHT - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                (255, 200, 200) if is_anomaly else (200, 255, 200),
                1, cv2.LINE_AA)

    # Progress bar
    progress = frame_num / total_frames
    bar_w = int((WIDTH - 20) * progress)
    cv2.rectangle(frame, (10, HEIGHT - 63), (WIDTH - 10, HEIGHT - 61), (40, 40, 40), -1)
    cv2.rectangle(frame, (10, HEIGHT - 63), (10 + bar_w, HEIGHT - 61), (0, 150, 255), -1)


def get_scenario_at_time(second):
    for s in SCENARIOS:
        if s[0] <= second < s[1]:
            return s
    return SCENARIOS[-1]


def get_risk_level(scenario):
    label = scenario[2]
    if label == "PHYSICAL_ANOMALY":
        return "CRITICAL"
    elif label in ("LOGICAL_ANOMALY", "BEHAVIORAL_ANOMALY"):
        return "HIGH"
    elif label == "LEGIT_SALE":
        return "LOW"
    else:
        return "LOW"


def generate_video():
    """Generate the test video with detailed per-frame timestamps and hand tracking."""
    print("=" * 65)
    print("  STEP 1: Generating Test Video with Hand Tracking")
    print("=" * 65)

    total_seconds = SCENARIOS[-1][1]
    total_frames = total_seconds * FPS

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(VIDEO_FILE, fourcc, FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        print("  [FAIL] Could not create video writer.")
        return False, []

    video_events = []  # Collect per-frame events for the log

    for f in range(total_frames):
        second = f / FPS
        scenario = get_scenario_at_time(second)
        timestamp = BASE_TIME + timedelta(seconds=second)
        timestamp_str = timestamp.strftime("%Y-%m-%d %H:%M:%S.") + f"{int((second % 1) * 1000):03d}"

        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

        # Draw scene layers
        draw_counter(frame)
        draw_drawer(frame, scenario[4], f)

        time_in_scenario = second - scenario[0]
        hand_info = draw_person(frame, scenario[5], scenario[2],
                                scenario[8], time_in_scenario, f)

        risk_level = get_risk_level(scenario)
        draw_status_overlay(frame, scenario, timestamp_str, f, total_frames,
                            hand_info, risk_level)

        writer.write(frame)

        # Log every 0.5s (every ~7-8 frames)
        if f % max(1, FPS // 2) == 0:
            event = {
                "frame": f,
                "timestamp": timestamp_str,
                "second": round(second, 2),
                "scenario": scenario[2],
                "drawer_state": "OPEN" if scenario[4] else "CLOSED",
                "person_present": scenario[5],
                "hand_action": scenario[8],
                "risk_level": risk_level,
                "hand_x": hand_info["hand_x"] if hand_info else "",
                "hand_y": hand_info["hand_y"] if hand_info else "",
                "hand_phase": hand_info["phase"] if hand_info else "",
                "hand_detail": hand_info["detail"] if hand_info else "No person",
            }
            video_events.append(event)

        if f % (FPS * 5) == 0:
            ph = hand_info["phase"] if hand_info else "N/A"
            print(f"  Frame {f:4d}/{total_frames} | {second:5.1f}s | "
                  f"{scenario[2]:25s} | Hand: {ph}")

    writer.release()
    print(f"\n  [OK] Video saved: {VIDEO_FILE}")
    print(f"       Duration: {total_seconds}s | Frames: {total_frames} | FPS: {FPS}")
    return True, video_events


def save_video_events(video_events):
    """Save per-frame video events to CSV for analysis."""
    print(f"\n  [OK] Saving {len(video_events)} video events to {VIDEO_EVENT_LOG}")
    with open(VIDEO_EVENT_LOG, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "frame", "timestamp", "second", "scenario", "drawer_state",
            "person_present", "hand_action", "risk_level",
            "hand_x", "hand_y", "hand_phase", "hand_detail",
        ])
        writer.writeheader()
        writer.writerows(video_events)


def generate_pos_logs():
    """Generate POS logs that are precisely time-synced with video events."""
    print("\n" + "=" * 65)
    print("  STEP 2: Generating POS Transaction Logs (Time-Synced)")
    print("=" * 65)

    events = []

    # -- Scenario 1 (0-10s): Normal - background card payment --
    events.append({
        "timestamp": BASE_TIME + timedelta(seconds=2),
        "event_type": "CARD_SALE",
        "transaction_id": "TXN001",
        "amount": 450.00,
        "biller_id": "B001",
        "drawer_command": "NONE",
        "note": "Card payment - drawer stays closed (no cash needed)",
    })
    events.append({
        "timestamp": BASE_TIME + timedelta(seconds=5),
        "event_type": "SYSTEM_HEARTBEAT",
        "transaction_id": "SYS001",
        "amount": 0.00,
        "biller_id": "SYSTEM",
        "drawer_command": "NONE",
        "note": "System heartbeat - POS running normally",
    })

    # -- Scenario 2 (10-20s): Legit cash sale - POS AUTHORIZES drawer --
    events.append({
        "timestamp": BASE_TIME + timedelta(seconds=10),
        "event_type": "CASH_SALE",
        "transaction_id": "TXN002",
        "amount": 1250.00,
        "biller_id": "B001",
        "drawer_command": "OPEN",
        "note": "Cash sale Rs1250 - POS commands drawer OPEN",
    })
    events.append({
        "timestamp": BASE_TIME + timedelta(seconds=12),
        "event_type": "DRAWER_OPEN",
        "transaction_id": "DRW001",
        "amount": 0.00,
        "biller_id": "B001",
        "drawer_command": "OPEN",
        "note": "POS confirms drawer opened for change",
    })
    events.append({
        "timestamp": BASE_TIME + timedelta(seconds=15),
        "event_type": "CASH_SALE",
        "transaction_id": "TXN003",
        "amount": 320.00,
        "biller_id": "B001",
        "drawer_command": "OPEN",
        "note": "Second cash sale while drawer already open",
    })
    events.append({
        "timestamp": BASE_TIME + timedelta(seconds=18),
        "event_type": "DRAWER_CLOSE",
        "transaction_id": "DRW002",
        "amount": 0.00,
        "biller_id": "B001",
        "drawer_command": "CLOSE",
        "note": "Drawer closed after completing transactions",
    })

    # -- Scenario 3 (20-30s): Behavioral anomaly - POS AUTHORIZED but hand to pocket --
    events.append({
        "timestamp": BASE_TIME + timedelta(seconds=20),
        "event_type": "CASH_SALE",
        "transaction_id": "TXN004",
        "amount": 980.00,
        "biller_id": "B001",
        "drawer_command": "OPEN",
        "note": "Cash sale Rs980 - POS authorized, BUT biller pockets some cash",
    })
    events.append({
        "timestamp": BASE_TIME + timedelta(seconds=21),
        "event_type": "DRAWER_OPEN",
        "transaction_id": "DRW003",
        "amount": 0.00,
        "biller_id": "B001",
        "drawer_command": "OPEN",
        "note": "Drawer open - authorized. Hand trajectory tracked by camera",
    })

    # -- Scenario 4 (30-40s): LOGICAL ANOMALY -- NO POS EVENT --
    # DELIBERATELY NO POS ENTRY - drawer opens physically without POS command
    # This gap in POS log is what triggers the LOGICAL_ANOMALY

    # -- Scenario 5 (40-50s): PHYSICAL ANOMALY -- NO POS EVENT + NO PERSON --
    # DELIBERATELY NO POS ENTRY - drawer accessed while unattended

    # -- Scenario 6 (50-60s): Recovery --
    events.append({
        "timestamp": BASE_TIME + timedelta(seconds=52),
        "event_type": "BILLER_LOGIN",
        "transaction_id": "LOG001",
        "amount": 0.00,
        "biller_id": "B001",
        "drawer_command": "NONE",
        "note": "Biller returns and logs in",
    })
    events.append({
        "timestamp": BASE_TIME + timedelta(seconds=55),
        "event_type": "CASH_SALE",
        "transaction_id": "TXN005",
        "amount": 560.00,
        "biller_id": "B001",
        "drawer_command": "NONE",
        "note": "Normal card sale after recovery",
    })
    events.append({
        "timestamp": BASE_TIME + timedelta(seconds=58),
        "event_type": "SHIFT_END",
        "transaction_id": "SFT001",
        "amount": 0.00,
        "biller_id": "B001",
        "drawer_command": "NONE",
        "note": "Shift ends - no drawer activity",
    })

    # Write CSV
    with open(POS_LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "event_type", "transaction_id",
                          "amount", "biller_id", "drawer_command"])
        for e in events:
            ts = e["timestamp"].strftime("%Y-%m-%d %H:%M:%S.%f")
            writer.writerow([ts, e["event_type"], e["transaction_id"],
                             f"{e['amount']:.2f}", e["biller_id"],
                             e["drawer_command"]])

    print(f"\n  [OK] POS Logs saved: {POS_LOG_FILE}")
    print(f"       Total events: {len(events)}")
    print()
    print("  POS Event Timeline:")
    print("  " + "-" * 80)
    for e in events:
        ts = e["timestamp"].strftime("%H:%M:%S")
        print(f"    {ts} | {e['event_type']:18s} | Rs{e['amount']:>8.2f} "
              f"| Drawer: {e['drawer_command']:5s} | {e['note']}")
    print("  " + "-" * 80)

    print()
    print("  ** DELIBERATE POS GAPS (should trigger alerts):")
    print("    30-40s: Drawer opens in video -> NO POS event -> LOGICAL ANOMALY")
    print("    40-50s: Drawer open + no person -> NO POS event -> PHYSICAL ANOMALY")

    return events


def generate_time_sync_report(video_events, pos_events):
    """Generate a time-sync report showing video-POS alignment."""
    print("\n" + "=" * 65)
    print("  STEP 3: Generating Time Sync Report")
    print("=" * 65)

    sync_rows = []
    for ve in video_events:
        sec = ve["second"]
        vid_ts = ve["timestamp"]

        # Find closest POS event
        closest_pos = None
        min_gap = float("inf")
        for pe in pos_events:
            pe_sec = (pe["timestamp"] - BASE_TIME).total_seconds()
            gap = abs(sec - pe_sec)
            if gap < min_gap:
                min_gap = gap
                closest_pos = pe

        pos_ts = closest_pos["timestamp"].strftime("%H:%M:%S.%f")[:12] if closest_pos else "NONE"
        pos_type = closest_pos["event_type"] if closest_pos else "NONE"
        gap_ms = min_gap * 1000 if closest_pos else -1
        match = "YES" if gap_ms <= 2000 else "NO"

        sync_rows.append({
            "video_time": vid_ts,
            "video_sec": sec,
            "video_scenario": ve["scenario"],
            "drawer_state": ve["drawer_state"],
            "hand_phase": ve["hand_phase"],
            "nearest_pos_time": pos_ts,
            "nearest_pos_type": pos_type,
            "time_gap_ms": round(gap_ms, 1),
            "pos_match": match,
        })

    with open(SYNC_REPORT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sync_rows[0].keys())
        writer.writeheader()
        writer.writerows(sync_rows)

    print(f"  [OK] Time sync report saved: {SYNC_REPORT}")
    print(f"       Entries: {len(sync_rows)}")

    # Print sync summary
    matched = sum(1 for r in sync_rows if r["pos_match"] == "YES")
    unmatched = sum(1 for r in sync_rows if r["pos_match"] == "NO")
    print(f"\n  Sync Summary:")
    print(f"    POS Match (within 2s): {matched} frames")
    print(f"    No POS Match:          {unmatched} frames (potential anomalies)")


def generate_ground_truth():
    """Generate ground truth labels."""
    print("\n" + "=" * 65)
    print("  STEP 4: Generating Ground Truth Labels")
    print("=" * 65)

    with open(GROUND_TRUTH_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start_sec", "end_sec", "label", "expected_alert",
                          "description", "drawer_open", "person_present",
                          "hand_suspicious", "pos_authorized", "hand_action",
                          "expected_deposited", "expected_diverted"])
        for s in SCENARIOS:
            expected_alert = s[2] not in ("NORMAL", "LEGIT_SALE")
            writer.writerow([s[0], s[1], s[2], expected_alert,
                             s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10]])

    print(f"  [OK] Ground truth saved: {GROUND_TRUTH_FILE}")
    print()
    print("  Scenario Timeline:")
    print("  " + "-" * 70)
    for s in SCENARIOS:
        is_anomaly = s[2] not in ("NORMAL", "LEGIT_SALE")
        icon = "[!!]" if is_anomaly else "[OK]"
        print(f"  {icon} [{s[0]:2d}s-{s[1]:2d}s] {s[2]:25s} | "
              f"{'ALERT' if is_anomaly else 'OK':>5s} | Hand: {s[8]}")
    print("  " + "-" * 70)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print()
    print("+" + "=" * 63 + "+")
    print("|   PetPooja - Enhanced Test Dataset Generator                  |")
    print("|   Video + POS Logs + Hand Tracking + Time Sync               |")
    print("+" + "=" * 63 + "+")
    print()

    ok, video_events = generate_video()
    if not ok:
        print("  [FAIL] Video generation failed.")
        return

    save_video_events(video_events)
    pos_events = generate_pos_logs()
    generate_time_sync_report(video_events, pos_events)
    generate_ground_truth()

    print()
    print("=" * 65)
    print("  ALL TEST DATA GENERATED SUCCESSFULLY!")
    print("=" * 65)
    print()
    print("  Files created:")
    print(f"    [VIDEO]  {VIDEO_FILE}")
    print(f"    [POS]    {POS_LOG_FILE}")
    print(f"    [EVENTS] {VIDEO_EVENT_LOG}")
    print(f"    [SYNC]   {SYNC_REPORT}")
    print(f"    [TRUTH]  {GROUND_TRUTH_FILE}")
    print()
    print("  Next: py test_runner.py")
    print()


if __name__ == "__main__":
    main()
