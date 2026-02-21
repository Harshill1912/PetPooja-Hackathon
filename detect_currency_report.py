"""
PetPooja — Currency Detection & Forensic Report Generator
==========================================================
Processes a video through the FULL AI pipeline and generates:
  1. Annotated output video with all detection overlays
  2. Detailed forensic report (text) for jury presentation
  3. Key frame snapshots showing detections

Detects:
  - Cash drawer open/close (SSIM + Edge + MOG2 hybrid)
  - Person at counter (YOLOv8n)
  - Hand actions & grip detection (MediaPipe)
  - Currency notes in drawer and in hand (contour + color + size)
  - Suspicious movements (hand-to-pocket, concealment, fast-grab)
  - Cash skimming simulation with POS event

Usage:
    py detect_currency_report.py "path/to/video.mp4"
    py detect_currency_report.py   (uses default video)
"""

import os
import sys
import cv2
import time
import math
import numpy as np
from collections import Counter, defaultdict
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from video_processor.ai_bridge import DashboardAIBridge
import yaml

OUTPUT_DIR = "detection_report"
POS_BILL_AMOUNT = 400


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def draw_currency_overlay(frame, result, bridge, frame_sec, pos_active,
                          notes_deposited, notes_diverted,
                          rupees_deposited, rupees_diverted,
                          pos_amount, skimming_alert):
    """Draw comprehensive currency detection + POS tracking overlay."""
    h, w = frame.shape[:2]

    # ── Right-side CURRENCY DETECTION panel ──
    panel_x = w - 360
    panel_y = 250
    panel_w = 350
    panel_h = 280

    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y),
                  (panel_x + panel_w, panel_y + panel_h), (15, 20, 40), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.rectangle(frame, (panel_x, panel_y),
                  (panel_x + panel_w, panel_y + panel_h), (0, 180, 255), 2)

    y = panel_y + 25
    cv2.putText(frame, "CURRENCY DETECTION", (panel_x + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2, cv2.LINE_AA)
    y += 8
    cv2.line(frame, (panel_x + 10, y), (panel_x + panel_w - 10, y),
             (80, 80, 120), 1)
    y += 25

    cash = result.get("cash", {})
    drawer_notes = cash.get("notes_in_drawer", 0)
    hand_notes = cash.get("notes_in_hand", 0)
    drawer_rs = cash.get("rupees_in_drawer", 0)
    hand_rs = cash.get("rupees_in_hand", 0)

    cv2.putText(frame, f"Notes in Drawer:  {drawer_notes}  (Rs {drawer_rs})",
                (panel_x + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 255, 0) if drawer_notes > 0 else (150, 150, 150),
                1, cv2.LINE_AA)
    y += 22

    hand_col = (0, 0, 255) if hand_notes > 0 else (150, 150, 150)
    cv2.putText(frame, f"Notes in Hand:    {hand_notes}  (Rs {hand_rs})",
                (panel_x + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                hand_col, 1, cv2.LINE_AA)
    y += 28

    # Denomination breakdown from cash result
    for denom_info in cash.get("drawer_denominations", [])[:4]:
        d = denom_info.get("denomination", 0)
        conf = denom_info.get("confidence", 0)
        method = denom_info.get("method", "")
        cv2.putText(frame, f"  Rs {d} ({method}, conf={conf:.0%})",
                    (panel_x + 15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (0, 220, 0), 1, cv2.LINE_AA)
        y += 18

    for denom_info in cash.get("hand_denominations", [])[:4]:
        d = denom_info.get("denomination", 0)
        conf = denom_info.get("confidence", 0)
        cv2.putText(frame, f"  Rs {d} DIVERTED (conf={conf:.0%})",
                    (panel_x + 15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (0, 0, 255), 1, cv2.LINE_AA)
        y += 18

    # Currency verification pipeline stats
    currency = result.get("currency", {})
    cand_raw = currency.get("candidates_raw", 0)
    cand_geo = currency.get("candidates_geo", 0)
    conf_tracks = currency.get("confirmed_tracks", 0)
    total_ins = currency.get("total_insertions", 0)

    y = panel_y + panel_h - 55
    cv2.line(frame, (panel_x + 10, y - 5), (panel_x + panel_w - 10, y - 5),
             (80, 80, 120), 1)
    cv2.putText(frame, f"Candidates: {cand_raw} | Verified: {cand_geo} | "
                f"Tracks: {conf_tracks}",
                (panel_x + 10, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                (150, 180, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Insertions Confirmed: {total_ins}",
                (panel_x + 10, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (0, 255, 200), 1, cv2.LINE_AA)

    # ── POS Transaction Tracker (if active) ──
    if pos_active:
        tx = panel_x
        ty = panel_y + panel_h + 10
        tw, th_box = panel_w, 130
        cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th_box),
                      (0, 80, 0), -1)
        cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th_box),
                      (0, 255, 0), 2)

        yy = ty + 22
        cv2.putText(frame, f"POS BILL: Rs {pos_amount}",
                    (tx + 10, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (200, 255, 200), 2, cv2.LINE_AA)
        yy += 25
        cv2.putText(frame, f"Deposited: {notes_deposited} notes (Rs {rupees_deposited})",
                    (tx + 10, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 0), 1, cv2.LINE_AA)
        yy += 22
        div_c = (0, 0, 255) if notes_diverted > 0 else (150, 150, 150)
        cv2.putText(frame, f"Diverted:  {notes_diverted} notes (Rs {rupees_diverted})",
                    (tx + 10, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    div_c, 1, cv2.LINE_AA)
        yy += 22
        missing = pos_amount - rupees_deposited
        if missing > 0 and notes_diverted > 0:
            cv2.putText(frame, f"MISSING: Rs {missing}",
                        (tx + 10, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 255), 2, cv2.LINE_AA)

    # ── SKIMMING ALERT ──
    if skimming_alert:
        pulse = (math.sin(time.time() * 5) + 1) / 2
        red_int = int(40 + 30 * pulse)
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (0, h - 70), (w, h), (0, 0, red_int), -1)
        cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (5, h - 65), (w - 5, h - 5), (0, 0, 255), 2)

        cv2.putText(frame, f"CASH SKIMMING DETECTED! | "
                    f"POS: Rs{pos_amount} | Deposited: Rs{rupees_deposited} | "
                    f"STOLEN: Rs{rupees_diverted} | "
                    f"Missing: Rs{pos_amount - rupees_deposited}",
                    (15, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2, cv2.LINE_AA)

    # ── Time overlay ──
    cv2.putText(frame, f"Time: {frame_sec:.1f}s",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (120, 120, 120), 1, cv2.LINE_AA)

    return frame


def main():
    default_video = r"C:\Users\hhars\Downloads\WhatsApp Video 2026-02-21 at 9.12.28 AM.mp4"
    video_path = sys.argv[1] if len(sys.argv) > 1 else default_video

    if not os.path.exists(video_path):
        print(f"[ERROR] Video not found: {video_path}")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    snapshot_dir = os.path.join(OUTPUT_DIR, "key_frames")
    os.makedirs(snapshot_dir, exist_ok=True)

    config = load_config()
    video_name = os.path.basename(video_path)
    safe_name = video_name.replace(" ", "_").rsplit(".", 1)[0]

    output_video = os.path.join(OUTPUT_DIR, f"{safe_name}_detected.mp4")
    report_file = os.path.join(OUTPUT_DIR, f"{safe_name}_report.txt")

    print("=" * 70)
    print("  PetPooja — Currency Detection & Forensic Report")
    print("=" * 70)
    print(f"  Input:  {video_path}")
    print(f"  Output: {os.path.abspath(output_video)}")
    print(f"  Report: {os.path.abspath(report_file)}")
    print("=" * 70)

    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / src_fps

    print(f"  Resolution: {src_w}x{src_h}")
    print(f"  FPS: {src_fps:.1f}")
    print(f"  Frames: {total_frames}")
    print(f"  Duration: {duration:.1f}s")

    # If portrait, pad to landscape for better overlays
    if src_h > src_w:
        out_w = max(src_w + 400, int(src_h * 16 / 9))
        out_h = src_h
    else:
        out_w, out_h = src_w, src_h

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video, fourcc, src_fps, (out_w, out_h))

    bridge = DashboardAIBridge(config)

    # Read first frame for ROI
    ret, first_frame = cap.read()
    if not ret:
        print("[ERROR] Cannot read video.")
        sys.exit(1)

    if src_h > src_w:
        padded = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        x_off = (out_w - src_w) // 2
        padded[:, x_off:x_off + src_w] = first_frame
        bridge.auto_detect_roi(padded)
    else:
        bridge.auto_detect_roi(first_frame)
        x_off = 0

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    print(f"  Drawer ROI: {bridge.drawer_roi}")

    # ── Statistics ──
    stats = {
        "drawer_open_frames": 0,
        "drawer_closed_frames": 0,
        "person_present_frames": 0,
        "person_absent_frames": 0,
        "actions": Counter(),
        "risk_levels": Counter(),
        "max_suspicion": 0,
        "total_notes_drawer": 0,
        "total_notes_hand": 0,
        "total_rupees_drawer": 0,
        "total_rupees_hand": 0,
        "denominations_drawer": Counter(),
        "denominations_hand": Counter(),
        "alerts": [],
        "max_notes_in_drawer_single": 0,
        "max_notes_in_hand_single": 0,
        "currency_candidates_total": 0,
        "grip_frames": 0,
        "velocity_max": 0,
        "frames_with_notes": 0,
    }

    # POS simulation
    pos_trigger_sec = duration * 0.25
    pos_active = False
    pos_triggered = False
    notes_deposited = 0
    notes_diverted = 0
    rupees_deposited = 0
    rupees_diverted = 0
    prev_drawer_notes = 0
    prev_hand_notes = 0
    skimming_alert = False
    txn_window = 15.0
    pos_start_time = 0

    frame_idx = 0
    start_time = time.time()

    print(f"\n  Processing every frame...")
    print(f"  POS simulation at {pos_trigger_sec:.1f}s (Rs {POS_BILL_AMOUNT})")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        t = frame_idx / src_fps
        timestamp_ms = int(t * 1000)

        # Pad portrait to landscape
        if src_h > src_w:
            padded = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            padded[:, x_off:x_off + src_w] = frame
            frame = padded

        result = bridge.process_frame(frame, timestamp_ms)
        annotated = bridge.get_annotated_frame(frame, result)

        # ── Collect stats ──
        drawer = result.get("drawer", {})
        if drawer.get("state") == "open":
            stats["drawer_open_frames"] += 1
        else:
            stats["drawer_closed_frames"] += 1

        person = result.get("person", {})
        if person.get("present"):
            stats["person_present_frames"] += 1
        else:
            stats["person_absent_frames"] += 1

        action = result.get("action", {})
        stats["actions"][action.get("action", "unknown")] += 1
        stats["max_suspicion"] = max(stats["max_suspicion"],
                                     action.get("suspicion_score", 0))
        stats["risk_levels"][result.get("risk_level", "LOW")] += 1

        if action.get("is_gripping"):
            stats["grip_frames"] += 1
        stats["velocity_max"] = max(stats["velocity_max"],
                                    action.get("velocity", 0))

        cash = result.get("cash", {})
        dn = cash.get("notes_in_drawer", 0)
        hn = cash.get("notes_in_hand", 0)
        dr = cash.get("rupees_in_drawer", 0)
        hr = cash.get("rupees_in_hand", 0)

        if dn > 0 or hn > 0:
            stats["frames_with_notes"] += 1

        stats["total_notes_drawer"] += dn
        stats["total_notes_hand"] += hn
        stats["total_rupees_drawer"] += dr
        stats["total_rupees_hand"] += hr
        stats["max_notes_in_drawer_single"] = max(
            stats["max_notes_in_drawer_single"], dn)
        stats["max_notes_in_hand_single"] = max(
            stats["max_notes_in_hand_single"], hn)

        for d_info in cash.get("drawer_denominations", []):
            stats["denominations_drawer"][d_info.get("denomination", 0)] += 1
        for d_info in cash.get("hand_denominations", []):
            stats["denominations_hand"][d_info.get("denomination", 0)] += 1

        stats["currency_candidates_total"] += result.get(
            "currency", {}).get("candidates_raw", 0)

        for alert in result.get("alerts", []):
            stats["alerts"].append({
                "time": round(t, 1),
                "type": alert.get("type", ""),
                "severity": alert.get("severity", ""),
                "score": alert.get("score", 0),
                "desc": alert.get("description", "")[:80],
            })

        # ── POS simulation ──
        if t >= pos_trigger_sec and not pos_triggered:
            pos_triggered = True
            pos_active = True
            pos_start_time = t
            bridge.on_pos_event({
                "event_type": "CASH_SALE",
                "amount": POS_BILL_AMOUNT,
                "transaction_id": "TXN-LIVE-001",
            })
            print(f"  [{t:.1f}s] POS CASH_SALE: Rs {POS_BILL_AMOUNT}")

        if pos_active:
            elapsed_txn = t - pos_start_time

            # Track deposits/diversions
            if dn > prev_drawer_notes:
                new = dn - prev_drawer_notes
                notes_deposited += new
                new_denoms = cash.get("drawer_denominations", [])[prev_drawer_notes:]
                for nd in new_denoms:
                    rupees_deposited += nd.get("denomination", 100)
            if hn > prev_hand_notes:
                new = hn - prev_hand_notes
                notes_diverted += new
                new_denoms = cash.get("hand_denominations", [])[prev_hand_notes:]
                for nd in new_denoms:
                    rupees_diverted += nd.get("denomination", 100)

            prev_drawer_notes = dn
            prev_hand_notes = hn

            if elapsed_txn > txn_window:
                missing = POS_BILL_AMOUNT - rupees_deposited
                if rupees_diverted > 0 or missing > 50:
                    skimming_alert = True
                    print(f"  [{t:.1f}s] SKIMMING ALERT! Deposited: Rs{rupees_deposited}, "
                          f"Diverted: Rs{rupees_diverted}, Missing: Rs{missing}")

        # Draw currency overlay
        annotated = draw_currency_overlay(
            annotated, result, bridge, t, pos_active,
            notes_deposited, notes_diverted,
            rupees_deposited, rupees_diverted,
            POS_BILL_AMOUNT, skimming_alert
        )

        writer.write(annotated)

        # Save key frame snapshots
        save_snapshot = False
        snapshot_reason = ""
        if frame_idx == 1:
            save_snapshot = True
            snapshot_reason = "first_frame"
        elif frame_idx == total_frames:
            save_snapshot = True
            snapshot_reason = "last_frame"
        elif abs(t - pos_trigger_sec) < (1.0 / src_fps):
            save_snapshot = True
            snapshot_reason = "pos_event"
        elif dn >= 2 and frame_idx % int(src_fps) == 0:
            save_snapshot = True
            snapshot_reason = f"notes_detected_{dn}"
        elif skimming_alert and not hasattr(main, '_alert_saved'):
            save_snapshot = True
            snapshot_reason = "skimming_alert"
            main._alert_saved = True
        elif frame_idx % int(src_fps * 2) == 0:
            save_snapshot = True
            snapshot_reason = f"periodic_{t:.0f}s"

        if save_snapshot:
            snap_path = os.path.join(
                snapshot_dir, f"{snapshot_reason}_{frame_idx:05d}.jpg"
            )
            cv2.imwrite(snap_path, annotated)

        if frame_idx % int(src_fps * 2) == 0:
            pct = frame_idx / total_frames * 100
            print(f"\r  Progress: {pct:.0f}% | Frame {frame_idx}/{total_frames} | "
                  f"Notes: {dn}D/{hn}H | Alerts: {len(stats['alerts'])}   ",
                  end="", flush=True)

    cap.release()
    writer.release()
    bridge.close()

    elapsed = time.time() - start_time
    print(f"\r  Done! {frame_idx} frames in {elapsed:.1f}s "
          f"({frame_idx/elapsed:.1f} fps)                    ")

    # ── Generate Report ──
    report_lines = []
    def rpt(line=""):
        report_lines.append(line)
        print(line)

    rpt()
    rpt("=" * 70)
    rpt("  PetPooja — CURRENCY DETECTION FORENSIC REPORT")
    rpt("  For Jury Presentation")
    rpt("=" * 70)
    rpt(f"  Generated:    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    rpt(f"  Video File:   {video_name}")
    rpt(f"  Resolution:   {src_w}x{src_h}")
    rpt(f"  Duration:     {duration:.1f}s ({total_frames} frames @ {src_fps:.0f}fps)")
    rpt()

    rpt("-" * 70)
    rpt("  SECTION 1: DRAWER DETECTION")
    rpt("-" * 70)
    total = stats["drawer_open_frames"] + stats["drawer_closed_frames"]
    open_pct = stats["drawer_open_frames"] / total * 100 if total else 0
    rpt(f"  Drawer OPEN:   {stats['drawer_open_frames']:4d} frames ({open_pct:.1f}%)")
    rpt(f"  Drawer CLOSED: {stats['drawer_closed_frames']:4d} frames ({100-open_pct:.1f}%)")
    rpt(f"  Method: SSIM + Edge + MOG2 hybrid (production-grade)")
    rpt()

    rpt("-" * 70)
    rpt("  SECTION 2: PERSON DETECTION (YOLOv8)")
    rpt("-" * 70)
    pres_pct = stats["person_present_frames"] / total * 100 if total else 0
    rpt(f"  Person PRESENT: {stats['person_present_frames']:4d} frames ({pres_pct:.1f}%)")
    rpt(f"  Person ABSENT:  {stats['person_absent_frames']:4d} frames ({100-pres_pct:.1f}%)")
    rpt()

    rpt("-" * 70)
    rpt("  SECTION 3: HAND ACTION RECOGNITION (MediaPipe)")
    rpt("-" * 70)
    for action, count in stats["actions"].most_common():
        pct = count / total * 100 if total else 0
        rpt(f"  {action:22s}: {count:4d} frames ({pct:.1f}%)")
    rpt(f"  Max suspicion score: {stats['max_suspicion']:.2f}")
    rpt(f"  Grip detections:     {stats['grip_frames']} frames")
    rpt(f"  Max hand velocity:   {stats['velocity_max']:.3f}")
    rpt()

    rpt("-" * 70)
    rpt("  SECTION 4: CURRENCY NOTE DETECTION")
    rpt("-" * 70)
    rpt(f"  Frames with notes detected: {stats['frames_with_notes']}")
    rpt(f"  Total note detections (drawer): {stats['total_notes_drawer']}")
    rpt(f"  Total note detections (hand):   {stats['total_notes_hand']}")
    rpt(f"  Max notes in drawer (single frame): {stats['max_notes_in_drawer_single']}")
    rpt(f"  Max notes in hand (single frame):   {stats['max_notes_in_hand_single']}")
    rpt(f"  Currency candidates processed:      {stats['currency_candidates_total']}")
    rpt()

    if stats["denominations_drawer"]:
        rpt("  Denomination Breakdown (Drawer):")
        for denom, count in sorted(stats["denominations_drawer"].items()):
            rpt(f"    Rs {denom:4d}: detected {count} times")
    if stats["denominations_hand"]:
        rpt("  Denomination Breakdown (Hand/Diverted):")
        for denom, count in sorted(stats["denominations_hand"].items()):
            rpt(f"    Rs {denom:4d}: detected {count} times")
    rpt()

    rpt("-" * 70)
    rpt("  SECTION 5: RISK LEVEL DISTRIBUTION")
    rpt("-" * 70)
    for level in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]:
        count = stats["risk_levels"].get(level, 0)
        pct = count / total * 100 if total else 0
        bar = "#" * int(pct / 2)
        rpt(f"  {level:10s}: {count:4d} ({pct:5.1f}%) {bar}")
    rpt()

    rpt("-" * 70)
    rpt("  SECTION 6: ANOMALY ALERTS")
    rpt("-" * 70)
    if stats["alerts"]:
        rpt(f"  Total alerts fired: {len(stats['alerts'])}")
        rpt()
        alert_types = Counter(a["type"] for a in stats["alerts"])
        for atype, count in alert_types.most_common():
            rpt(f"    {atype:35s}: {count}")
        rpt()
        rpt("  Alert Timeline:")
        for a in stats["alerts"]:
            rpt(f"    [{a['severity']:8s}] t={a['time']:5.1f}s | "
                f"{a['type']:30s} | score={a['score']:.2f}")
            rpt(f"             {a['desc']}")
    else:
        rpt("  No anomaly alerts fired.")
    rpt()

    rpt("-" * 70)
    rpt("  SECTION 7: CASH SKIMMING DETECTION (POS SIMULATION)")
    rpt("-" * 70)
    rpt(f"  POS Bill simulated at:    {pos_trigger_sec:.1f}s")
    rpt(f"  POS Amount:               Rs {POS_BILL_AMOUNT}")
    rpt(f"  Notes deposited (drawer): {notes_deposited}")
    rpt(f"  Rupees deposited:         Rs {rupees_deposited}")
    rpt(f"  Notes diverted (hand):    {notes_diverted}")
    rpt(f"  Rupees diverted:          Rs {rupees_diverted}")
    missing = POS_BILL_AMOUNT - rupees_deposited
    rpt(f"  Missing amount:           Rs {missing}")
    rpt(f"  Skimming alert:           {'YES' if skimming_alert else 'NO'}")
    if skimming_alert:
        theft_pct = rupees_diverted / POS_BILL_AMOUNT * 100 if POS_BILL_AMOUNT else 0
        rpt(f"  Theft percentage:         {theft_pct:.0f}%")
    rpt()

    rpt("=" * 70)
    rpt("  OUTPUT FILES")
    rpt("=" * 70)
    rpt(f"  Annotated Video: {os.path.abspath(output_video)}")
    rpt(f"  Report:          {os.path.abspath(report_file)}")
    rpt(f"  Key Frames:      {os.path.abspath(snapshot_dir)}/")

    snap_count = len([f for f in os.listdir(snapshot_dir) if f.endswith(".jpg")])
    rpt(f"  Snapshots saved: {snap_count}")
    file_size = os.path.getsize(output_video) / (1024 * 1024)
    rpt(f"  Video size:      {file_size:.1f} MB")
    rpt()
    rpt("=" * 70)
    rpt("  DETECTION COMPLETE — Ready for jury presentation")
    rpt("=" * 70)
    rpt()

    with open(report_file, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"\n  Report saved: {os.path.abspath(report_file)}")
    print(f"  Video saved:  {os.path.abspath(output_video)}")


if __name__ == "__main__":
    main()
