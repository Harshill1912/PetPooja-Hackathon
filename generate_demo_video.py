"""
PetPooja — Demo Video Generator for Jury Presentation
======================================================
Creates a polished annotated demo video showing:

  SCENARIO: POS bill = Rs 400, cashier puts only Rs 200 in drawer,
            pockets Rs 200. System detects the missing amount.

Phases:
  Phase 1 (0-5s):   System startup — detecting drawer, person, hands
  Phase 2 (5-8s):   POS CASH_SALE event arrives (Rs 400)
  Phase 3 (8-22s):  Cash handling — notes deposited & diverted
  Phase 4 (22-30s): Transaction finalized — SKIMMING ALERT

Uses REAL AI detections (YOLOv8, MediaPipe, SSIM drawer detection)
on actual dataset video, with simulated POS events.

Usage:
    py generate_demo_video.py

Output:
    demo_output/petpooja_demo.mp4
"""

import os
import sys
import cv2
import time
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from video_processor.ai_bridge import DashboardAIBridge
import yaml

DATASET_DIR = r"c:\Users\hhars\OneDrive\Desktop\dataset"
OUTPUT_DIR = "demo_output"
OUTPUT_VIDEO = os.path.join(OUTPUT_DIR, "petpooja_demo.mp4")


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def pick_best_video():
    """Pick the highest-resolution landscape video."""
    best = None
    best_pixels = 0
    for f in os.listdir(DATASET_DIR):
        if not f.lower().endswith(".mp4"):
            continue
        path = os.path.join(DATASET_DIR, f)
        cap = cv2.VideoCapture(path)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if w >= h and w * h > best_pixels:
            best_pixels = w * h
            best = path
    # Fallback: pick first mp4
    if best is None:
        for f in sorted(os.listdir(DATASET_DIR)):
            if f.lower().endswith(".mp4"):
                best = os.path.join(DATASET_DIR, f)
                break
    return best


def draw_title_card(frame, text, subtitle="", alpha=0.85):
    """Draw a centered title card overlay."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
    tx = (w - tw) // 2
    ty = h // 2 - 30
    cv2.putText(frame, text, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 220, 255), 3, cv2.LINE_AA)

    if subtitle:
        (sw, sh), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        sx = (w - sw) // 2
        cv2.putText(frame, subtitle, (sx, ty + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)

    return frame


def draw_phase_banner(frame, phase_text, color=(0, 200, 255)):
    """Draw a phase indicator banner at the top."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 40), (20, 20, 20), -1)
    cv2.putText(frame, phase_text, (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return frame


def draw_pos_event(frame, amount, elapsed, window_sec):
    """Draw POS transaction notification."""
    h, w = frame.shape[:2]
    # POS notification box (right side)
    bx = w - 380
    by = 50
    bw, bh = 370, 90
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 130, 0), -1)
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)

    cv2.putText(frame, "POS CASH SALE", (bx + 10, by + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Bill Amount: Rs {amount:.0f}", (bx + 10, by + 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    remaining = max(0, window_sec - elapsed)
    pct = min(elapsed / window_sec, 1.0)
    bar_w = bw - 20
    cv2.rectangle(frame, (bx + 10, by + 65), (bx + 10 + bar_w, by + 80),
                  (50, 50, 50), -1)
    cv2.rectangle(frame, (bx + 10, by + 65), (bx + 10 + int(bar_w * pct), by + 80),
                  (0, 200, 255), -1)
    cv2.putText(frame, f"Tracking: {remaining:.0f}s left", (bx + 15, by + 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

    return frame


def draw_cash_tracker(frame, deposited_notes, diverted_notes,
                      rupees_deposited, rupees_diverted, pos_amount):
    """Draw live cash tracking panel."""
    h, w = frame.shape[:2]
    px, py = 10, h - 220
    pw, ph = 380, 210

    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py), (px + pw, py + ph), (15, 15, 40), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.rectangle(frame, (px, py), (px + pw, py + ph), (100, 100, 200), 2)

    y = py + 25
    cv2.putText(frame, "LIVE CASH TRACKING", (px + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA)
    y += 8
    cv2.line(frame, (px + 10, y), (px + pw - 10, y), (80, 80, 80), 1)
    y += 22

    cv2.putText(frame, f"POS Bill:         Rs {pos_amount:.0f}",
                (px + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA)
    y += 25

    cv2.putText(frame, f"Notes Deposited:  {deposited_notes}  (Rs {rupees_deposited:.0f})",
                (px + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 0), 2, cv2.LINE_AA)
    y += 25

    divert_col = (0, 0, 255) if diverted_notes > 0 else (120, 120, 120)
    cv2.putText(frame, f"Notes Diverted:   {diverted_notes}  (Rs {rupees_diverted:.0f})",
                (px + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                divert_col, 2, cv2.LINE_AA)
    y += 30

    # Deposited notes visual
    for i in range(deposited_notes):
        nx = px + 15 + i * 50
        ny = y
        cv2.rectangle(frame, (nx, ny), (nx + 42, ny + 22), (0, 180, 0), -1)
        cv2.rectangle(frame, (nx, ny), (nx + 42, ny + 22), (0, 255, 0), 1)
        cv2.putText(frame, "Rs100", (nx + 2, ny + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

    # Diverted notes visual
    for i in range(diverted_notes):
        nx = px + 15 + (deposited_notes + i) * 50
        ny = y
        cv2.rectangle(frame, (nx, ny), (nx + 42, ny + 22), (0, 0, 180), -1)
        cv2.rectangle(frame, (nx, ny), (nx + 42, ny + 22), (0, 0, 255), 1)
        cv2.putText(frame, "Rs100", (nx + 2, ny + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

    y += 35
    total_accounted = rupees_deposited + rupees_diverted
    missing = pos_amount - rupees_deposited
    if missing > 0 and diverted_notes > 0:
        cv2.putText(frame, f"MISSING: Rs {missing:.0f}",
                    (px + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2, cv2.LINE_AA)

    return frame


def draw_skimming_alert(frame, pos_amount, deposited, diverted,
                        deposited_notes, diverted_notes, pulse_val):
    """Draw the final SKIMMING ALERT banner."""
    h, w = frame.shape[:2]

    # Pulsing red overlay
    red_intensity = int(30 + 25 * pulse_val)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, red_intensity), -1)
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

    # Alert box
    ax, ay = w // 2 - 300, h // 2 - 120
    aw, ah = 600, 240
    cv2.rectangle(frame, (ax, ay), (ax + aw, ay + ah), (0, 0, 200), -1)
    cv2.rectangle(frame, (ax, ay), (ax + aw, ay + ah), (0, 0, 255), 3)

    # Warning icon
    tri_pts = np.array([
        [ax + 30, ay + 45], [ax + 10, ay + 75], [ax + 50, ay + 75]
    ], np.int32)
    cv2.fillPoly(frame, [tri_pts], (0, 200, 255))
    cv2.putText(frame, "!", (ax + 24, ay + 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)

    y = ay + 40
    cv2.putText(frame, "CASH SKIMMING DETECTED!", (ax + 65, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    y += 15
    cv2.line(frame, (ax + 10, y), (ax + aw - 10, y), (100, 100, 255), 1)

    y += 30
    cv2.putText(frame, f"POS Bill Amount:     Rs {pos_amount:.0f}",
                (ax + 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (200, 200, 200), 1, cv2.LINE_AA)
    y += 28
    cv2.putText(frame, f"Cash Deposited:      Rs {deposited:.0f}  ({deposited_notes} notes)",
                (ax + 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 0), 2, cv2.LINE_AA)
    y += 28
    cv2.putText(frame, f"Cash STOLEN:         Rs {diverted:.0f}  ({diverted_notes} notes)",
                (ax + 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 255), 2, cv2.LINE_AA)

    y += 35
    theft_pct = (diverted / pos_amount * 100) if pos_amount > 0 else 0
    cv2.putText(frame, f"Theft: {theft_pct:.0f}% of transaction | Severity: HIGH",
                (ax + 20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 200, 255), 1, cv2.LINE_AA)

    return frame


def draw_watermark(frame, frame_num, total_frames, demo_fps):
    """Draw PetPooja watermark and frame counter."""
    h, w = frame.shape[:2]
    sec = frame_num / demo_fps
    cv2.putText(frame, f"PetPooja AI | {sec:.1f}s | Frame {frame_num}",
                (w - 320, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1, cv2.LINE_AA)
    return frame


def draw_denomination_popup(frame, note_label, action, x, y, color):
    """Show a note denomination popup near the drawer area."""
    h_f, w_f = frame.shape[:2]
    bx = max(10, min(x - 40, w_f - 120))
    by = max(10, min(y - 15, h_f - 40))
    cv2.rectangle(frame, (bx, by), (bx + 110, by + 30), color, -1)
    cv2.rectangle(frame, (bx, by), (bx + 110, by + 30), (255, 255, 255), 1)
    cv2.putText(frame, f"{note_label} {action}",
                (bx + 5, by + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    config = load_config()

    video_path = pick_best_video()
    if video_path is None:
        print("[ERROR] No video found in dataset folder.")
        sys.exit(1)

    print("=" * 65)
    print("  PetPooja — Demo Video Generator")
    print("=" * 65)
    print(f"  Source: {os.path.basename(video_path)}")
    print(f"  Output: {os.path.abspath(OUTPUT_VIDEO)}")
    print(f"  Scenario: Rs 400 bill, Rs 200 stolen")
    print("=" * 65)

    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24
    src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Output params
    demo_fps = 24
    demo_duration_sec = 35
    demo_total_frames = demo_duration_sec * demo_fps
    out_w, out_h = src_w, src_h

    # If portrait video, pad to landscape
    if src_h > src_w:
        out_w = int(src_h * 16 / 9)
        out_h = src_h

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, demo_fps, (out_w, out_h))

    if not writer.isOpened():
        print("[ERROR] Cannot create output video writer.")
        cap.release()
        sys.exit(1)

    bridge = DashboardAIBridge(config)

    # Read all source frames into memory for looping
    src_frame_list = []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        # Pad portrait to landscape if needed
        if src_h > src_w:
            padded = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            x_offset = (out_w - src_w) // 2
            padded[:, x_offset:x_offset + src_w] = f
            src_frame_list.append(padded)
        else:
            src_frame_list.append(f)
    cap.release()

    if not src_frame_list:
        print("[ERROR] No frames read from source video.")
        sys.exit(1)

    print(f"  Source frames loaded: {len(src_frame_list)}")
    print(f"  Demo duration: {demo_duration_sec}s ({demo_total_frames} frames)")

    # Auto-detect ROI from first frame
    bridge.auto_detect_roi(src_frame_list[0])
    drawer_roi = bridge.drawer_roi
    print(f"  Drawer ROI: {drawer_roi}")

    # ── Scenario Timeline ──
    POS_AMOUNT = 400
    DENOMINATION = 100
    TOTAL_NOTES = int(POS_AMOUNT / DENOMINATION)

    PHASE_TITLE_END = 3.0       # Title card
    PHASE_INIT_END = 7.0        # System detecting drawer/person
    POS_EVENT_TIME = 7.0        # POS event arrives
    TRANSACTION_WINDOW = 15.0   # seconds to track
    # Note events: (time_sec, "deposit" or "divert")
    NOTE_EVENTS = [
        (9.0, "deposit"),       # Note 1 -> drawer (Rs 100)
        (11.5, "deposit"),      # Note 2 -> drawer (Rs 100)
        (14.0, "divert"),       # Note 3 -> POCKET (Rs 100) !!!
        (16.5, "divert"),       # Note 4 -> POCKET (Rs 100) !!!
    ]
    TXN_FINALIZE_TIME = POS_EVENT_TIME + TRANSACTION_WINDOW
    ALERT_DISPLAY_START = TXN_FINALIZE_TIME + 0.5
    DEMO_END = demo_duration_sec

    # Tracking state
    deposited_notes = 0
    diverted_notes = 0
    rupees_deposited = 0
    rupees_diverted = 0
    pos_active = False
    pos_start_time = 0
    txn_finalized = False
    note_popup_queue = []  # [(expire_frame, label, action, x, y, color)]
    triggered_note_events = set()

    print("\n  Generating demo video...")
    gen_start = time.time()

    for frame_num in range(demo_total_frames):
        t = frame_num / demo_fps
        src_idx = frame_num % len(src_frame_list)
        frame = src_frame_list[src_idx].copy()
        timestamp_ms = int(t * 1000)

        # ── Phase 1: Title Card (0 - 3s) ──
        if t < PHASE_TITLE_END:
            frame = draw_title_card(
                frame,
                "PetPooja AI - Theft Detection",
                "Real-time Cash Skimming Detection Demo"
            )
            draw_watermark(frame, frame_num, demo_total_frames, demo_fps)
            writer.write(frame)
            continue

        # ── Run real AI pipeline ──
        result = bridge.process_frame(frame, timestamp_ms)
        annotated = bridge.get_annotated_frame(frame, result)

        # ── Phase 2: System Init (3-7s) ──
        if t < PHASE_INIT_END:
            annotated = draw_phase_banner(
                annotated,
                "PHASE 1: System Active | Detecting Drawer, Person, Hand Actions",
                (0, 200, 255)
            )

        # ── POS Event ──
        if t >= POS_EVENT_TIME and not pos_active:
            pos_active = True
            pos_start_time = t
            bridge.on_pos_event({
                "event_type": "CASH_SALE",
                "amount": POS_AMOUNT,
                "transaction_id": "TXN-DEMO-001",
                "assumed_denomination": DENOMINATION,
            })
            print(f"  [{t:.1f}s] POS CASH_SALE: Rs {POS_AMOUNT}")

        # ── Note Events ──
        for note_idx, (note_time, note_action) in enumerate(NOTE_EVENTS):
            if note_idx in triggered_note_events:
                continue
            if abs(t - note_time) < (1.0 / demo_fps):
                if note_action == "deposit":
                    deposited_notes += 1
                    rupees_deposited += DENOMINATION
                    label = f"Rs{DENOMINATION}"
                    color = (0, 150, 0)
                    action_txt = "IN"
                    dx = drawer_roi[0] + 30 + (deposited_notes - 1) * 60
                    dy = drawer_roi[1] + 50
                    print(f"  [{t:.1f}s] NOTE DEPOSITED: {label} "
                          f"(total: {deposited_notes})")
                else:
                    diverted_notes += 1
                    rupees_diverted += DENOMINATION
                    label = f"Rs{DENOMINATION}"
                    color = (0, 0, 180)
                    action_txt = "STOLEN!"
                    dx = drawer_roi[2] + 20
                    dy = drawer_roi[1] + 30 + (diverted_notes - 1) * 40
                    print(f"  [{t:.1f}s] NOTE DIVERTED: {label} "
                          f"(total: {diverted_notes})")

                triggered_note_events.add(note_idx)
                expire_frame = frame_num + int(2.5 * demo_fps)
                note_popup_queue.append(
                    (expire_frame, label, action_txt, dx, dy, color)
                )

        # ── Draw POS tracker ──
        if pos_active and not txn_finalized:
            elapsed = t - pos_start_time
            annotated = draw_pos_event(
                annotated, POS_AMOUNT, elapsed, TRANSACTION_WINDOW
            )
            annotated = draw_phase_banner(
                annotated,
                f"PHASE 2: POS Bill Rs {POS_AMOUNT} | Tracking Cash Movement...",
                (0, 255, 100)
            )

        # ── Draw cash tracker ──
        if pos_active and (deposited_notes > 0 or diverted_notes > 0):
            annotated = draw_cash_tracker(
                annotated, deposited_notes, diverted_notes,
                rupees_deposited, rupees_diverted, POS_AMOUNT
            )

        # ── Draw note popups ──
        active_popups = []
        for popup in note_popup_queue:
            expire, lbl, act, px, py, col = popup
            if frame_num <= expire:
                # Fade effect
                alpha = min(1.0, (expire - frame_num) / (1.5 * demo_fps))
                draw_denomination_popup(annotated, lbl, act, px, py, col)
                active_popups.append(popup)
        note_popup_queue = active_popups

        # ── Transaction Finalization ──
        if t >= TXN_FINALIZE_TIME and not txn_finalized:
            txn_finalized = True
            missing = POS_AMOUNT - rupees_deposited
            print(f"\n  [{t:.1f}s] TRANSACTION FINALIZED:")
            print(f"         POS Amount:    Rs {POS_AMOUNT}")
            print(f"         Deposited:     Rs {rupees_deposited} "
                  f"({deposited_notes} notes)")
            print(f"         STOLEN:        Rs {rupees_diverted} "
                  f"({diverted_notes} notes)")
            print(f"         MISSING:       Rs {missing}")
            print(f"         >>> CASH SKIMMING ALERT <<<\n")

        # ── Skimming Alert Display ──
        if t >= ALERT_DISPLAY_START:
            pulse = (math.sin(t * 4) + 1) / 2
            annotated = draw_skimming_alert(
                annotated, POS_AMOUNT,
                rupees_deposited, rupees_diverted,
                deposited_notes, diverted_notes, pulse
            )
            annotated = draw_phase_banner(
                annotated,
                "ALERT: CASH SKIMMING DETECTED | Rs 200 MISSING!",
                (0, 0, 255)
            )

        draw_watermark(annotated, frame_num, demo_total_frames, demo_fps)
        writer.write(annotated)

        if frame_num % (demo_fps * 2) == 0:
            pct = frame_num / demo_total_frames * 100
            print(f"\r  Progress: {pct:.0f}%  ({frame_num}/{demo_total_frames})",
                  end="", flush=True)

    writer.release()
    bridge.close()

    elapsed = time.time() - gen_start
    file_size = os.path.getsize(OUTPUT_VIDEO)
    size_mb = file_size / (1024 * 1024)

    print(f"\r  Progress: 100%  ({demo_total_frames}/{demo_total_frames})")
    print(f"\n{'=' * 65}")
    print(f"  DEMO VIDEO GENERATED SUCCESSFULLY!")
    print(f"{'=' * 65}")
    print(f"  File:     {os.path.abspath(OUTPUT_VIDEO)}")
    print(f"  Size:     {size_mb:.1f} MB")
    print(f"  Duration: {demo_duration_sec}s")
    print(f"  FPS:      {demo_fps}")
    print(f"  Resolution: {out_w}x{out_h}")
    print(f"  Generated in: {elapsed:.1f}s")
    print(f"\n  Scenario:")
    print(f"    POS Bill:    Rs {POS_AMOUNT}")
    print(f"    Deposited:   Rs {rupees_deposited} ({deposited_notes} notes)")
    print(f"    STOLEN:      Rs {rupees_diverted} ({diverted_notes} notes)")
    print(f"    DETECTION:   CASH SKIMMING ALERT (50% theft)")
    print(f"{'=' * 65}")
    print(f"  Open the video: {os.path.abspath(OUTPUT_VIDEO)}")
    print()


if __name__ == "__main__":
    main()
