"""
PetPooja — Smart Currency Note Detector v2
============================================
Uses frame differencing to detect when notes are placed into the drawer,
then analyzes color of the new region to classify denomination.

Approach:
  1. Auto-detect the white container (cash drawer) ROI
  2. Track drawer ROI contents frame-to-frame
  3. When significant change occurs → insertion event
  4. Analyze the color of changed pixels to classify denomination
  5. Apply cooldown to avoid double-counting same insertion
  6. Annotate video with bounding boxes, denomination labels, running total

Output:
  1. Annotated video with real-time detection overlays
  2. Forensic report with denomination timeline + total Rs deposited

Usage:
    py detect_notes_video.py "path/to/video.mp4"
"""

import os
import sys
import cv2
import time
import math
import numpy as np
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUTPUT_DIR = "detection_report"

# ── Indian Currency Color Profiles (HSV) ──
# Calibrated from actual video measurements
DENOMINATIONS = [
    {
        "value": 100,
        "label": "Rs 100",
        "box_color": (210, 130, 200),
        "hsv_ranges": [
            # Lavender/purple - high hue, low-moderate saturation
            (np.array([100, 8, 100]),  np.array([170, 120, 240])),
            (np.array([110, 10, 110]), np.array([165, 100, 235])),
        ],
    },
    {
        "value": 20,
        "label": "Rs 20",
        "box_color": (50, 200, 100),
        "hsv_ranges": [
            # Green-yellow - moderate hue, HIGH saturation (S > 50)
            (np.array([15, 50, 100]),  np.array([55, 240, 255])),
            (np.array([18, 55, 120]), np.array([50, 220, 255])),
        ],
    },
    {
        "value": 500,
        "label": "Rs 500",
        "box_color": (150, 150, 140),
        "hsv_ranges": [
            # Grey-green/stone - moderate hue, LOW saturation
            (np.array([25, 8, 80]),  np.array([95, 50, 200])),
            (np.array([30, 5, 90]), np.array([90, 45, 195])),
        ],
    },
    {
        "value": 10,
        "label": "Rs 10",
        "box_color": (40, 90, 160),
        "hsv_ranges": [
            # Brown/chocolate - low hue, low-moderate saturation
            (np.array([3, 8, 60]),   np.array([25, 55, 200])),
            (np.array([5, 10, 70]),  np.array([22, 50, 195])),
        ],
    },
    {
        "value": 200,
        "label": "Rs 200",
        "box_color": (0, 180, 255),
        "hsv_ranges": [
            # Bright orange-yellow - very high saturation
            (np.array([10, 100, 150]), np.array([30, 255, 255])),
        ],
    },
    {
        "value": 50,
        "label": "Rs 50",
        "box_color": (230, 140, 40),
        "hsv_ranges": [
            # Fluorescent blue
            (np.array([90, 50, 100]), np.array([130, 255, 255])),
        ],
    },
]


def detect_container(frame):
    """
    Detect the white plastic container in the frame.
    Strict: small, square-ish, bright white object, not too big (not the bench).
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 185]), np.array([180, 55, 255]))

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = frame.shape[:2]
    frame_area = h * w
    best = None
    best_score = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < frame_area * 0.005:
            continue
        # Container should be small - max 8% of frame
        if area > frame_area * 0.08:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = max(bw, bh) / max(min(bw, bh), 1)
        # Container is roughly square (aspect < 2.5)
        if aspect > 2.5:
            continue
        # Rectangularity score
        fill = area / (bw * bh) if bw * bh > 0 else 0
        if fill < 0.5:
            continue
        # Prefer containers that are compact and well-filled
        score = area * fill / (aspect ** 0.5)
        if score > best_score:
            best_score = score
            best = (x, y, x + bw, y + bh)

    return best


def classify_by_color(hsv_region):
    """
    Classify a region's denomination by matching its HSV pixels
    against known currency color profiles.
    Masks out skin-colored and white/grey pixels first.
    Returns (value, label, confidence).
    """
    if hsv_region.size == 0:
        return 10, "Rs 10", 0.0

    total_px = hsv_region.shape[0] * hsv_region.shape[1]
    if total_px == 0:
        return 10, "Rs 10", 0.0

    # Mask out skin tones (to avoid hand interference)
    skin_mask = cv2.inRange(hsv_region, np.array([0, 30, 60]),
                            np.array([20, 170, 200]))
    skin_mask2 = cv2.inRange(hsv_region, np.array([160, 30, 60]),
                             np.array([180, 170, 200]))
    skin_mask = cv2.bitwise_or(skin_mask, skin_mask2)

    # Mask out white/very bright (container walls)
    white_mask = cv2.inRange(hsv_region, np.array([0, 0, 200]),
                             np.array([180, 40, 255]))

    # Mask out very dark pixels
    dark_mask = cv2.inRange(hsv_region, np.array([0, 0, 0]),
                            np.array([180, 255, 50]))

    exclude = cv2.bitwise_or(skin_mask, white_mask)
    exclude = cv2.bitwise_or(exclude, dark_mask)
    valid_mask = cv2.bitwise_not(exclude)

    valid_px = cv2.countNonZero(valid_mask)
    if valid_px < 20:
        # Not enough non-skin/non-white pixels - fall back to all pixels
        valid_mask = np.ones(hsv_region.shape[:2], dtype=np.uint8) * 255
        valid_px = total_px

    # Get median HSV of valid pixels for decision-tree classification
    valid_pixels = hsv_region[valid_mask > 0]
    if len(valid_pixels) < 10:
        valid_pixels = hsv_region.reshape(-1, 3)

    med_h = np.median(valid_pixels[:, 0])
    med_s = np.median(valid_pixels[:, 1])
    med_v = np.median(valid_pixels[:, 2])

    # Decision tree based on measured HSV from actual video
    if med_h > 90:
        # High hue = lavender/purple = Rs 100
        return 100, "Rs 100", 0.8
    elif med_s > 50:
        # High saturation + moderate hue = green-yellow = Rs 20
        if med_h >= 15:
            return 20, "Rs 20", 0.75
        else:
            return 200, "Rs 200", 0.6
    elif med_s < 35 and med_h > 25:
        # Low saturation + moderate hue = grey-green = Rs 500
        return 500, "Rs 500", 0.65
    else:
        # Low-moderate saturation + low hue = brown = Rs 10
        return 10, "Rs 10", 0.6


def classify_changed_pixels(drawer_hsv, diff_mask):
    """
    Classify denomination using only the pixels that actually changed.
    More accurate than classifying the bounding box crop.
    """
    if diff_mask is None or drawer_hsv.size == 0:
        return 10, "Rs 10", 0.3

    h, w = drawer_hsv.shape[:2]
    dh, dw = diff_mask.shape[:2]

    # Resize diff_mask to match drawer_hsv if needed
    if (dh, dw) != (h, w):
        diff_mask = cv2.resize(diff_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    # Mask out skin/white/dark
    skin1 = cv2.inRange(drawer_hsv, np.array([0, 30, 60]), np.array([20, 170, 200]))
    skin2 = cv2.inRange(drawer_hsv, np.array([160, 30, 60]), np.array([180, 170, 200]))
    white_m = cv2.inRange(drawer_hsv, np.array([0, 0, 200]), np.array([180, 40, 255]))
    dark_m = cv2.inRange(drawer_hsv, np.array([0, 0, 0]), np.array([180, 255, 50]))
    exclude = cv2.bitwise_or(cv2.bitwise_or(skin1, skin2),
                             cv2.bitwise_or(white_m, dark_m))

    # Only changed AND non-skin/white/dark pixels
    valid = cv2.bitwise_and(diff_mask, cv2.bitwise_not(exclude))

    pixels = drawer_hsv[valid > 0]
    if len(pixels) < 10:
        pixels = drawer_hsv[diff_mask > 0]
    if len(pixels) < 5:
        return 10, "Rs 10", 0.3

    med_h = np.median(pixels[:, 0])
    med_s = np.median(pixels[:, 1])
    med_v = np.median(pixels[:, 2])

    # Decision tree based on measured HSV from actual video
    if med_h > 90:
        return 100, "Rs 100", 0.85
    elif med_s > 55:
        if 15 <= med_h <= 55:
            return 20, "Rs 20", 0.80
        else:
            return 200, "Rs 200", 0.6
    elif med_s < 30 and med_h > 30:
        return 500, "Rs 500", 0.70
    else:
        return 10, "Rs 10", 0.65


def get_drawer_crop(frame, roi):
    """Get a cropped region of the drawer."""
    x1, y1, x2, y2 = roi
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return frame[y1:y2, x1:x2].copy()


def compute_change(prev_gray, curr_gray, threshold=30):
    """
    Compute frame-to-frame change in drawer region.
    Returns (change_ratio, diff_mask, change_bbox).
    """
    if prev_gray is None or curr_gray is None:
        return 0, None, None

    if prev_gray.shape != curr_gray.shape:
        return 0, None, None

    diff = cv2.absdiff(prev_gray, curr_gray)
    _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    total_px = mask.shape[0] * mask.shape[1]
    change_px = cv2.countNonZero(mask)
    change_ratio = change_px / total_px if total_px > 0 else 0

    bbox = None
    if change_ratio > 0.02:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            all_pts = np.vstack(contours)
            bbox = cv2.boundingRect(all_pts)

    return change_ratio, mask, bbox


def detect_note_contours_in_drawer(frame_crop, min_area=150):
    """
    Detect note-like rectangular objects in the drawer crop.
    Returns list of (x, y, w, h) bounding boxes.
    """
    gray = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 20, 80)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    crop_h, crop_w = frame_crop.shape[:2]
    crop_area = crop_h * crop_w
    notes = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > crop_area * 0.85:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 15 or h < 12:
            continue
        aspect = max(w, h) / max(min(w, h), 1)
        if aspect < 1.2 or aspect > 5:
            continue
        fill = area / (w * h) if w * h > 0 else 0
        if fill < 0.35:
            continue
        notes.append((x, y, w, h, area))

    # Remove overlaps
    notes.sort(key=lambda n: n[4], reverse=True)
    keep = []
    for n in notes:
        overlap = False
        for k in keep:
            iou = _iou(n[:4], k[:4])
            if iou > 0.3:
                overlap = True
                break
        if not overlap:
            keep.append(n)

    return [(n[0], n[1], n[2], n[3]) for n in keep]


def _iou(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[0] + b1[2], b2[0] + b2[2])
    y2 = min(b1[1] + b1[3], b2[1] + b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0
    a1 = b1[2] * b1[3]
    a2 = b2[2] * b2[3]
    return inter / (a1 + a2 - inter)


def draw_overlay(frame, drawer_roi, deposits, curr_notes_in_drawer,
                 hand_note_info, t_sec, duration):
    """Draw complete detection overlay on the annotated frame."""
    h, w = frame.shape[:2]

    # Draw drawer ROI
    if drawer_roi:
        cx1, cy1, cx2, cy2 = drawer_roi
        cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (255, 255, 0), 2)
        cv2.putText(frame, "CASH DRAWER", (cx1, cy1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2, cv2.LINE_AA)

    # Draw note bounding boxes in drawer
    if drawer_roi and curr_notes_in_drawer:
        cx1, cy1 = drawer_roi[0], drawer_roi[1]
        for (nx, ny, nw, nh), denom_val, denom_label in curr_notes_in_drawer:
            abs_x, abs_y = nx + cx1, ny + cy1
            color = (0, 220, 0)
            for d in DENOMINATIONS:
                if d["value"] == denom_val:
                    color = d["box_color"]
                    break
            cv2.rectangle(frame, (abs_x, abs_y),
                          (abs_x + nw, abs_y + nh), color, 2)
            tag = f"{denom_label}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 2)
            cv2.rectangle(frame, (abs_x, abs_y - th - 6),
                          (abs_x + tw + 4, abs_y), color, -1)
            cv2.putText(frame, tag, (abs_x + 2, abs_y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)

    # Draw hand note info
    if hand_note_info:
        hx, hy, hw, hh, hlabel = hand_note_info
        cv2.rectangle(frame, (hx, hy), (hx + hw, hy + hh), (0, 0, 255), 2)
        tag = f"{hlabel} IN HAND"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 2)
        cv2.rectangle(frame, (hx, hy - th - 6), (hx + tw + 4, hy), (0, 0, 255), -1)
        cv2.putText(frame, tag, (hx + 2, hy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)

    # Summary panel
    px, py = 5, 5
    pw = 300
    total_rs = sum(d["value"] for d in deposits)
    num_events = len(deposits)
    ph = 160 + num_events * 20

    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py), (px + pw, min(py + ph, h - 5)),
                  (10, 10, 30), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (px, py), (px + pw, min(py + ph, h - 5)),
                  (0, 200, 255), 2)

    y = py + 20
    cv2.putText(frame, "PETPOOJA CURRENCY DETECTOR",
                (px + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 220, 255), 2, cv2.LINE_AA)
    y += 5
    cv2.line(frame, (px + 5, y), (px + pw - 5, y), (80, 80, 120), 1)
    y += 22

    # Running total
    cv2.putText(frame, f"TOTAL IN DRAWER: Rs {total_rs}",
                (px + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 100), 2, cv2.LINE_AA)
    y += 25

    # Denomination breakdown
    denom_counts = Counter()
    for d in deposits:
        denom_counts[d["value"]] += 1

    if denom_counts:
        for dv in sorted(denom_counts.keys(), reverse=True):
            cnt = denom_counts[dv]
            sub = dv * cnt
            color = (200, 200, 200)
            for dd in DENOMINATIONS:
                if dd["value"] == dv:
                    color = dd["box_color"]
                    break
            cv2.putText(frame, f"  Rs {dv} x {cnt} = Rs {sub}",
                        (px + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        color, 1, cv2.LINE_AA)
            y += 18

    y += 8
    cv2.line(frame, (px + 5, y), (px + pw - 5, y), (80, 80, 120), 1)
    y += 15

    # Timeline of deposits
    cv2.putText(frame, "DEPOSITS:",
                (px + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (0, 200, 255), 1, cv2.LINE_AA)
    y += 18
    for dep in deposits[-8:]:
        entry = f"[{dep['time']:.1f}s] {dep['label']} >> DRAWER"
        cv2.putText(frame, entry, (px + 10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (0, 255, 0), 1, cv2.LINE_AA)
        y += 16

    # Progress bar at bottom
    bar_y = h - 20
    bar_h = 12
    progress = t_sec / duration if duration > 0 else 0
    cv2.rectangle(frame, (5, bar_y), (w - 5, bar_y + bar_h), (50, 50, 50), -1)
    bar_w = int((w - 10) * progress)
    cv2.rectangle(frame, (5, bar_y), (5 + bar_w, bar_y + bar_h), (0, 200, 255), -1)
    cv2.putText(frame, f"{t_sec:.1f}s / {duration:.1f}s",
                (10, bar_y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                (200, 200, 200), 1, cv2.LINE_AA)

    return frame


def detect_hand_region(frame, drawer_roi):
    """
    Detect the hand-held note region (area to the right of the drawer).
    Uses skin color detection + contour analysis.
    """
    if not drawer_roi:
        return None

    h, w = frame.shape[:2]
    cx1, cy1, cx2, cy2 = drawer_roi

    # Search to the right of the drawer
    search_x1 = min(cx2, w - 1)
    search_y1 = max(0, cy1 - 50)
    search_x2 = w
    search_y2 = min(h, cy2 + 100)

    if search_x2 - search_x1 < 30:
        return None

    crop = frame[search_y1:search_y2, search_x1:search_x2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Look for note-colored regions
    for denom in DENOMINATIONS:
        for lower, upper in denom["hsv_ranges"]:
            mask = cv2.inRange(hsv, lower, upper)
            total_px = mask.shape[0] * mask.shape[1]
            if total_px == 0:
                continue
            ratio = cv2.countNonZero(mask) / total_px
            if ratio > 0.08:
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < 300:
                        continue
                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    aspect = max(bw, bh) / max(min(bw, bh), 1)
                    if 1.2 < aspect < 5:
                        abs_x = bx + search_x1
                        abs_y = by + search_y1
                        return (abs_x, abs_y, bw, bh, denom["label"])
    return None


def main():
    default_video = r"C:\Users\hhars\Downloads\WhatsApp Video 2026-02-21 at 9.12.28 AM.mp4"
    video_path = sys.argv[1] if len(sys.argv) > 1 else default_video

    if not os.path.exists(video_path):
        print(f"[ERROR] Video not found: {video_path}")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    snap_dir = os.path.join(OUTPUT_DIR, "note_snapshots")
    os.makedirs(snap_dir, exist_ok=True)

    video_name = os.path.basename(video_path)
    safe_name = video_name.replace(" ", "_").rsplit(".", 1)[0]
    output_video = os.path.join(OUTPUT_DIR, f"{safe_name}_currency_detected.mp4")
    report_file = os.path.join(OUTPUT_DIR, f"{safe_name}_currency_report.txt")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps

    print("=" * 65)
    print("  PetPooja — Smart Currency Note Detector v2")
    print("=" * 65)
    print(f"  Video:    {video_name}")
    print(f"  Size:     {src_w}x{src_h} @ {fps:.0f}fps")
    print(f"  Duration: {duration:.1f}s ({total_frames} frames)")
    print(f"  Output:   {output_video}")
    print("=" * 65)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video, fourcc, fps, (src_w, src_h))

    # Auto-detect container ROI from first 60 frames
    container_roi = None
    for i in range(min(60, total_frames)):
        ret, frame = cap.read()
        if not ret:
            break
        roi = detect_container(frame)
        if roi:
            container_roi = roi
            break

    if container_roi is None:
        container_roi = (src_w // 6, src_h // 3, src_w // 2, src_h * 2 // 3)
        print("  [WARN] Container not detected, using fallback ROI")
    else:
        print(f"  Container ROI: {container_roi}")

    # Pad container ROI slightly
    margin = 15
    cx1, cy1, cx2, cy2 = container_roi
    container_roi = (max(0, cx1 - margin), max(0, cy1 - margin),
                     min(src_w, cx2 + margin), min(src_h, cy2 + margin))

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # State tracking
    deposits = []
    prev_drawer_gray = None
    insertion_cooldown = 0
    COOLDOWN_FRAMES = int(fps * 1.8)   # 1.8s cooldown between deposits
    CHANGE_THRESHOLD = 0.10            # 10% pixel change to trigger

    # Smoothed contour count tracking
    contour_history = []
    SMOOTH_WINDOW = 8
    last_confirmed_count = 0

    frame_idx = 0
    start_time = time.time()
    snap_count = 0

    print(f"\n  Processing {total_frames} frames...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        t = frame_idx / fps

        # ROI is locked after initial detection to prevent drift

        # Get drawer crop
        drawer_crop = get_drawer_crop(frame, container_roi)
        if drawer_crop.size == 0:
            writer.write(frame)
            continue

        drawer_gray = cv2.cvtColor(drawer_crop, cv2.COLOR_BGR2GRAY)
        drawer_hsv = cv2.cvtColor(drawer_crop, cv2.COLOR_BGR2HSV)

        # Detect note-like contours in drawer
        note_bboxes = detect_note_contours_in_drawer(drawer_crop)
        curr_count = len(note_bboxes)
        contour_history.append(curr_count)
        if len(contour_history) > SMOOTH_WINDOW * 3:
            contour_history = contour_history[-(SMOOTH_WINDOW * 3):]

        # Smoothed note count (median of recent frames)
        recent = contour_history[-SMOOTH_WINDOW:]
        smoothed_count = int(np.median(recent)) if recent else 0

        # Classify each detected note contour in drawer
        classified_notes = []
        for (nx, ny, nw, nh) in note_bboxes:
            center_x1 = nx + nw // 5
            center_y1 = ny + nh // 5
            center_x2 = nx + 4 * nw // 5
            center_y2 = ny + 4 * nh // 5
            sample = drawer_hsv[center_y1:center_y2, center_x1:center_x2]
            val, label, conf = classify_by_color(sample)
            classified_notes.append(((nx, ny, nw, nh), val, label))

        # Insertion detection: TWO methods combined
        if insertion_cooldown > 0:
            insertion_cooldown -= 1

        detected_insertion = False
        change_bbox = None
        diff_mask = None
        change_ratio = 0.0

        if prev_drawer_gray is not None and insertion_cooldown == 0:
            # Method 1: Frame differencing
            change_ratio, diff_mask, change_bbox = compute_change(
                prev_drawer_gray, drawer_gray, threshold=25)

            frame_diff_trigger = change_ratio > CHANGE_THRESHOLD

            # Method 2: Smoothed contour count increased
            contour_increase = smoothed_count > last_confirmed_count

            # Trigger on EITHER strong frame change OR confirmed contour increase
            # But require SOME frame change even for contour method
            if frame_diff_trigger and change_bbox is not None:
                detected_insertion = True
            elif contour_increase and change_ratio > 0.04:
                detected_insertion = True

        if detected_insertion:
            # Classify the NEW note by analyzing only the changed pixels
            new_val, new_label, new_conf = classify_changed_pixels(
                drawer_hsv, diff_mask)

            # If contours found, use the largest contour's classification
            if classified_notes:
                sorted_notes = sorted(classified_notes,
                                      key=lambda n: n[0][2] * n[0][3],
                                      reverse=True)
                best_note = sorted_notes[0]
                if best_note[2] != "unknown":
                    new_val = best_note[1]
                    new_label = best_note[2]

            deposits.append({
                "time": t,
                "frame": frame_idx,
                "value": new_val,
                "label": new_label,
                "confidence": new_conf,
                "change_ratio": change_ratio if change_bbox else 0,
            })

            last_confirmed_count = max(last_confirmed_count, smoothed_count)

            print(f"  [{t:5.1f}s] NOTE DEPOSITED: {new_label} "
                  f"(contours={curr_count}, smooth={smoothed_count})")

            insertion_cooldown = COOLDOWN_FRAMES

            snap_count += 1
            snap_path = os.path.join(snap_dir,
                                     f"deposit_{snap_count}_{t:.1f}s.jpg")
            annotated_snap = frame.copy()
            annotated_snap = draw_overlay(
                annotated_snap, container_roi, deposits,
                classified_notes, None, t, duration)
            cv2.imwrite(snap_path, annotated_snap)

        prev_drawer_gray = drawer_gray.copy()

        # Detect note in hand
        hand_info = detect_hand_region(frame, container_roi)

        # Draw annotated frame
        annotated = frame.copy()
        annotated = draw_overlay(
            annotated, container_roi, deposits,
            classified_notes, hand_info, t, duration)

        writer.write(annotated)

        if frame_idx % int(fps * 2) == 0:
            total_rs = sum(d["value"] for d in deposits)
            pct = frame_idx / total_frames * 100
            print(f"\r  Progress: {pct:.0f}% | Deposits: {len(deposits)} | "
                  f"Total: Rs {total_rs}       ", end="", flush=True)

    cap.release()
    writer.release()
    elapsed = time.time() - start_time

    total_rs = sum(d["value"] for d in deposits)
    print(f"\r  Done! {frame_idx} frames in {elapsed:.1f}s"
          f" | {len(deposits)} deposits | Rs {total_rs}         ")

    # ── Generate Report ──
    rpt = []
    def p(line=""):
        rpt.append(line)

    p("=" * 65)
    p("  PETPOOJA — CURRENCY NOTE DETECTION REPORT")
    p("  Forensic Analysis for Jury Presentation")
    p("=" * 65)
    p(f"  Date:       {time.strftime('%Y-%m-%d %H:%M:%S')}")
    p(f"  Video:      {video_name}")
    p(f"  Duration:   {duration:.1f}s")
    p(f"  Resolution: {src_w}x{src_h}")
    p()
    p("-" * 65)
    p("  DETECTION METHOD")
    p("-" * 65)
    p("  1. Auto-detect cash drawer (white container) via HSV segmentation")
    p("  2. Frame-by-frame differencing in drawer region (threshold: 10%)")
    p("  3. When significant change detected, classify NEW note by color")
    p("  4. HSV decision-tree classifier (skin/white pixels masked out)")
    p("  5. 1.8s cooldown between deposits to prevent double-counting")
    p("  6. Contour analysis as secondary classifier for visible notes")
    p()
    p("-" * 65)
    p("  DETECTION SUMMARY")
    p("-" * 65)
    p(f"  Total Notes Deposited:  {len(deposits)}")
    p(f"  Total Amount:           Rs {total_rs}")
    p()

    denom_counts = Counter()
    for d in deposits:
        denom_counts[d["value"]] += 1

    if denom_counts:
        p(f"  {'DENOMINATION':>14s} | {'COUNT':>5s} | {'SUBTOTAL':>10s}")
        p("  " + "-" * 38)
        for dv in sorted(denom_counts.keys(), reverse=True):
            cnt = denom_counts[dv]
            sub = dv * cnt
            p(f"  Rs {dv:>10d} | {cnt:>5d} | Rs {sub:>7d}")
        p("  " + "-" * 38)
        p(f"  {'TOTAL':>14s} | {sum(denom_counts.values()):>5d} | Rs {total_rs:>7d}")
    p()

    p("-" * 65)
    p("  DEPOSIT TIMELINE")
    p("-" * 65)
    for i, dep in enumerate(deposits, 1):
        p(f"  {i:>2d}. [{dep['time']:5.1f}s] {dep['label']:>8s} deposited "
          f"(confidence: {dep['confidence']:.0%})")
    p()

    p("-" * 65)
    p("  OUTPUT FILES")
    p("-" * 65)
    p(f"  Annotated Video: {os.path.abspath(output_video)}")
    p(f"  This Report:     {os.path.abspath(report_file)}")
    p(f"  Snapshots:       {os.path.abspath(snap_dir)}/ ({snap_count} images)")
    if os.path.exists(output_video):
        fsize = os.path.getsize(output_video) / (1024 * 1024)
        p(f"  Video Size:      {fsize:.1f} MB")
    p()

    p("=" * 65)
    p("  CONCLUSION")
    p("=" * 65)
    p(f"  The PetPooja AI system detected {len(deposits)} currency notes")
    p(f"  being deposited into the cash drawer, totaling Rs {total_rs}.")
    p()
    if deposits:
        p("  Denominations detected in order:")
        for i, dep in enumerate(deposits, 1):
            p(f"    {i}. {dep['label']} at {dep['time']:.1f}s")
    p()
    p("=" * 65)

    report_text = "\n".join(rpt)
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_text)

    # Print report (ascii-safe)
    for line in rpt:
        try:
            print(line)
        except UnicodeEncodeError:
            print(line.encode("ascii", "replace").decode())

    print()
    print(f"  Report: {os.path.abspath(report_file)}")
    print(f"  Video:  {os.path.abspath(output_video)}")


if __name__ == "__main__":
    main()
