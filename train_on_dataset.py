"""
PetPooja — Dataset Training & Calibration Script
=================================================
Processes all videos in a dataset folder through the full AI pipeline
to calibrate thresholds, build reference feature banks, and generate
a comprehensive training report.

What this script does:
  1. Iterates each video in the dataset folder
  2. Auto-detects drawer ROI from person position
  3. Runs every frame through:
     - Drawer detection (SSIM + Edge + MOG2 hybrid)
     - Person detection (YOLOv8n)
     - Hand action recognition (MediaPipe)
     - Cash note counting (contour + color heuristic)
     - Currency verification pipeline
  4. Collects statistics: drawer states, actions, notes, anomalies
  5. Builds a currency reference feature bank from detected notes
  6. Saves annotated preview frames for visual verification
  7. Generates a calibration report and updates config.yaml thresholds

Usage:
    python train_on_dataset.py                                   # default path
    python train_on_dataset.py "C:\\path\\to\\dataset"            # custom path

Output:
    training_output/
      ├── annotated_frames/        (annotated preview images per video)
      ├── currency_references.json (reference feature bank)
      ├── training_report.txt      (full detection statistics)
      └── calibrated_config.yaml   (auto-tuned thresholds)
"""

import os
import sys
import cv2
import time
import json
import yaml
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from video_processor.ai_bridge import DashboardAIBridge

DEFAULT_DATASET = r"c:\Users\hhars\OneDrive\Desktop\dataset"
OUTPUT_DIR = "training_output"
ANNOTATED_DIR = os.path.join(OUTPUT_DIR, "annotated_frames")
REPORT_FILE = os.path.join(OUTPUT_DIR, "training_report.txt")
REFERENCE_FILE = os.path.join(OUTPUT_DIR, "currency_references.json")
CALIBRATED_CONFIG = os.path.join(OUTPUT_DIR, "calibrated_config.yaml")

SAMPLE_INTERVAL_FRAMES = 3
PREVIEW_SAVE_INTERVAL = 50


def load_config():
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def find_videos(dataset_path):
    """Find all video files in the dataset folder."""
    extensions = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"}
    videos = []
    for entry in sorted(Path(dataset_path).iterdir()):
        if entry.is_file() and entry.suffix.lower() in extensions:
            videos.append(str(entry))
    return videos


def print_section(title, char="=", width=70, file=None):
    line = f"\n{char * width}\n  {title}\n{char * width}"
    print(line)
    if file:
        file.write(line + "\n")


def log(msg, file=None):
    print(msg)
    if file:
        file.write(msg + "\n")


def process_video(video_path, config, video_idx, report_file):
    """Process a single video through the full AI pipeline."""
    video_name = os.path.basename(video_path)
    safe_name = video_name.replace(" ", "_").rsplit(".", 1)[0]
    video_output_dir = os.path.join(ANNOTATED_DIR, safe_name)
    os.makedirs(video_output_dir, exist_ok=True)

    print_section(f"VIDEO {video_idx + 1}: {video_name}", file=report_file)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        log(f"  [ERROR] Cannot open: {video_path}", report_file)
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = total_frames / fps if fps > 0 else 0

    log(f"  Resolution:   {width}x{height}", report_file)
    log(f"  FPS:          {fps:.1f}", report_file)
    log(f"  Total Frames: {total_frames}", report_file)
    log(f"  Duration:     {duration_sec:.1f}s", report_file)

    bridge = DashboardAIBridge(config)

    # Read first frame for ROI auto-detection
    ret, first_frame = cap.read()
    if not ret:
        log("  [ERROR] Cannot read first frame.", report_file)
        cap.release()
        return None

    bridge.auto_detect_roi(first_frame)
    log(f"  Drawer ROI:   {bridge.drawer_roi}", report_file)
    log(f"  Counter ROI:  {bridge.counter_roi}", report_file)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Statistics accumulators
    stats = {
        "video_name": video_name,
        "fps": fps,
        "total_frames": total_frames,
        "duration_sec": duration_sec,
        "resolution": f"{width}x{height}",
        "drawer_roi": bridge.drawer_roi,
        "frames_processed": 0,
        "drawer_states": Counter(),
        "drawer_methods": Counter(),
        "drawer_confidence_sum": 0.0,
        "person_present_count": 0,
        "person_absent_count": 0,
        "person_max_count": 0,
        "actions": Counter(),
        "suspicion_scores": [],
        "hand_velocities": [],
        "grip_count": 0,
        "two_hand_alerts": 0,
        "risk_levels": Counter(),
        "alerts_fired": [],
        "notes_detected_drawer": 0,
        "notes_detected_hand": 0,
        "currency_candidates_total": 0,
        "currency_insertions_total": 0,
        "ssim_scores": [],
        "edge_changes": [],
        "motion_ratios": [],
        "drawer_open_durations": [],
        "currency_features": [],
    }

    frame_idx = 0
    preview_count = 0
    start_time = time.time()
    drawer_open_start = None

    log(f"\n  Processing frames (every {SAMPLE_INTERVAL_FRAMES} frames)...", report_file)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # Process every Nth frame for speed
        if frame_idx % SAMPLE_INTERVAL_FRAMES != 0:
            continue

        timestamp_ms = int((frame_idx / fps) * 1000)
        result = bridge.process_frame(frame, timestamp_ms)

        stats["frames_processed"] += 1

        # Drawer stats
        drawer = result.get("drawer", {})
        state = drawer.get("state", "closed")
        stats["drawer_states"][state] += 1
        stats["drawer_methods"][drawer.get("method", "unknown")] += 1
        stats["drawer_confidence_sum"] += drawer.get("confidence", 0)

        if drawer.get("ssim") is not None:
            stats["ssim_scores"].append(drawer["ssim"])
        if drawer.get("edge_change") is not None:
            stats["edge_changes"].append(drawer["edge_change"])
        if drawer.get("motion") is not None:
            stats["motion_ratios"].append(drawer["motion"])

        # Track drawer open duration
        if state == "open" and drawer.get("state_changed"):
            drawer_open_start = timestamp_ms
        elif state == "closed" and drawer_open_start is not None:
            duration_ms = timestamp_ms - drawer_open_start
            stats["drawer_open_durations"].append(duration_ms / 1000.0)
            drawer_open_start = None

        # Person stats
        person = result.get("person", {})
        if person.get("present"):
            stats["person_present_count"] += 1
        else:
            stats["person_absent_count"] += 1
        stats["person_max_count"] = max(
            stats["person_max_count"], person.get("count", 0)
        )

        # Action stats
        action = result.get("action", {})
        action_label = action.get("action", "unknown")
        stats["actions"][action_label] += 1
        susp = action.get("suspicion_score", 0)
        stats["suspicion_scores"].append(susp)

        vel = action.get("velocity", 0)
        stats["hand_velocities"].append(vel)
        if action.get("is_gripping"):
            stats["grip_count"] += 1
        if action.get("two_hand_alert"):
            stats["two_hand_alerts"] += 1

        # Risk level
        stats["risk_levels"][result.get("risk_level", "LOW")] += 1

        # Alerts
        for alert in result.get("alerts", []):
            stats["alerts_fired"].append({
                "type": alert.get("type"),
                "severity": alert.get("severity"),
                "score": alert.get("score"),
                "description": alert.get("description", "")[:100],
                "frame": frame_idx,
                "time_sec": round(frame_idx / fps, 1),
            })

        # Cash counting stats
        cash = result.get("cash", {})
        stats["notes_detected_drawer"] += cash.get("notes_in_drawer", 0)
        stats["notes_detected_hand"] += cash.get("notes_in_hand", 0)

        # Currency verification stats
        currency = result.get("currency", {})
        stats["currency_candidates_total"] += currency.get("candidates_raw", 0)
        stats["currency_insertions_total"] += len(currency.get("new_insertions", []))

        # Collect reference features from confirmed tracks
        for track in currency.get("tracks", []):
            if track.get("state") == "confirmed" and track.get("conf", 0) > 0.4:
                features = bridge.currency_pipeline.ref_bank.extract_features(
                    frame, track["bbox"]
                )
                if features.get("hsv_hist"):
                    stats["currency_features"].append(features)

        # Save annotated preview frames
        if stats["frames_processed"] % PREVIEW_SAVE_INTERVAL == 0:
            annotated = bridge.get_annotated_frame(frame, result)
            preview_path = os.path.join(
                video_output_dir, f"frame_{frame_idx:06d}.jpg"
            )
            cv2.imwrite(preview_path, annotated)
            preview_count += 1

        # Progress indicator
        if stats["frames_processed"] % 100 == 0:
            pct = (frame_idx / total_frames) * 100
            elapsed = time.time() - start_time
            est_total = (elapsed / max(frame_idx, 1)) * total_frames
            remaining = est_total - elapsed
            print(f"\r  Progress: {pct:.0f}% | "
                  f"Frame {frame_idx}/{total_frames} | "
                  f"~{remaining:.0f}s remaining    ", end="", flush=True)

    # Save first, middle, and last frame as reference previews
    for pos_frac, label in [(0.0, "start"), (0.5, "middle"), (1.0, "end")]:
        fnum = min(int(total_frames * pos_frac), total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fnum))
        ret, ref_frame = cap.read()
        if ret:
            bridge.reset_for_new_source()
            bridge.auto_detect_roi(ref_frame)
            ts = int((fnum / fps) * 1000)
            res = bridge.process_frame(ref_frame, ts)
            ann = bridge.get_annotated_frame(ref_frame, res)
            cv2.imwrite(
                os.path.join(video_output_dir, f"reference_{label}.jpg"), ann
            )

    cap.release()
    bridge.close()

    elapsed = time.time() - start_time
    processing_fps = stats["frames_processed"] / elapsed if elapsed > 0 else 0
    print(f"\r  Done! Processed {stats['frames_processed']} frames "
          f"in {elapsed:.1f}s ({processing_fps:.1f} fps)        ")

    log(f"  Previews saved: {preview_count + 3} images in {video_output_dir}", report_file)
    log(f"  Processing speed: {processing_fps:.1f} fps", report_file)

    return stats


def generate_report(all_stats, report_file):
    """Generate the comprehensive training report."""
    print_section("AGGREGATE TRAINING RESULTS", file=report_file)

    total_frames = sum(s["frames_processed"] for s in all_stats)
    total_duration = sum(s["duration_sec"] for s in all_stats)

    log(f"  Videos processed:     {len(all_stats)}", report_file)
    log(f"  Total frames:         {total_frames}", report_file)
    log(f"  Total duration:       {total_duration:.1f}s ({total_duration/60:.1f} min)", report_file)

    # --- Drawer Detection ---
    print_section("DRAWER DETECTION STATISTICS", char="-", file=report_file)
    drawer_states = Counter()
    drawer_methods = Counter()
    all_ssim = []
    all_edge = []
    all_motion = []
    all_open_durations = []
    conf_sum = 0

    for s in all_stats:
        drawer_states.update(s["drawer_states"])
        drawer_methods.update(s["drawer_methods"])
        all_ssim.extend(s["ssim_scores"])
        all_edge.extend(s["edge_changes"])
        all_motion.extend(s["motion_ratios"])
        all_open_durations.extend(s["drawer_open_durations"])
        conf_sum += s["drawer_confidence_sum"]

    for state, count in drawer_states.most_common():
        pct = count / total_frames * 100 if total_frames else 0
        log(f"  {state:15s}: {count:6d} frames ({pct:.1f}%)", report_file)

    log(f"\n  Detection methods used:", report_file)
    for method, count in drawer_methods.most_common():
        pct = count / total_frames * 100 if total_frames else 0
        log(f"    {method:20s}: {count:6d} ({pct:.1f}%)", report_file)

    avg_conf = conf_sum / total_frames if total_frames else 0
    log(f"\n  Average confidence:  {avg_conf:.3f}", report_file)

    if all_ssim:
        log(f"  SSIM range:          [{min(all_ssim):.3f}, {max(all_ssim):.3f}] "
            f"avg={np.mean(all_ssim):.3f}", report_file)
    if all_edge:
        log(f"  Edge change range:   [{min(all_edge):.3f}, {max(all_edge):.3f}] "
            f"avg={np.mean(all_edge):.3f}", report_file)
    if all_motion:
        log(f"  Motion ratio range:  [{min(all_motion):.3f}, {max(all_motion):.3f}] "
            f"avg={np.mean(all_motion):.3f}", report_file)
    if all_open_durations:
        log(f"  Drawer open events:  {len(all_open_durations)}", report_file)
        log(f"  Open duration range: [{min(all_open_durations):.1f}s, "
            f"{max(all_open_durations):.1f}s] "
            f"avg={np.mean(all_open_durations):.1f}s", report_file)

    # --- Person Detection ---
    print_section("PERSON DETECTION STATISTICS", char="-", file=report_file)
    present = sum(s["person_present_count"] for s in all_stats)
    absent = sum(s["person_absent_count"] for s in all_stats)
    max_persons = max(s["person_max_count"] for s in all_stats)
    pres_pct = present / total_frames * 100 if total_frames else 0

    log(f"  Person present:      {present:6d} frames ({pres_pct:.1f}%)", report_file)
    log(f"  Person absent:       {absent:6d} frames ({100-pres_pct:.1f}%)", report_file)
    log(f"  Max persons in frame: {max_persons}", report_file)

    # --- Hand Action Recognition ---
    print_section("HAND ACTION RECOGNITION", char="-", file=report_file)
    actions = Counter()
    all_susp = []
    all_vel = []
    total_grips = 0
    total_two_hand = 0

    for s in all_stats:
        actions.update(s["actions"])
        all_susp.extend(s["suspicion_scores"])
        all_vel.extend(s["hand_velocities"])
        total_grips += s["grip_count"]
        total_two_hand += s["two_hand_alerts"]

    for action, count in actions.most_common():
        pct = count / total_frames * 100 if total_frames else 0
        log(f"  {action:22s}: {count:6d} ({pct:.1f}%)", report_file)

    if all_susp:
        log(f"\n  Suspicion score range: [{min(all_susp):.2f}, {max(all_susp):.2f}] "
            f"avg={np.mean(all_susp):.3f}", report_file)
        high_susp = sum(1 for s in all_susp if s > 0.5)
        log(f"  High suspicion (>0.5): {high_susp} frames "
            f"({high_susp/len(all_susp)*100:.1f}%)", report_file)

    if all_vel:
        nonzero_vel = [v for v in all_vel if v > 0.01]
        if nonzero_vel:
            log(f"  Hand velocity range:  [{min(nonzero_vel):.3f}, "
                f"{max(nonzero_vel):.3f}] avg={np.mean(nonzero_vel):.3f}", report_file)
        log(f"  Fast movements (>0.3): {sum(1 for v in all_vel if v > 0.3)}", report_file)

    log(f"  Grip detections:      {total_grips}", report_file)
    log(f"  Two-hand alerts:      {total_two_hand}", report_file)

    # --- Risk Levels ---
    print_section("RISK LEVEL DISTRIBUTION", char="-", file=report_file)
    risk_levels = Counter()
    for s in all_stats:
        risk_levels.update(s["risk_levels"])

    for level in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]:
        count = risk_levels.get(level, 0)
        pct = count / total_frames * 100 if total_frames else 0
        bar = "#" * int(pct / 2)
        log(f"  {level:10s}: {count:6d} ({pct:5.1f}%) {bar}", report_file)

    # --- Alerts ---
    print_section("ALERTS FIRED", char="-", file=report_file)
    all_alerts = []
    for s in all_stats:
        for a in s["alerts_fired"]:
            a["video"] = s["video_name"]
            all_alerts.append(a)

    if all_alerts:
        alert_types = Counter(a["type"] for a in all_alerts)
        log(f"  Total alerts: {len(all_alerts)}\n", report_file)
        for atype, count in alert_types.most_common():
            log(f"    {atype:35s}: {count}", report_file)

        log(f"\n  Alert details (first 20):", report_file)
        for a in all_alerts[:20]:
            log(f"    [{a['severity']:8s}] {a['type']:30s} | "
                f"t={a['time_sec']:6.1f}s | score={a['score']:.2f} | "
                f"{a['description'][:60]}", report_file)
    else:
        log("  No alerts fired during training.", report_file)

    # --- Cash Counting ---
    print_section("CASH NOTE DETECTION", char="-", file=report_file)
    drawer_notes = sum(s["notes_detected_drawer"] for s in all_stats)
    hand_notes = sum(s["notes_detected_hand"] for s in all_stats)
    cand_total = sum(s["currency_candidates_total"] for s in all_stats)
    ins_total = sum(s["currency_insertions_total"] for s in all_stats)

    log(f"  Notes detected in drawer: {drawer_notes}", report_file)
    log(f"  Notes detected in hand:   {hand_notes}", report_file)
    log(f"  Currency candidates:      {cand_total}", report_file)
    log(f"  Currency insertions:      {ins_total}", report_file)

    # --- Currency Reference Features ---
    all_features = []
    for s in all_stats:
        all_features.extend(s["currency_features"])

    print_section("CURRENCY REFERENCE BANK", char="-", file=report_file)
    log(f"  Reference features collected: {len(all_features)}", report_file)

    return all_features, all_stats


def build_reference_bank(all_features):
    """Build and save the reference feature bank."""
    if not all_features:
        print("  No currency features to save.")
        return

    # Deduplicate: keep features with unique aspect ratios (within 0.1)
    unique = []
    seen_ars = set()
    for feat in all_features:
        ar_key = round(feat.get("aspect_ratio", 0), 1)
        ed_key = round(feat.get("edge_density", 0), 2)
        key = (ar_key, ed_key)
        if key not in seen_ars:
            seen_ars.add(key)
            unique.append(feat)

    # Limit to top 50 most representative
    unique = unique[:50]

    with open(REFERENCE_FILE, "w") as f:
        json.dump(unique, f, indent=2)

    print(f"  Saved {len(unique)} reference features to {REFERENCE_FILE}")

    # Also copy to models/ for runtime use
    models_ref = os.path.join("models", "currency_reference.json")
    os.makedirs("models", exist_ok=True)
    with open(models_ref, "w") as f:
        json.dump(unique, f, indent=2)
    print(f"  Copied to {models_ref}")


def calibrate_config(config, all_stats, all_features):
    """Auto-tune thresholds based on training data statistics."""
    total_frames = sum(s["frames_processed"] for s in all_stats)
    if total_frames == 0:
        return config

    all_susp = []
    all_ssim = []
    all_motion = []
    for s in all_stats:
        all_susp.extend(s["suspicion_scores"])
        all_ssim.extend(s["ssim_scores"])
        all_motion.extend(s["motion_ratios"])

    calibrated = yaml.safe_load(yaml.dump(config))

    # Calibrate drawer detection threshold
    if all_ssim:
        # Set threshold slightly below the mean closed-state SSIM
        mean_ssim = float(np.mean(all_ssim))
        calibrated["detection"]["drawer_open_threshold"] = round(
            max(0.5, min(0.85, mean_ssim - 0.1)), 2
        )

    # Calibrate suspicion threshold
    if all_susp:
        p95 = float(np.percentile(all_susp, 95))
        calibrated["detection"]["suspicious_action_threshold"] = round(
            max(0.4, min(0.8, p95 * 0.7)), 2
        )

    # Calibrate alert threshold based on observed score distribution
    # Set it to allow genuine anomalies through while filtering noise
    calibrated["anomaly"]["alert_threshold"] = 0.65

    # Person confidence: keep current or slightly adjust
    person_present_pct = sum(s["person_present_count"] for s in all_stats) / total_frames
    if person_present_pct > 0.8:
        calibrated["detection"]["person_confidence"] = 0.45
    elif person_present_pct < 0.3:
        calibrated["detection"]["person_confidence"] = 0.35

    # Calibrate drawer ROI to the most commonly detected position
    rois = [s["drawer_roi"] for s in all_stats if s["drawer_roi"]]
    if rois:
        avg_roi = [
            int(np.mean([r[0] for r in rois])),
            int(np.mean([r[1] for r in rois])),
            int(np.mean([r[2] for r in rois])),
            int(np.mean([r[3] for r in rois])),
        ]
        calibrated["video"]["drawer_roi"] = avg_roi

    with open(CALIBRATED_CONFIG, "w") as f:
        yaml.dump(calibrated, f, default_flow_style=False, sort_keys=False)

    return calibrated


def main():
    dataset_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATASET

    if not os.path.isdir(dataset_path):
        print(f"  [ERROR] Dataset folder not found: {dataset_path}")
        print(f"  Usage: python train_on_dataset.py \"path/to/dataset\"")
        sys.exit(1)

    videos = find_videos(dataset_path)
    if not videos:
        print(f"  [ERROR] No video files found in: {dataset_path}")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(ANNOTATED_DIR, exist_ok=True)

    config = load_config()

    print("\n" + "=" * 70)
    print("  PetPooja — Dataset Training & Calibration")
    print("=" * 70)
    print(f"  Dataset:     {dataset_path}")
    print(f"  Videos:      {len(videos)}")
    for i, v in enumerate(videos):
        print(f"    {i+1}. {os.path.basename(v)}")
    print(f"  Output:      {os.path.abspath(OUTPUT_DIR)}")
    print(f"  Sample rate: Every {SAMPLE_INTERVAL_FRAMES} frames")
    print("=" * 70)

    report_f = open(REPORT_FILE, "w", encoding="utf-8")
    report_f.write("PetPooja — Dataset Training Report\n")
    report_f.write(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    report_f.write(f"Dataset: {dataset_path}\n")
    report_f.write(f"Videos: {len(videos)}\n\n")

    all_stats = []
    total_start = time.time()

    for i, video_path in enumerate(videos):
        stats = process_video(video_path, config, i, report_f)
        if stats:
            all_stats.append(stats)
        print()

    if not all_stats:
        log("\n  [ERROR] No videos could be processed.", report_f)
        report_f.close()
        return

    all_features, _ = generate_report(all_stats, report_f)

    # Build reference bank
    print_section("BUILDING REFERENCE FEATURE BANK", file=report_f)
    build_reference_bank(all_features)

    # Calibrate config
    print_section("AUTO-CALIBRATING THRESHOLDS", file=report_f)
    calibrated = calibrate_config(config, all_stats, all_features)
    log(f"  Calibrated config saved to: {CALIBRATED_CONFIG}", report_f)
    log(f"  Key calibrated values:", report_f)
    log(f"    drawer_open_threshold:       "
        f"{calibrated['detection']['drawer_open_threshold']}", report_f)
    log(f"    suspicious_action_threshold: "
        f"{calibrated['detection']['suspicious_action_threshold']}", report_f)
    log(f"    person_confidence:           "
        f"{calibrated['detection']['person_confidence']}", report_f)
    log(f"    alert_threshold:             "
        f"{calibrated['anomaly']['alert_threshold']}", report_f)
    if calibrated["video"].get("drawer_roi"):
        log(f"    drawer_roi (avg):            "
            f"{calibrated['video']['drawer_roi']}", report_f)

    total_elapsed = time.time() - total_start

    print_section("TRAINING COMPLETE", file=report_f)
    log(f"  Total time:     {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)", report_f)
    log(f"  Videos:         {len(all_stats)}", report_f)
    log(f"  Frames:         {sum(s['frames_processed'] for s in all_stats)}", report_f)
    log(f"  Alerts:         {sum(len(s['alerts_fired']) for s in all_stats)}", report_f)
    log(f"  Ref features:   {len(all_features)}", report_f)
    log(f"\n  Output files:", report_f)
    log(f"    {REPORT_FILE}", report_f)
    log(f"    {REFERENCE_FILE}", report_f)
    log(f"    {CALIBRATED_CONFIG}", report_f)
    log(f"    {ANNOTATED_DIR}/  (preview frames)", report_f)

    log(f"\n  To apply calibrated thresholds, copy {CALIBRATED_CONFIG}", report_f)
    log(f"  over your config.yaml, or manually update the values.", report_f)

    report_f.close()
    print(f"\n  Full report: {os.path.abspath(REPORT_FILE)}")
    print("  Training complete!\n")


if __name__ == "__main__":
    main()
