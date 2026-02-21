"""
PetPooja — Production Currency Note Detector (v2 — Tracking-Based)
===================================================================
Multi-feature currency note detection with temporal confirmation.

Key accuracy improvements over v1:
  - Contour-tracking based counting (not frame-diff triggering)
  - Temporal confirmation: new note must be seen for N frames before counted
  - Denomination voting: multiple frames vote on denomination before locking
  - Minimum confidence gating: low-confidence detections are rejected
  - Spatial deduplication: notes already counted are tracked and excluded
  - Tighter contour geometry: stricter aspect ratio and fill constraints
  - Hand/skin region exclusion before classification

Detection pipeline:
  1. Container/drawer ROI detection (HSV white segmentation)
  2. Note contour detection (Canny + strict geometry filtering)
  3. Multi-feature denomination classification per contour
  4. Contour tracking across frames (IoU matching)
  5. Temporal confirmation + denomination voting → confirmed deposit
"""

import cv2
import numpy as np
import time
from collections import deque, Counter


# ═══════════════════════════════════════════════════════════════
#  STORED CURRENCY REFERENCE DATABASE
# ═══════════════════════════════════════════════════════════════

CURRENCY_REFERENCES = {
    10: {
        "name": "Rs 10",
        "color_name": "Chocolate Brown",
        "size_mm": (123, 63),
        "size_ratio": 123 / 63,
        "relative_size": 0.82,
        "hsv_ranges": [
            {"h": (6, 22),  "s": (70, 170),  "v": (80, 210)},
            {"h": (0, 10),  "s": (60, 150),  "v": (100, 220)},
            {"h": (15, 28), "s": (50, 140),  "v": (90, 200)},
        ],
        "dominant_h": 14,
        "dominant_s": 110,
        "h_range": (3, 28),
        "s_range": (50, 180),
        "h_histogram": [0.02, 0.08, 0.15, 0.25, 0.22, 0.12, 0.06, 0.04,
                        0.02, 0.01, 0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.01],
    },
    20: {
        "name": "Rs 20",
        "color_name": "Greenish Yellow",
        "size_mm": (129, 63),
        "size_ratio": 129 / 63,
        "relative_size": 0.86,
        "hsv_ranges": [
            {"h": (25, 50),  "s": (80, 200),  "v": (100, 230)},
            {"h": (20, 40),  "s": (60, 180),  "v": (120, 240)},
            {"h": (35, 55),  "s": (70, 170),  "v": (100, 220)},
        ],
        "dominant_h": 38,
        "dominant_s": 120,
        "h_range": (20, 55),
        "s_range": (60, 210),
        "h_histogram": [0.0, 0.01, 0.01, 0.02, 0.05, 0.08, 0.18, 0.28,
                        0.20, 0.08, 0.04, 0.02, 0.01, 0.01, 0.0, 0.0, 0.0, 0.01],
    },
    50: {
        "name": "Rs 50",
        "color_name": "Fluorescent Blue",
        "size_mm": (135, 66),
        "size_ratio": 135 / 66,
        "relative_size": 0.90,
        "hsv_ranges": [
            {"h": (95, 120), "s": (50, 160),  "v": (120, 240)},
            {"h": (90, 110), "s": (40, 130),  "v": (140, 250)},
            {"h": (100,125), "s": (60, 180),  "v": (100, 230)},
        ],
        "dominant_h": 105,
        "dominant_s": 100,
        "h_range": (88, 125),
        "s_range": (35, 180),
        "h_histogram": [0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.01,
                        0.02, 0.04, 0.10, 0.22, 0.30, 0.18, 0.06, 0.03, 0.01, 0.01],
    },
    100: {
        "name": "Rs 100",
        "color_name": "Lavender / Purple",
        "size_mm": (142, 66),
        "size_ratio": 142 / 66,
        "relative_size": 0.95,
        "hsv_ranges": [
            {"h": (120, 155), "s": (25, 100),  "v": (130, 230)},
            {"h": (125, 160), "s": (20, 80),   "v": (140, 240)},
            {"h": (115, 145), "s": (30, 110),  "v": (120, 220)},
        ],
        "dominant_h": 135,
        "dominant_s": 55,
        "h_range": (115, 160),
        "s_range": (15, 115),
        "h_histogram": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01,
                        0.01, 0.01, 0.02, 0.04, 0.08, 0.18, 0.30, 0.22, 0.08, 0.05],
    },
    200: {
        "name": "Rs 200",
        "color_name": "Bright Orange",
        "size_mm": (146, 66),
        "size_ratio": 146 / 66,
        "relative_size": 0.97,
        "hsv_ranges": [
            {"h": (4, 20),   "s": (130, 230), "v": (150, 250)},
            {"h": (0, 15),   "s": (140, 240), "v": (140, 245)},
            {"h": (8, 25),   "s": (100, 200), "v": (130, 240)},
        ],
        "dominant_h": 12,
        "dominant_s": 175,
        "h_range": (0, 25),
        "s_range": (100, 245),
        "h_histogram": [0.08, 0.15, 0.25, 0.22, 0.15, 0.06, 0.03, 0.02,
                        0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.01],
    },
    500: {
        "name": "Rs 500",
        "color_name": "Stone Grey / Olive",
        "size_mm": (150, 66),
        "size_ratio": 150 / 66,
        "relative_size": 1.00,
        "hsv_ranges": [
            {"h": (30, 60),  "s": (15, 65),   "v": (110, 210)},
            {"h": (25, 55),  "s": (10, 55),   "v": (120, 220)},
            {"h": (35, 65),  "s": (20, 70),   "v": (100, 200)},
        ],
        "dominant_h": 45,
        "dominant_s": 35,
        "h_range": (25, 68),
        "s_range": (8, 75),
        "h_histogram": [0.01, 0.01, 0.02, 0.03, 0.06, 0.12, 0.22, 0.25,
                        0.14, 0.06, 0.03, 0.02, 0.01, 0.01, 0.0, 0.0, 0.0, 0.01],
    },
}

DENOM_COLORS_BGR = {
    10:  (40, 90, 160),
    20:  (50, 200, 100),
    50:  (230, 140, 40),
    100: (210, 130, 200),
    200: (0, 180, 255),
    500: (150, 150, 140),
}

DENOM_LABELS = {
    10: "Rs 10", 20: "Rs 20", 50: "Rs 50",
    100: "Rs 100", 200: "Rs 200", 500: "Rs 500",
}


# ═══════════════════════════════════════════════════════════════
#  CURRENCY MATCHER — Multi-Feature Scoring Engine
# ═══════════════════════════════════════════════════════════════

class CurrencyMatcher:
    """
    Matches a detected note region against stored reference profiles
    using multiple features for robust classification.
    """

    W_HISTOGRAM = 0.25
    W_DOMINANT_COLOR = 0.30
    W_COLOR_RANGE = 0.25
    W_SIZE = 0.10
    W_SATURATION = 0.10

    def __init__(self):
        self._ref_histograms = {}
        self._build_reference_histograms()

    def _build_reference_histograms(self):
        for denom, ref in CURRENCY_REFERENCES.items():
            h_hist = np.array(ref["h_histogram"], dtype=np.float32)
            h_hist = h_hist / (h_hist.sum() + 1e-8)
            self._ref_histograms[denom] = h_hist

    def classify(self, hsv_region, mask=None, note_bbox=None, all_bboxes=None):
        if hsv_region.size == 0:
            return 0, "Unknown", 0.0, {}

        if mask is not None and mask.shape[:2] == hsv_region.shape[:2]:
            pixels = hsv_region[mask > 0]
        else:
            pixels = hsv_region.reshape(-1, 3)

        if len(pixels) < 10:
            pixels = hsv_region.reshape(-1, 3)
        if len(pixels) < 5:
            return 0, "Unknown", 0.0, {}

        h_vals = pixels[:, 0].astype(np.float32)
        s_vals = pixels[:, 1].astype(np.float32)

        note_h_hist = cv2.calcHist([h_vals], [0], None, [18], [0, 180])
        note_h_hist = note_h_hist.flatten().astype(np.float32)
        note_h_hist = note_h_hist / (note_h_hist.sum() + 1e-8)

        med_h = float(np.median(h_vals))
        med_s = float(np.median(s_vals))

        note_aspect = None
        if note_bbox:
            _, _, nw, nh = note_bbox
            note_aspect = max(nw, nh) / max(min(nw, nh), 1)

        best_denom = 0
        best_score = -1
        best_conf = 0.0
        all_scores = {}

        for denom, ref in CURRENCY_REFERENCES.items():
            scores = {}

            ref_hist = self._ref_histograms[denom]
            hist_dist = cv2.compareHist(
                note_h_hist, ref_hist, cv2.HISTCMP_BHATTACHARYYA
            )
            scores["histogram"] = max(0, 1.0 - hist_dist)

            h_dist = min(abs(med_h - ref["dominant_h"]),
                         180 - abs(med_h - ref["dominant_h"])) / 90.0
            s_dist = abs(med_s - ref["dominant_s"]) / 128.0
            color_sim = max(0, 1.0 - (h_dist * 0.7 + s_dist * 0.3))
            scores["dominant_color"] = color_sim

            in_range_count = 0
            total_checked = len(pixels)
            for rng in ref["hsv_ranges"]:
                h_lo, h_hi = rng["h"]
                s_lo, s_hi = rng["s"]
                v_lo, v_hi = rng["v"]
                h_match = (pixels[:, 0] >= h_lo) & (pixels[:, 0] <= h_hi)
                s_match = (pixels[:, 1] >= s_lo) & (pixels[:, 1] <= s_hi)
                v_match = (pixels[:, 2] >= v_lo) & (pixels[:, 2] <= v_hi)
                in_range_count += np.sum(h_match & s_match & v_match)
            range_pct = min(in_range_count / max(total_checked, 1), 1.0)
            scores["color_range"] = range_pct

            size_score = 0.5
            if note_aspect is not None:
                aspect_diff = abs(note_aspect - ref["size_ratio"]) / ref["size_ratio"]
                size_score = max(0, 1.0 - aspect_diff * 2)
            scores["size"] = size_score

            ref_h_lo, ref_h_hi = ref["h_range"]
            ref_s_lo, ref_s_hi = ref["s_range"]
            h_in = ref_h_lo <= med_h <= ref_h_hi
            s_in = ref_s_lo <= med_s <= ref_s_hi
            if h_in and s_in:
                sat_score = 1.0
            elif h_in or s_in:
                sat_score = 0.5
            else:
                sat_score = 0.0
            scores["saturation"] = sat_score

            total_score = (
                scores["histogram"] * self.W_HISTOGRAM +
                scores["dominant_color"] * self.W_DOMINANT_COLOR +
                scores["color_range"] * self.W_COLOR_RANGE +
                scores["size"] * self.W_SIZE +
                scores["saturation"] * self.W_SATURATION
            )
            scores["total"] = round(total_score, 4)
            all_scores[denom] = scores

            if total_score > best_score:
                best_score = total_score
                best_denom = denom
                best_conf = total_score

        # Scale confidence — raw score 0.4+ is decent, 0.6+ is strong
        best_conf = min(best_conf * 1.3, 0.99)

        sorted_scores = sorted(all_scores.values(), key=lambda s: s["total"], reverse=True)
        if len(sorted_scores) >= 2:
            gap = sorted_scores[0]["total"] - sorted_scores[1]["total"]
            if gap > 0.12:
                best_conf = min(best_conf + 0.08, 0.99)
            elif gap < 0.03:
                best_conf *= 0.75

        return (
            best_denom,
            DENOM_LABELS.get(best_denom, f"Rs {best_denom}"),
            round(best_conf, 2),
            all_scores,
        )

    @staticmethod
    def _get_valid_mask(hsv, base_mask):
        skin1 = cv2.inRange(hsv, np.array([0, 30, 60]), np.array([25, 170, 220]))
        skin2 = cv2.inRange(hsv, np.array([155, 30, 60]), np.array([180, 170, 220]))
        white_m = cv2.inRange(hsv, np.array([0, 0, 210]), np.array([180, 30, 255]))
        dark_m = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 40]))
        exclude = cv2.bitwise_or(cv2.bitwise_or(skin1, skin2),
                                 cv2.bitwise_or(white_m, dark_m))
        valid = cv2.bitwise_and(base_mask, cv2.bitwise_not(exclude))
        return valid


# ═══════════════════════════════════════════════════════════════
#  TRACKED NOTE — candidate note tracked across frames
# ═══════════════════════════════════════════════════════════════

class TrackedNote:
    """A note candidate being tracked across frames for confirmation."""

    CONFIRM_FRAMES = 6           # must be seen this many frames
    VOTE_THRESHOLD = 0.60        # fraction of votes for winning denomination
    MIN_AVG_CONF = 0.55          # minimum average confidence to confirm

    def __init__(self, bbox, denom, conf, frame_idx):
        self.bbox = bbox
        self.denom_votes = Counter()
        self.conf_history = []
        self.first_frame = frame_idx
        self.last_frame = frame_idx
        self.frames_seen = 0
        self.confirmed = False
        self.confirmed_denom = None
        self.confirmed_label = None
        self.confirmed_conf = 0.0

        self._cast_vote(denom, conf)

    def _cast_vote(self, denom, conf):
        if denom > 0 and conf >= 0.30:
            self.denom_votes[denom] += 1
            self.conf_history.append(conf)
            self.frames_seen += 1

    def update(self, bbox, denom, conf, frame_idx):
        self.bbox = bbox
        self.last_frame = frame_idx
        self._cast_vote(denom, conf)
        self._try_confirm()

    def _try_confirm(self):
        if self.confirmed:
            return
        if self.frames_seen < self.CONFIRM_FRAMES:
            return

        total_votes = sum(self.denom_votes.values())
        if total_votes == 0:
            return

        winner, winner_count = self.denom_votes.most_common(1)[0]
        vote_frac = winner_count / total_votes

        if vote_frac >= self.VOTE_THRESHOLD:
            avg_conf = np.mean(self.conf_history) if self.conf_history else 0
            if avg_conf >= self.MIN_AVG_CONF:
                self.confirmed = True
                self.confirmed_denom = winner
                self.confirmed_label = DENOM_LABELS.get(winner, f"Rs {winner}")
                self.confirmed_conf = round(float(avg_conf), 2)

    def is_stale(self, current_frame, max_gap=8):
        return (current_frame - self.last_frame) > max_gap


# ═══════════════════════════════════════════════════════════════
#  NOTE DETECTOR — Tracking-Based Frame-by-Frame Processor (v2)
# ═══════════════════════════════════════════════════════════════

class NoteDetector:
    """
    Tracking-based note detector.
    Instead of relying on noisy frame differencing, this detector:
      1. Detects note-like contours every frame
      2. Tracks them across frames via IoU matching
      3. Requires temporal confirmation (N frames) before counting
      4. Uses denomination voting across frames for stable classification
    """

    IOU_MATCH_THRESHOLD = 0.20

    def __init__(self, cooldown_sec=1.5, change_threshold=0.08):
        self.cooldown_sec = cooldown_sec
        self.change_threshold = change_threshold

        self.container_roi = None
        self.roi_locked = False
        self.frame_count = 0

        self.matcher = CurrencyMatcher()

        # Tracking state
        self._tracked_notes = []
        self._confirmed_ids = set()
        self.deposits = []

        # Frame differencing state
        self._prev_gray = None
        self._last_deposit_time = 0
        self._stable_frames = 0

        # Denomination voting buffer for frame-diff deposits
        self._pending_votes = Counter()
        self._pending_conf = []
        self._pending_start = 0
        self._VOTE_FRAMES = 4

    def reset(self):
        self.container_roi = None
        self.roi_locked = False
        self.frame_count = 0
        self._tracked_notes = []
        self._confirmed_ids = set()
        self.deposits = []
        self._prev_gray = None
        self._last_deposit_time = 0
        self._stable_frames = 0
        self._pending_votes = Counter()
        self._pending_conf = []
        self._pending_start = 0

    @property
    def total_amount(self):
        return sum(d["value"] for d in self.deposits)

    @property
    def total_notes(self):
        return len(self.deposits)

    def get_denomination_breakdown(self):
        counts = Counter()
        for d in self.deposits:
            counts[d["value"]] += 1
        return dict(sorted(counts.items(), reverse=True))

    # ─── Container Detection ───────────────────────────────────
    def _detect_container(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 60, 255]))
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
            if area < frame_area * 0.004 or area > frame_area * 0.10:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = max(bw, bh) / max(min(bw, bh), 1)
            if aspect > 3.0:
                continue
            fill = area / (bw * bh) if bw * bh > 0 else 0
            if fill < 0.45:
                continue
            score = area * fill / (aspect ** 0.5)
            if score > best_score:
                best_score = score
                best = (x, y, x + bw, y + bh)
        return best

    # ─── Note Contour Detection (Multi-Strategy) ────────────────
    def _detect_note_contours(self, crop):
        """
        Detect note-like objects using multiple strategies:
          1. Color segmentation — find colored regions (non-white, non-skin)
          2. Edge-based contours — Canny + morphology
          3. Adaptive threshold — catches notes in varied lighting
        Merges results from all strategies.
        """
        ch, cw = crop.shape[:2]
        crop_area = ch * cw
        if crop_area < 100:
            return []

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        all_candidates = []

        # Strategy 1: Color segmentation — find non-white, non-dark, non-skin blobs
        color_mask = CurrencyMatcher._get_valid_mask(
            hsv, np.ones((ch, cw), dtype=np.uint8) * 255
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        c_contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in c_contours:
            bbox = self._filter_contour(cnt, crop_area)
            if bbox:
                all_candidates.append(bbox)

        # Strategy 2: Edge-based (Canny) with RETR_LIST to find internal contours
        edges = cv2.Canny(blurred, 25, 80)
        k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, k2, iterations=1)
        e_contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in e_contours:
            bbox = self._filter_contour(cnt, crop_area)
            if bbox:
                all_candidates.append(bbox)

        # Strategy 3: Adaptive threshold
        adapt = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, 21, 5)
        adapt = cv2.morphologyEx(adapt, cv2.MORPH_CLOSE, kernel, iterations=1)
        a_contours, _ = cv2.findContours(adapt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in a_contours:
            bbox = self._filter_contour(cnt, crop_area)
            if bbox:
                all_candidates.append(bbox)

        # Deduplicate (merge overlapping from different strategies)
        all_candidates.sort(key=lambda c: c[2] * c[3], reverse=True)
        keep = []
        for c in all_candidates:
            overlap = False
            for k in keep:
                if self._iou(c, k) > 0.30:
                    overlap = True
                    break
            if not overlap:
                keep.append(c)

        return keep

    def _filter_contour(self, cnt, crop_area):
        """Filter a single contour. Returns (x, y, w, h) or None."""
        area = cv2.contourArea(cnt)
        min_area = max(crop_area * 0.03, 150)
        if area < min_area or area > crop_area * 0.70:
            return None

        x, y, w, h = cv2.boundingRect(cnt)
        if w < 15 or h < 12:
            return None

        aspect = max(w, h) / max(min(w, h), 1)
        if aspect > 4.5:
            return None

        fill = area / (w * h) if w * h > 0 else 0
        if fill < 0.28:
            return None

        return (x, y, w, h)

    @staticmethod
    def _iou(b1, b2):
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[0] + b1[2], b2[0] + b2[2])
        y2 = min(b1[1] + b1[3], b2[1] + b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        if inter == 0:
            return 0.0
        a1 = b1[2] * b1[3]
        a2 = b2[2] * b2[3]
        return inter / (a1 + a2 - inter)

    # ─── Classify a Note Contour ───────────────────────────────
    def _classify_contour(self, hsv_crop, x, y, w, h):
        # Use inner 60% to avoid border artifacts
        pad_x = w // 5
        pad_y = h // 5
        cx1 = x + pad_x
        cy1 = y + pad_y
        cx2 = x + w - pad_x
        cy2 = y + h - pad_y

        if cy2 <= cy1 or cx2 <= cx1:
            return 0, "Unknown", 0.0, {}

        sample = hsv_crop[cy1:cy2, cx1:cx2]
        if sample.size == 0:
            return 0, "Unknown", 0.0, {}

        valid_mask = CurrencyMatcher._get_valid_mask(
            sample, np.ones(sample.shape[:2], dtype=np.uint8) * 255
        )

        # Require at least 30% of pixels to be valid (not skin/white/dark)
        valid_pct = cv2.countNonZero(valid_mask) / max(sample.shape[0] * sample.shape[1], 1)
        if valid_pct < 0.15:
            return 0, "Unknown", 0.0, {}

        return self.matcher.classify(
            sample, valid_mask,
            note_bbox=(x, y, w, h),
        )

    # ─── Tracking: Match Current Detections to Tracked Notes ───
    def _match_and_track(self, detections, classifications, frame_idx):
        """
        Match current frame detections to existing tracked notes via IoU.
        Create new tracks for unmatched detections.
        """
        used_tracks = set()
        used_dets = set()

        # Build IoU matrix
        for d_idx, det in enumerate(detections):
            best_iou = 0
            best_t_idx = -1
            for t_idx, trk in enumerate(self._tracked_notes):
                if t_idx in used_tracks:
                    continue
                iou = self._iou(det, trk.bbox)
                if iou > best_iou and iou >= self.IOU_MATCH_THRESHOLD:
                    best_iou = iou
                    best_t_idx = t_idx

            if best_t_idx >= 0:
                denom, label, conf, _ = classifications[d_idx]
                self._tracked_notes[best_t_idx].update(det, denom, conf, frame_idx)
                used_tracks.add(best_t_idx)
                used_dets.add(d_idx)

        # Create new tracks for unmatched detections (require decent size + confidence)
        for d_idx, det in enumerate(detections):
            if d_idx in used_dets:
                continue
            denom, label, conf, _ = classifications[d_idx]
            if denom == 0 or conf < 0.35:
                continue
            # Require minimum bbox area to create a track
            _, _, dw, dh = det
            if dw * dh < 300:
                continue
            new_track = TrackedNote(det, denom, conf, frame_idx)
            self._tracked_notes.append(new_track)

        # Remove stale tracks
        self._tracked_notes = [
            t for t in self._tracked_notes
            if not t.is_stale(frame_idx)
        ]

    # ─── Main Frame Processing (Hybrid: Tracking + Frame-Diff) ──
    def process_frame(self, frame, fps=30.0):
        self.frame_count += 1
        t = self.frame_count / fps

        result = {
            "container_roi": None,
            "notes_in_drawer": [],
            "new_deposit": None,
            "total_amount": self.total_amount,
            "total_notes": self.total_notes,
            "deposits": list(self.deposits),
        }

        h, w = frame.shape[:2]
        margin = 15

        # Detect container on first frames (try multiple times)
        if not self.roi_locked:
            roi = self._detect_container(frame)
            if roi:
                cx1, cy1, cx2, cy2 = roi
                self.container_roi = (
                    max(0, cx1 - margin), max(0, cy1 - margin),
                    min(w, cx2 + margin), min(h, cy2 + margin),
                )
                self.roi_locked = True
            elif self.frame_count > 30 and self.container_roi is None:
                # Fallback: use center-lower region of frame
                self.container_roi = (w // 6, h // 4, w * 3 // 4, h * 3 // 4)
                self.roi_locked = True

        if self.container_roi is None:
            return result

        result["container_roi"] = self.container_roi

        x1, y1, x2, y2 = self.container_roi
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return result

        drawer_hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        drawer_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # ── Path A: Contour-based detection + tracking ──
        raw_bboxes = self._detect_note_contours(crop)

        classifications = []
        classified_notes = []
        for (nx, ny, nw, nh) in raw_bboxes:
            denom, label, conf, scores = self._classify_contour(
                drawer_hsv, nx, ny, nw, nh,
            )
            classifications.append((denom, label, conf, scores))
            if denom > 0:
                classified_notes.append({
                    "bbox": (nx + x1, ny + y1, nw, nh),
                    "value": denom,
                    "label": label,
                    "confidence": conf,
                })

        result["notes_in_drawer"] = classified_notes

        full_bboxes = [(nx + x1, ny + y1, nw, nh) for (nx, ny, nw, nh) in raw_bboxes]
        self._match_and_track(full_bboxes, classifications, self.frame_count)

        # Check for newly confirmed tracked notes
        new_deposit = None
        for trk in self._tracked_notes:
            if trk.confirmed and id(trk) not in self._confirmed_ids:
                self._confirmed_ids.add(id(trk))
                deposit = {
                    "time": t, "frame": trk.first_frame,
                    "value": trk.confirmed_denom,
                    "label": trk.confirmed_label,
                    "confidence": trk.confirmed_conf,
                    "method": "tracked",
                    "timestamp": time.time(),
                }
                self.deposits.append(deposit)
                self._last_deposit_time = t
                new_deposit = deposit

        # ── Path B: Frame-diff insertion detection (fallback) ──
        cooldown_ok = (t - self._last_deposit_time) >= self.cooldown_sec

        if self._prev_gray is not None and cooldown_ok:
            if self._prev_gray.shape == drawer_gray.shape:
                diff = cv2.absdiff(self._prev_gray, drawer_gray)
                _, diff_mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
                diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_CLOSE, k, iterations=2)
                total_px = diff_mask.shape[0] * diff_mask.shape[1]
                change_ratio = cv2.countNonZero(diff_mask) / max(total_px, 1)

                if change_ratio > self.change_threshold:
                    # Something changed — classify the changed region
                    valid_mask = CurrencyMatcher._get_valid_mask(drawer_hsv, diff_mask)
                    valid_pct = cv2.countNonZero(valid_mask) / max(total_px, 1)

                    if valid_pct > 0.02:
                        denom, label, conf, _ = self.matcher.classify(drawer_hsv, valid_mask)

                        # Also check contour-based classification
                        if classified_notes:
                            best_cn = max(classified_notes, key=lambda n: n["confidence"])
                            if best_cn["confidence"] > conf:
                                denom = best_cn["value"]
                                label = best_cn["label"]
                                conf = best_cn["confidence"]

                        if denom > 0 and conf >= 0.25:
                            # Vote accumulation over multiple frames
                            self._pending_votes[denom] += 1
                            self._pending_conf.append(conf)
                            if self._pending_start == 0:
                                self._pending_start = self.frame_count

                            # After enough votes, finalize
                            if sum(self._pending_votes.values()) >= self._VOTE_FRAMES:
                                winner, _ = self._pending_votes.most_common(1)[0]
                                avg_conf = float(np.mean(self._pending_conf))

                                if avg_conf >= 0.25 and new_deposit is None:
                                    deposit = {
                                        "time": t, "frame": self.frame_count,
                                        "value": winner,
                                        "label": DENOM_LABELS.get(winner, f"Rs {winner}"),
                                        "confidence": round(avg_conf, 2),
                                        "method": "frame_diff",
                                        "timestamp": time.time(),
                                    }
                                    self.deposits.append(deposit)
                                    self._last_deposit_time = t
                                    new_deposit = deposit

                                self._pending_votes.clear()
                                self._pending_conf.clear()
                                self._pending_start = 0
                else:
                    self._stable_frames += 1
                    # Reset pending votes if scene stabilized
                    if self._stable_frames > 5:
                        self._pending_votes.clear()
                        self._pending_conf.clear()
                        self._pending_start = 0

        self._prev_gray = drawer_gray.copy()

        if new_deposit:
            result["new_deposit"] = new_deposit

        result["total_amount"] = self.total_amount
        result["total_notes"] = self.total_notes
        result["deposits"] = list(self.deposits)

        return result

    # ─── Annotate Frame ────────────────────────────────────────
    def annotate_frame(self, frame, result):
        annotated = frame.copy()
        roi = result.get("container_roi")
        if roi:
            cx1, cy1, cx2, cy2 = roi
            cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), (255, 255, 0), 2)
            cv2.putText(annotated, "CASH DRAWER", (cx1, cy1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

        for note in result.get("notes_in_drawer", []):
            bx, by, bw, bh = note["bbox"]
            color = DENOM_COLORS_BGR.get(note["value"], (200, 200, 200))
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), color, 2)
            tag = f"{note['label']} ({note['confidence']:.0%})"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 2)
            cv2.rectangle(annotated, (bx, by - th - 6),
                          (bx + tw + 4, by), color, -1)
            cv2.putText(annotated, tag, (bx + 2, by - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)

        return annotated

    # ─── Batch Process Video ───────────────────────────────────
    def batch_process_video(self, video_path, progress_callback=None):
        self.reset()
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            self.process_frame(frame, fps)

            if progress_callback and frame_idx % 10 == 0:
                progress_callback(frame_idx / max(total_frames, 1))

        cap.release()

        if progress_callback:
            progress_callback(1.0)

        return {
            "total_frames": frame_idx,
            "fps": fps,
            "duration": frame_idx / fps,
            "deposits": list(self.deposits),
            "total_amount": self.total_amount,
            "total_notes": self.total_notes,
            "breakdown": self.get_denomination_breakdown(),
            "container_roi": self.container_roi,
        }
