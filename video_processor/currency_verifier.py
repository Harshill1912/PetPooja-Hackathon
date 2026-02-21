"""
Currency Insertion Verification Pipeline
=========================================
Multi-stage pipeline that detects, validates, tracks, and counts
currency note insertions into a cash drawer in real-time.

Pipeline stages:
  1. Candidate Detection   — YOLO single-class or contour fallback
  2. ROI Filtering         — Only drawer opening region
  3. Hand Association      — Must overlap with a detected hand
  4. Geometry Filtering    — Aspect ratio 2.0–3.0, size bounds
  5. Object Tracking       — ByteTrack-lite (IoU-based)
  6. Temporal Consistency  — 3+ consecutive frames per track
  7. Drawer-Entry Logic    — Track crosses INTO drawer interior
  8. Reference Features    — HSV histogram + edge density confidence boost

Events emitted:
  - CURRENCY_INSERTED          : timestamp, confidence, track_id
  - PARTIAL_CASH_DEPOSIT_ALERT : expected, detected, estimated_missing_amount

IMPORTANT:
  - Does NOT classify denominations.
  - All amounts are "estimated", never "exact".
  - Latency target: <100 ms per frame.
"""

import cv2
import numpy as np
import time
import json
import os
from dataclasses import dataclass, field
from collections import deque
from typing import List, Optional, Tuple, Dict
from utils.logger import setup_logger

logger = setup_logger("currency_verifier")

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.warning("ultralytics not installed — using contour fallback.")


# ================================================================== #
#  1. DATA TYPES
# ================================================================== #

@dataclass
class CurrencyCandidate:
    """An unverified currency-like detection from a single frame."""
    bbox: Tuple[int, int, int, int]   # (x1, y1, x2, y2) absolute pixels
    confidence: float                  # detector confidence [0, 1]
    aspect_ratio: float
    area: int
    center: Tuple[int, int]           # (cx, cy)
    frame_idx: int
    features: Dict = field(default_factory=dict)


@dataclass
class TrackedObject:
    """A tracked currency-like object across frames."""
    track_id: int
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    confidence: float
    consecutive_frames: int = 1
    total_frames: int = 1
    frames_since_seen: int = 0
    state: str = "tentative"          # tentative | confirmed | lost
    inserted: bool = False            # True once drawer-entry counted
    features: Dict = field(default_factory=dict)
    ref_confidence: float = 0.0       # reference bank match score
    prev_inside_drawer: bool = False  # was center inside drawer last frame?


@dataclass
class InsertionEvent:
    """Emitted when a validated currency note enters the drawer."""
    track_id: int
    timestamp: float
    confidence: float
    frame_idx: int


# ================================================================== #
#  2. CANDIDATE DETECTION
# ================================================================== #

class CandidateDetector:
    """
    Stage 1: Detect currency_like_object candidates.
    Uses YOLO single-class model if available; else contour fallback.
    All detections are UNVERIFIED — downstream stages validate them.

    Production upgrades:
      - Color histogram pre-filter: reject non-currency-colored objects
      - Edge density / texture filter: currency has fine microprinting
      - Tighter rectangularity and aspect ratio checks
    """

    # Contour-based fallback parameters
    _MIN_AREA = 400
    _MAX_AREA = 80000

    # Indian currency note color ranges in HSV
    # Each tuple: (lower_hsv, upper_hsv, label)
    _NOTE_COLORS = [
        ((35, 50, 50), (85, 255, 255), "green_500_old"),      # Old 500 green
        ((0, 0, 80), (180, 45, 210), "gray_500_new"),         # New 500 grayish
        ((12, 60, 100), (35, 255, 255), "yellow_200"),        # 200 yellow/brown
        ((100, 15, 70), (165, 100, 220), "lavender_100"),     # 100 lavender
        ((155, 30, 80), (180, 180, 255), "pink_2000"),        # 2000 magenta
        ((5, 40, 60), (25, 200, 200), "brown_10_20_50"),      # 10/20/50 brown shades
        ((0, 20, 100), (15, 180, 255), "orange_200_alt"),     # 200 alternate
    ]

    # Minimum edge density for currency notes (microprinting pattern)
    _MIN_EDGE_DENSITY = 0.03  # at least 3% edge pixels
    _MAX_EDGE_DENSITY = 0.45  # not more than 45% (would be text/QR code)

    # Minimum color match ratio
    _MIN_COLOR_MATCH = 0.12   # at least 12% of pixels match a note color

    def __init__(self, model_path: str = None, conf_threshold: float = 0.25):
        self.model = None
        self.conf_threshold = conf_threshold

        if model_path and os.path.exists(model_path) and YOLO_AVAILABLE:
            try:
                self.model = YOLO(model_path)
                logger.info(f"YOLO candidate detector loaded: {model_path}")
            except Exception as e:
                logger.warning(f"Failed to load YOLO model: {e}")

        if self.model is None:
            logger.info("Using contour+color+texture candidate detection (production).")

    def detect(self, frame: np.ndarray, frame_idx: int) -> List[CurrencyCandidate]:
        if self.model is not None:
            return self._detect_yolo(frame, frame_idx)
        return self._detect_contours(frame, frame_idx)

    def _detect_yolo(self, frame, frame_idx) -> List[CurrencyCandidate]:
        results = self.model(frame, verbose=False, conf=self.conf_threshold)
        candidates = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0])
                bw, bh = x2 - x1, y2 - y1
                if bh == 0 or bw == 0:
                    continue
                ar = max(bw, bh) / min(bw, bh)

                # Even for YOLO, apply color + texture validation
                crop = frame[max(0, y1):min(frame.shape[0], y2),
                             max(0, x1):min(frame.shape[1], x2)]
                color_ok, color_name, color_ratio = self._check_currency_color(crop)
                edge_ok, edge_density = self._check_edge_density(crop)

                # Boost or reduce confidence
                if color_ok and edge_ok:
                    conf = min(conf * 1.15, 0.99)  # boost
                elif not color_ok:
                    conf *= 0.5  # penalize

                features = {
                    "color_match": color_name,
                    "color_ratio": round(color_ratio, 3),
                    "edge_density": round(edge_density, 4),
                }

                candidates.append(CurrencyCandidate(
                    bbox=(x1, y1, x2, y2), confidence=conf,
                    aspect_ratio=ar, area=bw * bh,
                    center=((x1 + x2) // 2, (y1 + y2) // 2),
                    frame_idx=frame_idx, features=features,
                ))
        return candidates

    def _detect_contours(self, frame, frame_idx) -> List[CurrencyCandidate]:
        """
        Production fallback: find rectangular contours + color + texture filters.
        Rejects non-note objects (receipts, phone screens, labels, people, fans).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 120)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=1)

        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self._MIN_AREA or area > self._MAX_AREA:
                continue

            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            if len(approx) < 4 or len(approx) > 8:
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw == 0 or bh == 0:
                continue

            ar = max(bw, bh) / min(bw, bh)

            # Rectangularity check
            rect_fill = area / (bw * bh) if (bw * bh) > 0 else 0
            if rect_fill < 0.55:  # stricter than before (was 0.5)
                continue

            # ── UPGRADE: Color histogram filter ──
            crop = frame[max(0, by):min(frame.shape[0], by + bh),
                         max(0, bx):min(frame.shape[1], bx + bw)]
            if crop.size == 0:
                continue

            color_ok, color_name, color_ratio = self._check_currency_color(crop)
            if not color_ok:
                continue  # REJECT: doesn't look like currency

            # ── UPGRADE: Edge density / texture filter ──
            edge_ok, edge_density = self._check_edge_density(crop)
            if not edge_ok:
                continue  # REJECT: wrong texture pattern

            # Confidence: combines rectangularity + color match + texture
            conf = (rect_fill * 0.35 +
                    min(color_ratio * 2.0, 0.35) +
                    min(edge_density * 3.0, 0.30))
            conf = min(conf, 0.95)

            features = {
                "color_match": color_name,
                "color_ratio": round(color_ratio, 3),
                "edge_density": round(edge_density, 4),
                "rect_fill": round(rect_fill, 3),
            }

            candidates.append(CurrencyCandidate(
                bbox=(bx, by, bx + bw, by + bh), confidence=conf,
                aspect_ratio=ar, area=bw * bh,
                center=(bx + bw // 2, by + bh // 2),
                frame_idx=frame_idx, features=features,
            ))

        return candidates

    def _check_currency_color(self, crop: np.ndarray) -> tuple:
        """
        Check if a crop has colors consistent with Indian currency notes.
        Returns: (is_currency_colored, best_match_name, best_match_ratio)
        """
        if crop.size == 0:
            return False, "empty", 0.0

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        total_px = crop.shape[0] * crop.shape[1]
        if total_px == 0:
            return False, "empty", 0.0

        best_ratio = 0.0
        best_name = "unknown"

        for lower, upper, name in self._NOTE_COLORS:
            mask = cv2.inRange(hsv, np.array(lower, dtype=np.uint8),
                               np.array(upper, dtype=np.uint8))
            ratio = cv2.countNonZero(mask) / total_px
            if ratio > best_ratio:
                best_ratio = ratio
                best_name = name

        is_ok = best_ratio >= self._MIN_COLOR_MATCH
        return is_ok, best_name, best_ratio

    def _check_edge_density(self, crop: np.ndarray) -> tuple:
        """
        Check if a crop has edge density consistent with currency notes.
        Currency notes have fine microprinting → moderate edge density.
        Plain surfaces (phone, table) → very low edge density.
        Text/QR codes → very high edge density.
        
        Returns: (is_valid, edge_density)
        """
        if crop.size == 0:
            return False, 0.0

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        edges = cv2.Canny(gray, 50, 150)
        total_px = crop.shape[0] * crop.shape[1]
        density = float(cv2.countNonZero(edges)) / max(total_px, 1)

        is_ok = self._MIN_EDGE_DENSITY <= density <= self._MAX_EDGE_DENSITY
        return is_ok, density


# ================================================================== #
#  3. ROI FILTER
# ================================================================== #

class ROIFilter:
    """
    Stage 2: Only keep candidates whose center is inside the
    drawer-opening region. Ignores counter, POS screen, background.
    """

    def __init__(self, margin: int = 20):
        self.margin = margin  # expand ROI slightly for edge-touching notes

    def filter(self, candidates: List[CurrencyCandidate],
               drawer_roi: List[int]) -> List[CurrencyCandidate]:
        if not drawer_roi:
            return []

        rx1, ry1, rx2, ry2 = drawer_roi
        # Expand by margin
        rx1 -= self.margin
        ry1 -= self.margin
        rx2 += self.margin
        ry2 += self.margin

        accepted = []
        for c in candidates:
            cx, cy = c.center
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                accepted.append(c)
        return accepted


# ================================================================== #
#  4. HAND ASSOCIATION
# ================================================================== #

class HandAssociator:
    """
    Stage 3: A currency-like object is valid ONLY if its bounding box
    overlaps with a detected hand bounding box.

    Uses MediaPipe hand landmarks to compute a hand bounding box,
    then checks IoU (or simple overlap) with each candidate.
    """

    def __init__(self, min_iou: float = 0.02, hand_pad: int = 30):
        self.min_iou = min_iou    # even slight overlap counts
        self.hand_pad = hand_pad  # padding around hand landmarks bbox

    def associate(self, candidates: List[CurrencyCandidate],
                  hand_bboxes: List[Tuple[int, int, int, int]]
                  ) -> List[CurrencyCandidate]:
        """
        Filter candidates: only keep those overlapping with a hand.

        Args:
            candidates: unfiltered candidates
            hand_bboxes: list of (x1, y1, x2, y2) hand bounding boxes
                         computed from MediaPipe landmarks.
        """
        if not hand_bboxes:
            return []  # no hands visible → no valid currency detections

        accepted = []
        for c in candidates:
            for hb in hand_bboxes:
                iou = self._compute_iou(c.bbox, hb)
                if iou >= self.min_iou:
                    accepted.append(c)
                    break  # one hand match is enough
        return accepted

    @staticmethod
    def _compute_iou(boxA, boxB) -> float:
        """Compute Intersection over Union between two (x1,y1,x2,y2) boxes."""
        xa = max(boxA[0], boxB[0])
        ya = max(boxA[1], boxB[1])
        xb = min(boxA[2], boxB[2])
        yb = min(boxA[3], boxB[3])

        inter = max(0, xb - xa) * max(0, yb - ya)
        if inter == 0:
            return 0.0

        areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        union = areaA + areaB - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def landmarks_to_bbox(hand_landmarks, frame_w: int, frame_h: int,
                          pad: int = 30) -> Tuple[int, int, int, int]:
        """
        Convert MediaPipe hand landmarks (21 points, normalized 0-1)
        to an absolute pixel bounding box with padding.
        """
        xs = [lm.x * frame_w for lm in hand_landmarks]
        ys = [lm.y * frame_h for lm in hand_landmarks]
        x1 = max(0, int(min(xs)) - pad)
        y1 = max(0, int(min(ys)) - pad)
        x2 = min(frame_w, int(max(xs)) + pad)
        y2 = min(frame_h, int(max(ys)) + pad)
        return (x1, y1, x2, y2)


# ================================================================== #
#  5. GEOMETRY FILTER
# ================================================================== #

class GeometryFilter:
    """
    Stage 4: Accept objects with aspect ratio between 2.0 and 3.0
    and reject objects too small or too large vs known currency sizes.

    Indian notes: 123mm–150mm × 63mm–66mm → aspect ratio ~1.9–2.3
    We use 2.0–3.0 to account for perspective distortion / camera angle.
    """

    def __init__(self, min_ar: float = 2.0, max_ar: float = 3.0,
                 min_area: int = 500, max_area: int = 50000):
        self.min_ar = min_ar
        self.max_ar = max_ar
        self.min_area = min_area
        self.max_area = max_area

    def filter(self, candidates: List[CurrencyCandidate]) -> List[CurrencyCandidate]:
        accepted = []
        for c in candidates:
            if self.min_ar <= c.aspect_ratio <= self.max_ar:
                if self.min_area <= c.area <= self.max_area:
                    accepted.append(c)
        return accepted


# ================================================================== #
#  6. OBJECT TRACKING — ByteTrack-Lite
# ================================================================== #

class ByteTrackLite:
    """
    Stage 5 + 6: IoU-based multi-object tracker inspired by ByteTrack.

    Two-stage association:
      1. Match HIGH-confidence detections (>= high_thresh) to existing tracks.
      2. Match remaining LOW-confidence detections to unmatched tracks.

    Track lifecycle:
      TENTATIVE → CONFIRMED (after min_confirm_frames) → LOST (after max_lost)

    Each track has a unique monotonic ID used for deduplication.
    """

    def __init__(self, iou_thresh: float = 0.3, high_thresh: float = 0.5,
                 max_lost: int = 10, min_confirm_frames: int = 3):
        self.iou_thresh = iou_thresh
        self.high_thresh = high_thresh
        self.max_lost = max_lost
        self.min_confirm_frames = min_confirm_frames

        self._tracks: List[TrackedObject] = []
        self._next_id = 1

    @property
    def confirmed_tracks(self) -> List[TrackedObject]:
        return [t for t in self._tracks if t.state == "confirmed"]

    @property
    def all_tracks(self) -> List[TrackedObject]:
        return list(self._tracks)

    def update(self, candidates: List[CurrencyCandidate]) -> List[TrackedObject]:
        """
        Run one tracking step. Returns the list of all active tracks.
        """
        # Split detections into high and low confidence
        high_dets = [c for c in candidates if c.confidence >= self.high_thresh]
        low_dets = [c for c in candidates if c.confidence < self.high_thresh]

        # --- Stage 1: match high-conf detections to tracks ---
        matched_tracks = set()
        matched_dets = set()

        if self._tracks and high_dets:
            cost = self._iou_cost_matrix(self._tracks, high_dets)
            for _ in range(min(len(self._tracks), len(high_dets))):
                # Greedy best-match (sufficient for <20 objects)
                idx = np.unravel_index(np.argmax(cost), cost.shape)
                ti, di = idx
                if cost[ti, di] < self.iou_thresh:
                    break
                self._update_track(self._tracks[ti], high_dets[di])
                matched_tracks.add(ti)
                matched_dets.add(di)
                cost[ti, :] = 0
                cost[:, di] = 0

        # --- Stage 2: match low-conf detections to unmatched tracks ---
        unmatched_tracks = [
            i for i in range(len(self._tracks)) if i not in matched_tracks
        ]
        unmatched_low = list(range(len(low_dets)))

        if unmatched_tracks and low_dets:
            sub_tracks = [self._tracks[i] for i in unmatched_tracks]
            cost2 = self._iou_cost_matrix(sub_tracks, low_dets)
            for _ in range(min(len(sub_tracks), len(low_dets))):
                idx = np.unravel_index(np.argmax(cost2), cost2.shape)
                si, di = idx
                if cost2[si, di] < self.iou_thresh:
                    break
                real_ti = unmatched_tracks[si]
                self._update_track(self._tracks[real_ti], low_dets[di])
                matched_tracks.add(real_ti)
                cost2[si, :] = 0
                cost2[:, di] = 0

        # --- Create new tracks from unmatched HIGH-conf detections ---
        for di, det in enumerate(high_dets):
            if di not in matched_dets:
                self._create_track(det)

        # --- Age unmatched tracks ---
        for ti in range(len(self._tracks)):
            if ti not in matched_tracks:
                self._tracks[ti].frames_since_seen += 1
                self._tracks[ti].consecutive_frames = 0
                if self._tracks[ti].frames_since_seen > self.max_lost:
                    self._tracks[ti].state = "lost"

        # --- Promote tentative → confirmed ---
        for t in self._tracks:
            if (t.state == "tentative"
                    and t.consecutive_frames >= self.min_confirm_frames):
                t.state = "confirmed"

        # --- Remove lost tracks ---
        self._tracks = [t for t in self._tracks if t.state != "lost"]

        return list(self._tracks)

    def _create_track(self, det: CurrencyCandidate):
        track = TrackedObject(
            track_id=self._next_id,
            bbox=det.bbox,
            center=det.center,
            confidence=det.confidence,
            consecutive_frames=1,
            total_frames=1,
            frames_since_seen=0,
            state="tentative",
            features=det.features,
        )
        self._tracks.append(track)
        self._next_id += 1

    def _update_track(self, track: TrackedObject, det: CurrencyCandidate):
        track.bbox = det.bbox
        track.center = det.center
        track.confidence = det.confidence
        track.frames_since_seen = 0
        track.consecutive_frames += 1
        track.total_frames += 1
        if det.features:
            track.features = det.features

    def _iou_cost_matrix(self, tracks, dets) -> np.ndarray:
        """Compute IoU matrix between tracks and detections."""
        cost = np.zeros((len(tracks), len(dets)), dtype=np.float32)
        for ti, t in enumerate(tracks):
            for di, d in enumerate(dets):
                cost[ti, di] = HandAssociator._compute_iou(t.bbox, d.bbox)
        return cost

    def reset(self):
        self._tracks.clear()
        self._next_id = 1


# ================================================================== #
#  7. DRAWER CROSSING DETECTOR
# ================================================================== #

class DrawerCrossingDetector:
    """
    Stage 7: Count a currency insertion ONLY when a confirmed tracked
    object's center crosses from OUTSIDE to INSIDE the drawer interior,
    while the drawer is open.

    Each track ID is counted at most ONCE.
    """

    def __init__(self):
        self._counted_ids: set = set()

    def check(self, tracks: List[TrackedObject],
              drawer_roi: List[int],
              drawer_open: bool) -> List[InsertionEvent]:
        """
        Check all confirmed tracks for drawer-entry crossings.

        Returns list of new InsertionEvent objects.
        """
        if not drawer_open or not drawer_roi:
            return []

        rx1, ry1, rx2, ry2 = drawer_roi
        events = []

        for t in tracks:
            if t.state != "confirmed":
                continue
            if t.track_id in self._counted_ids:
                continue
            if t.inserted:
                continue

            cx, cy = t.center
            inside_now = rx1 <= cx <= rx2 and ry1 <= cy <= ry2

            # Crossing: was outside (or first observation), now inside
            if inside_now and not t.prev_inside_drawer:
                t.inserted = True
                self._counted_ids.add(t.track_id)
                events.append(InsertionEvent(
                    track_id=t.track_id,
                    timestamp=time.time(),
                    confidence=t.confidence * max(t.ref_confidence, 0.5),
                    frame_idx=t.total_frames,
                ))
                logger.info(
                    f"CURRENCY_INSERTED | track={t.track_id} "
                    f"conf={t.confidence:.2f} ref={t.ref_confidence:.2f}"
                )

            t.prev_inside_drawer = inside_now

        return events

    @property
    def total_insertions(self) -> int:
        return len(self._counted_ids)

    def reset(self):
        self._counted_ids.clear()


# ================================================================== #
#  8. REFERENCE FEATURE BANK
# ================================================================== #

class ReferenceFeatureBank:
    """
    Stage 8 (optional): Store reference visual features of currency notes
    and compare detected objects against them.

    Features stored per reference:
      - aspect_ratio: float
      - hsv_histogram: 1D histogram (16×16×8 bins, flattened + normalized)
      - edge_density: float (ratio of edge pixels to total pixels)

    Comparison produces a confidence score [0, 1] used to BOOST
    (never replace) the detection confidence.
    """

    def __init__(self, reference_path: str = None):
        self.references: List[Dict] = []
        if reference_path and os.path.exists(reference_path):
            try:
                with open(reference_path, "r") as f:
                    self.references = json.load(f)
                logger.info(
                    f"Loaded {len(self.references)} reference features "
                    f"from {reference_path}"
                )
            except Exception as e:
                logger.warning(f"Could not load references: {e}")

    def extract_features(self, frame: np.ndarray,
                         bbox: Tuple[int, int, int, int]) -> Dict:
        """Extract visual features from a detected region."""
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(w, x2), min(h, y2)
        crop = frame[y1c:y2c, x1c:x2c]

        if crop.size == 0:
            return {"aspect_ratio": 0, "hsv_hist": [], "edge_density": 0}

        bw, bh = x2 - x1, y2 - y1
        ar = max(bw, bh) / max(min(bw, bh), 1)

        # HSV histogram (compact: 8×8×4 = 256 bins)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None,
                            [8, 8, 4], [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        hist_flat = hist.flatten().tolist()

        # Edge density
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        total_px = crop.shape[0] * crop.shape[1]
        edge_density = float(cv2.countNonZero(edges)) / total_px

        return {
            "aspect_ratio": round(ar, 3),
            "hsv_hist": hist_flat,
            "edge_density": round(edge_density, 4),
        }

    def compare(self, features: Dict) -> float:
        """
        Compare extracted features against all references.
        Returns max confidence score [0, 1].

        If no references are loaded, returns a default 0.6
        (neutral — does not penalize or boost).
        """
        if not self.references or not features.get("hsv_hist"):
            return 0.6  # neutral default

        best_score = 0.0
        query_hist = np.array(features["hsv_hist"], dtype=np.float32)

        for ref in self.references:
            score = 0.0
            weight_total = 0.0

            # 1. Histogram similarity (Bhattacharyya distance → similarity)
            if ref.get("hsv_hist") and len(ref["hsv_hist"]) == len(features["hsv_hist"]):
                ref_hist = np.array(ref["hsv_hist"], dtype=np.float32)
                bhat = cv2.compareHist(query_hist, ref_hist,
                                       cv2.HISTCMP_BHATTACHARYYA)
                hist_sim = 1.0 - bhat  # 0=different, 1=identical
                score += hist_sim * 0.5
                weight_total += 0.5

            # 2. Aspect ratio similarity
            if ref.get("aspect_ratio", 0) > 0 and features.get("aspect_ratio", 0) > 0:
                ar_diff = abs(ref["aspect_ratio"] - features["aspect_ratio"])
                ar_sim = max(0, 1.0 - ar_diff / 1.5)
                score += ar_sim * 0.25
                weight_total += 0.25

            # 3. Edge density similarity
            if ref.get("edge_density", 0) > 0 and features.get("edge_density", 0) > 0:
                ed_diff = abs(ref["edge_density"] - features["edge_density"])
                ed_sim = max(0, 1.0 - ed_diff / 0.3)
                score += ed_sim * 0.25
                weight_total += 0.25

            final = score / weight_total if weight_total > 0 else 0
            best_score = max(best_score, final)

        return round(best_score, 3)

    def add_reference(self, features: Dict):
        """Add a new reference to the bank (for calibration)."""
        self.references.append(features)

    def save(self, path: str):
        """Persist references to disk."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.references, f, indent=2)
        logger.info(f"Saved {len(self.references)} references to {path}")


# ================================================================== #
#  9. POS CORRELATOR
# ================================================================== #

class POSCorrelator:
    """
    Stage 10: Correlate detected insertion count with POS bill.

    Accepts:
      - bill_amount (from POS)
      - assumed_denomination (e.g. 100 or 500)

    Computes:
      - expected_insert_count = bill_amount / assumed_denomination
      - If detected < expected → PARTIAL_CASH_DEPOSIT_ALERT

    Uses the term "estimated missing amount" — never "exact".
    """

    def __init__(self, window_sec: float = 15.0):
        self.window_sec = window_sec
        self._active = False
        self._txn_id: str = ""
        self._bill_amount: float = 0
        self._assumed_denom: float = 100
        self._expected_count: int = 0
        self._start_time: float = 0
        self._insertions: List[InsertionEvent] = []

        # Completed correlation results
        self._completed: deque = deque(maxlen=50)
        self.history: deque = deque(maxlen=200)

    def on_pos_event(self, event: Dict):
        """
        Start tracking when a POS CASH_SALE event arrives.

        Args:
            event: dict with keys:
                event_type: "CASH_SALE"
                transaction_id: str
                amount: float (bill_amount)
                assumed_denomination: float (default 100)
        """
        evt_type = event.get("event_type", "")
        amount = float(event.get("amount", 0))
        if evt_type != "CASH_SALE" or amount <= 0:
            return

        # Finalize any existing active tracking
        if self._active:
            self._finalize("new_txn_started")

        self._active = True
        self._txn_id = event.get("transaction_id", f"TXN-{int(time.time())}")
        self._bill_amount = amount
        self._assumed_denom = float(event.get("assumed_denomination", 100))
        self._expected_count = max(1, int(amount / self._assumed_denom))
        self._start_time = time.time()
        self._insertions = []

        logger.info(
            f"POS Correlation started: {self._txn_id} | "
            f"Bill=Rs{amount:.0f} | Expected={self._expected_count} inserts "
            f"(assuming Rs{self._assumed_denom:.0f} per note)"
        )

    def on_insertions(self, events: List[InsertionEvent]):
        """Feed insertion events from the pipeline."""
        if not self._active:
            return
        self._insertions.extend(events)

    def tick(self) -> Optional[Dict]:
        """
        Check for timeout. Call every frame.
        Returns a completed result dict if finalized, else None.
        """
        if not self._active:
            return None
        elapsed = time.time() - self._start_time
        if elapsed >= self.window_sec:
            return self._finalize("timeout")
        return None

    def on_drawer_closed(self) -> Optional[Dict]:
        """Finalize immediately when the drawer closes."""
        if self._active:
            return self._finalize("drawer_closed")
        return None

    def _finalize(self, reason: str) -> Dict:
        detected = len(self._insertions)
        shortfall = max(0, self._expected_count - detected)
        estimated_missing = round(shortfall * self._assumed_denom, 2)

        is_alert = shortfall > 0 and self._bill_amount > 0

        result = {
            "transaction_id": self._txn_id,
            "bill_amount": self._bill_amount,
            "assumed_denomination": self._assumed_denom,
            "expected_insert_count": self._expected_count,
            "detected_insert_count": detected,
            "shortfall_count": shortfall,
            "estimated_missing_amount": estimated_missing,
            "is_partial_deposit": is_alert,
            "close_reason": reason,
            "duration_sec": round(time.time() - self._start_time, 1),
            "timestamp": time.time(),
            "insertion_track_ids": [e.track_id for e in self._insertions],
        }

        self._completed.append(result)
        self.history.append(result)

        if is_alert:
            logger.warning(
                f"PARTIAL_CASH_DEPOSIT_ALERT | {self._txn_id} | "
                f"Expected {self._expected_count} inserts, detected {detected} | "
                f"Estimated missing amount: Rs{estimated_missing:.0f} | "
                f"Reason: {reason}"
            )
        else:
            logger.info(
                f"Correlation complete: {self._txn_id} | "
                f"{detected}/{self._expected_count} inserts | "
                f"Reason: {reason}"
            )

        # Reset
        self._active = False
        self._txn_id = ""
        self._bill_amount = 0
        self._insertions = []

        return result

    def get_all_completed(self) -> List[Dict]:
        results = list(self._completed)
        self._completed.clear()
        return results

    def get_live_status(self) -> Optional[Dict]:
        if not self._active:
            return None
        elapsed = time.time() - self._start_time
        detected = len(self._insertions)
        return {
            "transaction_id": self._txn_id,
            "bill_amount": self._bill_amount,
            "assumed_denomination": self._assumed_denom,
            "expected_insert_count": self._expected_count,
            "detected_insert_count": detected,
            "shortfall_count": max(0, self._expected_count - detected),
            "elapsed_sec": round(elapsed, 1),
            "remaining_sec": round(max(0, self.window_sec - elapsed), 1),
            "status": "TRACKING",
        }

    @property
    def is_tracking(self) -> bool:
        return self._active

    def reset(self):
        self._active = False
        self._completed.clear()
        self._insertions = []


# ================================================================== #
#  10. MAIN PIPELINE — CurrencyInsertionPipeline
# ================================================================== #

class CurrencyInsertionPipeline:
    """
    Orchestrates the full currency insertion verification pipeline.

    Call process_frame() every video frame.
    Call on_pos_event() when a POS CASH_SALE arrives.

    Emits:
        CURRENCY_INSERTED events  (per insertion)
        PARTIAL_CASH_DEPOSIT_ALERT (per transaction)
    """

    def __init__(self, config: dict = None):
        if config is None:
            config = {}

        cv_cfg = config.get("currency_verification", {})
        cash_cfg = config.get("cash_counting", {})

        # Stage 1: Candidate detector
        model_path = cv_cfg.get("yolo_model", "models/currency_candidate.pt")
        self.detector = CandidateDetector(
            model_path=model_path,
            conf_threshold=cv_cfg.get("detector_conf", 0.25),
        )

        # Stage 2: ROI filter
        self.roi_filter = ROIFilter(
            margin=cv_cfg.get("roi_margin", 20)
        )

        # Stage 3: Hand associator
        self.hand_assoc = HandAssociator(
            min_iou=cv_cfg.get("hand_overlap_iou", 0.02),
            hand_pad=cv_cfg.get("hand_pad", 30),
        )

        # Stage 4: Geometry filter
        self.geo_filter = GeometryFilter(
            min_ar=cv_cfg.get("min_aspect_ratio", 2.0),
            max_ar=cv_cfg.get("max_aspect_ratio", 3.0),
            min_area=cv_cfg.get("min_area_px", 500),
            max_area=cv_cfg.get("max_area_px", 50000),
        )

        # Stage 5+6: Tracker
        self.tracker = ByteTrackLite(
            iou_thresh=cv_cfg.get("tracker_iou_threshold", 0.3),
            high_thresh=cv_cfg.get("tracker_high_thresh", 0.5),
            max_lost=cv_cfg.get("tracker_max_lost", 10),
            min_confirm_frames=cv_cfg.get("temporal_min_frames", 3),
        )

        # Stage 7: Drawer crossing
        self.crossing = DrawerCrossingDetector()

        # Stage 8: Reference features
        ref_path = cv_cfg.get(
            "reference_features_path", "models/currency_reference.json"
        )
        self.ref_bank = ReferenceFeatureBank(reference_path=ref_path)

        # Stage 9: POS correlator
        window = cash_cfg.get("transaction_window_sec",
                              cv_cfg.get("pos_window_sec", 15))
        self.correlator = POSCorrelator(window_sec=window)

        # Frame counter
        self._frame_idx = 0

        # Event history
        self.insertion_events: deque = deque(maxlen=200)
        self.alert_events: deque = deque(maxlen=100)

        logger.info(
            f"CurrencyInsertionPipeline initialized | "
            f"AR={cv_cfg.get('min_aspect_ratio', 2.0)}-"
            f"{cv_cfg.get('max_aspect_ratio', 3.0)} | "
            f"Temporal={cv_cfg.get('temporal_min_frames', 3)} frames | "
            f"POS window={window}s"
        )

    # ------------------------------------------------------------ #
    #  PUBLIC API
    # ------------------------------------------------------------ #

    def process_frame(self, frame: np.ndarray,
                      drawer_roi: list,
                      drawer_open: bool,
                      hand_landmarks_list: list = None,
                      ) -> Dict:
        """
        Process one video frame through the full verification pipeline.

        Args:
            frame:              BGR numpy frame
            drawer_roi:         [x1, y1, x2, y2] of drawer region
            drawer_open:        True if drawer is currently open
            hand_landmarks_list: list of MediaPipe hand landmark lists
                                 (each is 21 NormalizedLandmarks)

        Returns:
            dict with keys:
                candidates_raw:     int — raw detections before filtering
                candidates_roi:     int — after ROI filter
                candidates_hand:    int — after hand association
                candidates_geo:     int — after geometry filter
                active_tracks:      int — total tracked objects
                confirmed_tracks:   int — temporally stable tracks
                new_insertions:     list of InsertionEvent dicts
                total_insertions:   int — cumulative count
                pos_status:         dict or None — live POS correlation
                alerts:             list of new alert dicts
        """
        self._frame_idx += 1
        h, w = frame.shape[:2]

        # === Stage 1: Candidate Detection ===
        raw_candidates = self.detector.detect(frame, self._frame_idx)

        # === Stage 2: ROI Filtering ===
        roi_candidates = self.roi_filter.filter(raw_candidates, drawer_roi)

        # === Stage 3: Hand Association ===
        hand_bboxes = []
        if hand_landmarks_list:
            for lms in hand_landmarks_list:
                try:
                    hb = HandAssociator.landmarks_to_bbox(
                        lms, w, h, pad=self.hand_assoc.hand_pad
                    )
                    hand_bboxes.append(hb)
                except Exception:
                    pass

        hand_candidates = self.hand_assoc.associate(roi_candidates, hand_bboxes)

        # === Stage 4: Geometry Filtering ===
        geo_candidates = self.geo_filter.filter(hand_candidates)

        # === Stage 8 (early): Extract reference features ===
        for c in geo_candidates:
            c.features = self.ref_bank.extract_features(frame, c.bbox)

        # === Stage 5+6: Tracking ===
        tracks = self.tracker.update(geo_candidates)

        # Apply reference confidence to confirmed tracks
        for t in tracks:
            if t.features and t.state == "confirmed":
                t.ref_confidence = self.ref_bank.compare(t.features)

        # === Stage 7: Drawer Crossing Detection ===
        new_events = self.crossing.check(tracks, drawer_roi, drawer_open)
        self.insertion_events.extend(new_events)

        # === Stage 9: POS Correlation ===
        if new_events:
            self.correlator.on_insertions(new_events)

        pos_result = self.correlator.tick()

        # Handle drawer close → finalize POS
        alerts = []
        if not drawer_open and self.correlator.is_tracking:
            pos_result = self.correlator.on_drawer_closed()

        # Check for completed POS correlations
        completed = self.correlator.get_all_completed()
        if pos_result and pos_result not in completed:
            completed.append(pos_result)

        for comp in completed:
            if comp.get("is_partial_deposit"):
                alert = {
                    "type": "PARTIAL_CASH_DEPOSIT_ALERT",
                    "severity": "HIGH" if comp["estimated_missing_amount"] >= 200 else "MEDIUM",
                    "description": (
                        f"Partial deposit: {comp['transaction_id']} | "
                        f"Expected {comp['expected_insert_count']} notes, "
                        f"detected {comp['detected_insert_count']} | "
                        f"Estimated missing amount: "
                        f"Rs{comp['estimated_missing_amount']:.0f}"
                    ),
                    "score": round(
                        comp["shortfall_count"] / max(comp["expected_insert_count"], 1),
                        2
                    ),
                    "time": time.time(),
                    "data": comp,
                }
                alerts.append(alert)
                self.alert_events.append(alert)

        return {
            "candidates_raw": len(raw_candidates),
            "candidates_roi": len(roi_candidates),
            "candidates_hand": len(hand_candidates),
            "candidates_geo": len(geo_candidates),
            "active_tracks": len(tracks),
            "confirmed_tracks": len(self.tracker.confirmed_tracks),
            "new_insertions": [
                {"track_id": e.track_id, "timestamp": e.timestamp,
                 "confidence": round(e.confidence, 3)}
                for e in new_events
            ],
            "total_insertions": self.crossing.total_insertions,
            "pos_status": self.correlator.get_live_status(),
            "pos_completed": completed,
            "alerts": alerts,
            "tracks": [
                {"id": t.track_id, "bbox": t.bbox, "state": t.state,
                 "conf": round(t.confidence, 2),
                 "ref_conf": round(t.ref_confidence, 2),
                 "frames": t.consecutive_frames,
                 "inserted": t.inserted}
                for t in tracks
            ],
            "hand_bboxes": hand_bboxes,
        }

    def on_pos_event(self, event: Dict):
        """Forward a POS CASH_SALE event to the correlator."""
        self.correlator.on_pos_event(event)

    def reset(self):
        """Reset all pipeline state (e.g. on video source change)."""
        self.tracker.reset()
        self.crossing.reset()
        self.correlator.reset()
        self.insertion_events.clear()
        self.alert_events.clear()
        self._frame_idx = 0

    def get_stats(self) -> Dict:
        """Summary statistics for the dashboard."""
        return {
            "total_insertions": self.crossing.total_insertions,
            "total_alerts": len(self.alert_events),
            "active_tracking": self.correlator.is_tracking,
            "correlator_history_count": len(self.correlator.history),
        }
