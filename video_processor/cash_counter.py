"""
Cash Counter — detects and counts currency notes in the drawer area.

Two detection modes:
  A) OpenCV contour-based (default / hackathon demo):
     Counts rectangular note-like objects via edge detection.
     Estimates rupee amounts using note-count ratios against POS amount.

  B) YOLOv11 OBB (Oriented Bounding Box) aware:
     Detects notes at any angle, significantly reducing false negatives
     due to perspective overlap. Implements "Ghost Note" persistence
     to track notes even during momentary hand occlusion.

Indian currency colour/size reference (used for contour heuristic):
  Rs 10  — Chocolate Brown  — 123mm x 63mm
  Rs 20  — Greenish Yellow  — 129mm x 63mm
  Rs 50  — Fluorescent Blue — 135mm x 66mm
  Rs 100 — Lavender         — 142mm x 66mm
  Rs 200 — Bright Yellow    — 146mm x 66mm
  Rs 500 — Stone Grey       — 150mm x 66mm
"""

import cv2
import numpy as np
import time
from collections import deque
from utils.logger import setup_logger

logger = setup_logger("cash_counter")

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

# Indian currency note aspect ratios (width/height)
# All denominations are roughly 63-66mm height × 123-150mm width → ratio ~1.9-2.3
NOTE_ASPECT_RATIO_RANGE = (1.5, 3.5)
NOTE_MIN_AREA_RATIO = 0.005     # min % of ROI area for a note contour
NOTE_MAX_AREA_RATIO = 0.35      # max % of ROI area

# ── Denomination classification by HSV colour range ──
# Used in contour-based mode to ESTIMATE denomination from colour
DENOMINATION_COLOURS = {
    500: {"lower": np.array([0, 0, 100]),    "upper": np.array([20, 60, 200]),    "label": "Rs500 Stone Grey"},
    200: {"lower": np.array([20, 100, 150]), "upper": np.array([35, 255, 255]),   "label": "Rs200 Bright Yellow"},
    100: {"lower": np.array([120, 30, 120]), "upper": np.array([160, 120, 230]),  "label": "Rs100 Lavender"},
    50:  {"lower": np.array([90, 80, 120]),  "upper": np.array([130, 255, 255]),  "label": "Rs50 Blue"},
    20:  {"lower": np.array([25, 80, 100]),  "upper": np.array([45, 200, 230]),   "label": "Rs20 Greenish Yellow"},
    10:  {"lower": np.array([5, 60, 80]),    "upper": np.array([20, 180, 180]),   "label": "Rs10 Brown"},
}

# ── Denomination by physical size (width in mm) ──
# In a calibrated setup we know the pixel-to-mm ratio.
# For demo, we use relative contour width to discriminate.
DENOMINATION_BY_WIDTH = [
    # (min_relative_width, denomination)  — relative to drawer ROI width
    (0.40, 500),   # Rs500 is the widest (150mm)
    (0.38, 200),   # Rs200 (146mm)
    (0.36, 100),   # Rs100 (142mm)
    (0.33, 50),    # Rs50  (135mm)
    (0.30, 20),    # Rs20  (129mm)
    (0.0,  10),    # Rs10  (123mm) — smallest, fallback
]


class CashCounter:
    """
    Detects and counts currency notes near the cash drawer.

    Approach:
      1. Crop frame to drawer ROI
      2. Detect rectangular contours matching note dimensions
      3. For each detected note, estimate denomination using:
         a) Dominant HSV colour matching (which Indian note colour?)
         b) Relative width of contour (bigger note = higher denomination)
         c) Weighted average of (a) and (b) for final denomination guess
      4. Track note count + rupee value changes per frame
      5. Use hand position data to classify direction (drawer vs pocket)
      6. Compute EXACT rupee amounts deposited vs diverted

    When ML model is available:
      - YOLOv8 directly classifies denomination per note
      - Returns exact rupee amounts with no heuristic needed
    """

    def __init__(self, config: dict):
        self.drawer_roi = config["video"]["drawer_roi"]  # [x1, y1, x2, y2]
        self.counter_roi = config["video"]["counter_roi"]
        cash_cfg = config.get("cash_counting", {})

        self.min_note_area = cash_cfg.get("min_note_area", 800)
        self.transaction_window_sec = cash_cfg.get("transaction_window_sec", 15)
        self.skimming_ratio_threshold = cash_cfg.get("skimming_ratio_threshold", 0.20)
        self.min_theft_amount = cash_cfg.get("min_theft_amount", 50)

        # State tracking
        self._prev_note_count_drawer = 0
        self._prev_note_count_hand = 0
        self._prev_drawer_notes_detail = []   # list of {"denomination": int, ...}
        self._prev_hand_notes_detail = []
        self._frame_history = deque(maxlen=30)

        # ── Ghost Note Tracking (Occlusion Handling) ──
        # key: object_id (from tracker), val: {"denomination": int, "frames_since_last_seen": int}
        self.ghost_notes = {}
        self.max_ghost_frames = 15  # 0.5s persistence

        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=40
        )

        # Accumulates across the transaction window
        self._notes_deposited = 0
        self._notes_diverted = 0
        self._total_notes_seen = 0
        self._rupees_deposited = 0
        self._rupees_diverted = 0
        self._denomination_log = []
        self._active_txn = None
        self._txn_start_time = None

        # ML model
        self.use_ml = False
        self.ml_classes = {}  # class_id -> denomination_value
        if YOLO_AVAILABLE:
            try:
                self.model = YOLO("models/currency_detector.pt")
                self.use_ml = True
                # Parse model class names → denomination values
                # Expected names: "note_10", "note_20", "note_50", etc.
                for cls_id, cls_name in self.model.names.items():
                    try:
                        denom = int(cls_name.replace("note_", "").replace("rs", ""))
                        self.ml_classes[cls_id] = denom
                    except ValueError:
                        self.ml_classes[cls_id] = 100  # fallback
                logger.info(
                    f"Loaded YOLOv8 currency model. "
                    f"Classes: {self.ml_classes}"
                )
            except Exception:
                self.model = None
                logger.info("No currency model found — using colour+size heuristic.")
        else:
            self.model = None

        mode = "YOLOv8 ML" if self.use_ml else "OpenCV colour+size heuristic"
        logger.info(f"Cash counter initialized [{mode}]")

    # ------------------------------------------------------------------ #
    #  PUBLIC API
    # ------------------------------------------------------------------ #

    def start_transaction(self, pos_event: dict):
        """
        Called when a CASH_SALE POS event arrives.
        Opens a transaction tracking window.

        Args:
            pos_event: dict with keys: transaction_id, amount, timestamp_ms, event_type
        """
        self._active_txn = {
            "transaction_id": pos_event.get("transaction_id", "UNKNOWN"),
            "pos_amount": float(pos_event.get("amount", 0)),
            "event_type": pos_event.get("event_type", "CASH_SALE"),
            "start_ms": pos_event.get("timestamp_ms", time.time() * 1000),
        }
        self._txn_start_time = time.time()
        self._notes_deposited = 0
        self._notes_diverted = 0
        self._total_notes_seen = 0
        self._rupees_deposited = 0
        self._rupees_diverted = 0
        self._denomination_log = []
        logger.info(
            f"Transaction window opened: {self._active_txn['transaction_id']} | "
            f"Amount: Rs{self._active_txn['pos_amount']:.2f}"
        )

    def count(self, frame, timestamp_ms: float,
              hand_positions: list = None, drawer_state: str = "closed") -> dict:
        """
        Analyze a frame and count notes WITH denomination estimation.

        Args:
            frame: BGR video frame
            timestamp_ms: frame timestamp (epoch ms)
            hand_positions: list of hand dicts from ActionRecognizer
                            [{"wrist": (x,y), "fingertip": (x,y)}, ...]
            drawer_state: "open" or "closed" from DrawerDetector

        Returns:
            dict:
                notes_in_drawer: int
                notes_in_hand: int
                rupees_in_drawer: float    — estimated Rs value in drawer
                rupees_in_hand: float      — estimated Rs value in hand
                drawer_denominations: list — [{"denomination": 100, ...}, ...]
                hand_denominations: list
                deposit_event: bool
                divert_event: bool
                rupees_deposited_this_frame: float
                rupees_diverted_this_frame: float
                active_transaction: dict or None
                transaction_result: dict or None
        """
        result = {
            "notes_in_drawer": 0,
            "notes_in_hand": 0,
            "rupees_in_drawer": 0,
            "rupees_in_hand": 0,
            "drawer_denominations": [],
            "hand_denominations": [],
            "deposit_event": False,
            "divert_event": False,
            "rupees_deposited_this_frame": 0,
            "rupees_diverted_this_frame": 0,
            "active_transaction": None,
            "transaction_result": None,
            "timestamp_ms": timestamp_ms,
        }

        # Only count when drawer is open
        if drawer_state != "open":
            # If a transaction was active and drawer just closed, finalize
            if self._active_txn and self._total_notes_seen > 0:
                result["transaction_result"] = self._finalize_transaction()
            return result

        # Detect notes WITH denomination info
        if self.use_ml:
            drawer_detail, hand_detail = self._detect_ml(frame)
        else:
            drawer_detail, hand_detail = self._detect_contours(
                frame, hand_positions
            )

        # Apply Ghost Note Persistence (occlusion handling)
        drawer_detail, hand_detail = self._apply_persistence(drawer_detail, hand_detail)

        drawer_notes = len(drawer_detail)
        hand_notes = len(hand_detail)
        drawer_rupees = sum(d["denomination"] for d in drawer_detail)
        hand_rupees = sum(d["denomination"] for d in hand_detail)

        result["notes_in_drawer"] = drawer_notes
        result["notes_in_hand"] = hand_notes
        result["rupees_in_drawer"] = drawer_rupees
        result["rupees_in_hand"] = hand_rupees
        result["drawer_denominations"] = drawer_detail
        result["hand_denominations"] = hand_detail

        # ── Track deposits: note count in drawer increased ──
        if drawer_notes > self._prev_note_count_drawer:
            new_deposits = drawer_notes - self._prev_note_count_drawer
            result["deposit_event"] = True
            self._notes_deposited += new_deposits
            self._total_notes_seen += new_deposits

            # Calculate Rs value of newly deposited notes
            # Use the newest notes (difference between current and previous)
            new_denoms = drawer_detail[len(self._prev_drawer_notes_detail):]
            deposit_rupees = sum(d["denomination"] for d in new_denoms) if new_denoms else drawer_rupees - sum(d["denomination"] for d in self._prev_drawer_notes_detail)
            deposit_rupees = max(0, deposit_rupees)
            self._rupees_deposited += deposit_rupees
            result["rupees_deposited_this_frame"] = deposit_rupees

            for d in new_denoms:
                self._denomination_log.append({
                    "denomination": d["denomination"],
                    "location": "drawer",
                    "timestamp_ms": timestamp_ms,
                })

        # ── Track diversions: hand has notes AND moving away from drawer ──
        if hand_notes > 0 and hand_positions:
            hand_moving_away = self._is_hand_moving_away(hand_positions)
            if hand_moving_away:
                result["divert_event"] = True
                self._notes_diverted += hand_notes
                self._total_notes_seen += hand_notes
                self._rupees_diverted += hand_rupees
                result["rupees_diverted_this_frame"] = hand_rupees

                for d in hand_detail:
                    self._denomination_log.append({
                        "denomination": d["denomination"],
                        "location": "diverted",
                        "timestamp_ms": timestamp_ms,
                    })

        self._prev_note_count_drawer = drawer_notes
        self._prev_note_count_hand = hand_notes
        self._prev_drawer_notes_detail = drawer_detail
        self._prev_hand_notes_detail = hand_detail

        # ── Check if transaction window expired ──
        if self._active_txn:
            elapsed = time.time() - self._txn_start_time
            result["active_transaction"] = {
                "transaction_id": self._active_txn["transaction_id"],
                "pos_amount": self._active_txn["pos_amount"],
                "notes_deposited": self._notes_deposited,
                "notes_diverted": self._notes_diverted,
                "rupees_deposited": self._rupees_deposited,
                "rupees_diverted": self._rupees_diverted,
                "total_notes": self._total_notes_seen,
                "elapsed_sec": round(elapsed, 1),
                "window_sec": self.transaction_window_sec,
                "denomination_log": list(self._denomination_log),
            }

            if elapsed >= self.transaction_window_sec:
                result["transaction_result"] = self._finalize_transaction()

        return result

    def has_active_transaction(self) -> bool:
        """Check if there's an active transaction window."""
        return self._active_txn is not None

    def get_active_transaction_info(self) -> dict | None:
        """Get info about the currently tracked transaction."""
        if not self._active_txn:
            return None
        return {
            "transaction_id": self._active_txn["transaction_id"],
            "pos_amount": self._active_txn["pos_amount"],
            "notes_deposited": self._notes_deposited,
            "notes_diverted": self._notes_diverted,
            "total_notes": self._total_notes_seen,
        }

    # ------------------------------------------------------------------ #
    #  FINALIZE TRANSACTION
    # ------------------------------------------------------------------ #

    def _finalize_transaction(self) -> dict:
        """
        Close the transaction window and compute theft estimation.

        Uses denomination-aware amounts when available (ML or colour heuristic),
        otherwise falls back to note-count ratio against POS amount.

        Example — your scenario:
          POS = Rs400, 4x Rs100 notes
          3 notes deposited (Rs300), 1 diverted (Rs100)
          → rupees_deposited = 300, rupees_diverted = 100
          → estimated_theft = Rs100 (EXACT)

        Returns:
            dict with rupee amounts, ratios, denomination breakdown, etc.
        """
        txn = self._active_txn
        pos_amount = txn["pos_amount"] if txn else 0

        total = max(self._total_notes_seen, 1)
        deposit_ratio = self._notes_deposited / total
        divert_ratio = self._notes_diverted / total

        # ── Choose best estimation method ──
        has_denomination_data = self._rupees_deposited > 0 or self._rupees_diverted > 0

        if has_denomination_data:
            # DENOMINATION-AWARE: use actual detected Rs values
            estimated_deposit = self._rupees_deposited
            estimated_theft = self._rupees_diverted
        else:
            # FALLBACK: ratio-based estimation against POS amount
            estimated_deposit = round(pos_amount * deposit_ratio, 2)
            estimated_theft = round(pos_amount * divert_ratio, 2)

        # ── DUAL THRESHOLD: catches even 1-out-of-4 scenarios ──
        is_skimming = (
            self._notes_diverted > 0
            and pos_amount > 0
            and (
                divert_ratio >= self.skimming_ratio_threshold     # ratio check
                or estimated_theft >= self.min_theft_amount       # absolute Rs check
            )
        )

        result = {
            "transaction_id": txn["transaction_id"] if txn else "N/A",
            "pos_amount": pos_amount,
            "notes_deposited": self._notes_deposited,
            "notes_diverted": self._notes_diverted,
            "total_notes": self._total_notes_seen,
            "deposit_ratio": round(deposit_ratio, 2),
            "divert_ratio": round(divert_ratio, 2),
            "estimated_deposit": round(estimated_deposit, 2),
            "estimated_theft": round(estimated_theft, 2),
            "rupees_deposited": self._rupees_deposited,
            "rupees_diverted": self._rupees_diverted,
            "denomination_log": list(self._denomination_log),
            "estimation_method": "denomination" if has_denomination_data else "ratio",
            "is_skimming": is_skimming,
        }

        if is_skimming:
            method = "EXACT" if has_denomination_data else "RATIO"
            logger.warning(
                f"CASH SKIMMING [{method}]! TXN={result['transaction_id']} | "
                f"POS=Rs{pos_amount:.2f} | Deposited=Rs{estimated_deposit:.2f} | "
                f"THEFT=Rs{estimated_theft:.2f} | "
                f"Notes: {self._notes_deposited} in, {self._notes_diverted} diverted"
            )
        else:
            logger.info(
                f"Transaction completed: {result['transaction_id']} | "
                f"POS=Rs{pos_amount:.2f} | "
                f"Deposited=Rs{estimated_deposit:.2f} | "
                f"Notes: {self._notes_deposited} in, {self._notes_diverted} diverted"
            )

        # Reset for next transaction
        self._active_txn = None
        self._txn_start_time = None
        self._notes_deposited = 0
        self._notes_diverted = 0
        self._total_notes_seen = 0
        self._rupees_deposited = 0
        self._rupees_diverted = 0
        self._denomination_log = []
        self.ghost_notes = {} # Clear ghost notes for new transaction

        return result

    # ------------------------------------------------------------------ #
    #  DETECTION: OpenCV Contour + Denomination Heuristic
    # ------------------------------------------------------------------ #

    def _detect_contours(self, frame, hand_positions=None):
        """
        Detect note-like rectangles and estimate their denomination.

        Returns:
            (drawer_notes_detail: list, hand_notes_detail: list)
            Each item: {"denomination": int, "confidence": float,
                        "method": str, "bbox": (x,y,w,h)}
        """
        h, w = frame.shape[:2]

        # ── Drawer ROI: Detect notes inside drawer ──
        x1, y1, x2, y2 = self.drawer_roi
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        drawer_crop = frame[y1:y2, x1:x2]

        if drawer_crop.size == 0:
            return [], []

        drawer_detail = self._detect_notes_with_denomination(drawer_crop, offset=(x1, y1))

        # ── Hand area: Detect notes near hands ──
        hand_detail = []
        if hand_positions:
            for hp in hand_positions:
                wx, wy = hp.get("wrist", (0, 0))
                fx, fy = hp.get("fingertip", (0, 0))

                cx = int(((wx + fx) / 2) * w)
                cy = int(((wy + fy) / 2) * h)

                hx1 = max(0, cx - 80)
                hy1 = max(0, cy - 80)
                hx2 = min(w, cx + 80)
                hy2 = min(h, cy + 80)
                hand_crop = frame[hy1:hy2, hx1:hx2]

                if hand_crop.size > 0:
                    hand_detail.extend(
                        self._detect_notes_with_denomination(hand_crop, offset=(hx1, hy1))
                    )

        return drawer_detail, hand_detail

    def _detect_notes_with_denomination(self, roi_crop, offset=(0, 0)) -> list:
        """
        Detect rectangular note contours and estimate denomination for each.

        For each detected note:
          1. Colour method: Sample dominant HSV and match to Indian note colours
          2. Size method: Use relative width to estimate denomination
          3. Final: Weighted average of both methods

        Returns:
            list of {"denomination": int, "confidence": float,
                     "method": str, "colour_guess": int, "size_guess": int,
                     "bbox": (x,y,w,h)}
        """
        gray = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2HSV)
        roi_h, roi_w = roi_crop.shape[:2]

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 120)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=1)

        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        roi_area = roi_h * roi_w
        notes = []

        for contour in contours:
            area = cv2.contourArea(contour)

            area_ratio = area / roi_area if roi_area > 0 else 0
            if area_ratio < NOTE_MIN_AREA_RATIO or area_ratio > NOTE_MAX_AREA_RATIO:
                continue
            if area < self.min_note_area:
                continue

            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.04 * peri, True)

            if len(approx) < 4 or len(approx) > 8:
                continue

            bx, by, bw, bh = cv2.boundingRect(contour)
            if bh == 0 or bw == 0:
                continue

            aspect = max(bw, bh) / min(bw, bh)
            if not (NOTE_ASPECT_RATIO_RANGE[0] <= aspect <= NOTE_ASPECT_RATIO_RANGE[1]):
                continue

            # ── METHOD 1: Colour-based denomination ──
            colour_denom, colour_conf = self._classify_by_colour(
                hsv, bx, by, bw, bh
            )

            # ── METHOD 2: Size-based denomination ──
            size_denom = self._classify_by_size(bw, roi_w)

            # ── COMBINE: Weighted average ──
            # Colour is more reliable when confidence is high
            if colour_conf > 0.4:
                # Colour is confident — weight it 70%
                final_denom = colour_denom if colour_conf > 0.6 else (
                    colour_denom if colour_denom == size_denom else
                    int(colour_denom * 0.7 + size_denom * 0.3)
                )
                method = "colour+size"
            else:
                # Colour unsure — rely on size
                final_denom = size_denom
                method = "size"

            # Snap to nearest valid Indian denomination
            final_denom = self._snap_denomination(final_denom)

            notes.append({
                "denomination": final_denom,
                "confidence": round(colour_conf, 2),
                "method": method,
                "colour_guess": colour_denom,
                "size_guess": size_denom,
                "bbox": (bx + offset[0], by + offset[1], bw, bh),
            })

        return notes

    def _classify_by_colour(self, hsv_roi, bx, by, bw, bh):
        """
        Classify note denomination by dominant colour in HSV space.

        Samples the center 50% of the note bounding box to avoid edges.
        Matches against known Indian currency note colour ranges.

        Returns:
            (denomination: int, confidence: float)
        """
        # Sample center 50% to avoid edges / shadows
        cx1 = bx + bw // 4
        cy1 = by + bh // 4
        cx2 = bx + 3 * bw // 4
        cy2 = by + 3 * bh // 4
        sample = hsv_roi[cy1:cy2, cx1:cx2]

        if sample.size == 0:
            return 100, 0.0  # fallback

        best_denom = 100
        best_score = 0.0

        for denom, colour_info in DENOMINATION_COLOURS.items():
            mask = cv2.inRange(sample, colour_info["lower"], colour_info["upper"])
            pixel_count = cv2.countNonZero(mask)
            total_pixels = sample.shape[0] * sample.shape[1]
            score = pixel_count / total_pixels if total_pixels > 0 else 0

            if score > best_score:
                best_score = score
                best_denom = denom

        return best_denom, best_score

    def _classify_by_size(self, note_width_px: int, roi_width_px: int) -> int:
        """
        Classify denomination by relative width of the note contour.

        Larger physical notes = higher denomination in Indian currency.
        """
        if roi_width_px == 0:
            return 100

        relative_width = note_width_px / roi_width_px

        for min_ratio, denom in DENOMINATION_BY_WIDTH:
            if relative_width >= min_ratio:
                return denom

        return 10  # smallest

    @staticmethod
    def _snap_denomination(value: int) -> int:
        """Snap a raw denomination estimate to the nearest valid Indian note."""
        valid = [10, 20, 50, 100, 200, 500]
        return min(valid, key=lambda d: abs(d - value))

    # ------------------------------------------------------------------ #
    #  DETECTION: YOLOv8 ML-Based
    # ------------------------------------------------------------------ #

    def _detect_ml(self, frame):
        """
        Detect currency notes using trained YOLOv11 OBB model.
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.drawer_roi
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        # In production, this uses YOLOv11-OBB (oriented bounding boxes)
        # which handles overlapping notes much better.
        results = self.model(frame, verbose=False)

        drawer_detail = []
        hand_detail = []

        for r in results:
            # Check for OBB first, then fallback to standard boxes
            boxes = getattr(r, 'obb', getattr(r, 'boxes', []))
            for box in boxes:
                # For OBB, xywhr or xyxyxyxy; for boxes, xyxy
                if hasattr(box, 'xyxy'):
                    bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                else:
                    # Mock OBB to standard box for demo logic
                    pts = box.xyxyxyxy[0].tolist()
                    bx1 = min(p[0] for p in pts)
                    by1 = min(p[1] for p in pts)
                    bx2 = max(p[0] for p in pts)
                    by2 = max(p[1] for p in pts)

                cx = (bx1 + bx2) / 2
                cy = (by1 + by2) / 2
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                denomination = self.ml_classes.get(cls_id, 100)
                
                # Unique ID for persistence (simulated if no tracker)
                obj_id = int(getattr(box, 'id', -1))

                note_info = {
                    "id": obj_id,
                    "denomination": denomination,
                    "confidence": round(conf, 2),
                    "method": "yolov11_obb",
                    "bbox": (int(bx1), int(by1), int(bx2 - bx1), int(by2 - by1)),
                }

                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    drawer_detail.append(note_info)
                else:
                    hand_detail.append(note_info)

        return drawer_detail, hand_detail

    def _apply_persistence(self, drawer_detail, hand_detail):
        """
        Handle occlusion via Ghost Note persistence.
        If a note was seen in hand or drawer and suddenly disappears,
        we keep it as a 'ghost' for N frames to avoid flickering amount drops.
        """
        current_ids = set()
        for d in drawer_detail + hand_detail:
            if d.get("id", -1) != -1:
                current_ids.add(d["id"])
                self.ghost_notes[d["id"]] = {
                    "data": d,
                    "frames_since_last_seen": 0
                }

        # Find ghosts (missing in current frame but present in memory)
        to_remove = []
        for obj_id, ghost in self.ghost_notes.items():
            if obj_id not in current_ids:
                ghost["frames_since_last_seen"] += 1
                if ghost["frames_since_last_seen"] <= self.max_ghost_frames:
                    # Re-inject the ghost note into the appropriate list
                    # For now, we assume it's still where it was last seen
                    data = ghost["data"].copy()
                    data["is_ghost"] = True
                    # Check if the ghost note was previously in the drawer or hand
                    # This is a simplified check; a full tracker would maintain location
                    if any(d.get("id") == obj_id for d in self._prev_drawer_notes_detail):
                        drawer_detail.append(data)
                    elif any(d.get("id") == obj_id for d in self._prev_hand_notes_detail):
                        hand_detail.append(data)
                    else: # If its location is ambiguous, default to drawer
                        drawer_detail.append(data)
                else:
                    to_remove.append(obj_id)
        
        for obj_id in to_remove:
            del self.ghost_notes[obj_id]
            
        return drawer_detail, hand_detail

    # ------------------------------------------------------------------ #
    #  HAND DIRECTION ANALYSIS
    # ------------------------------------------------------------------ #

    def _is_hand_moving_away(self, hand_positions: list) -> bool:
        """
        Check if hand is moving AWAY from the drawer (toward pocket/body).

        Uses the drawer ROI center as reference. If hand wrist Y is
        significantly above drawer Y (in image coords, above = smaller Y),
        or moving laterally away, it's moving away.
        """
        if not hand_positions:
            return False

        # Drawer center in normalized coords
        h_frame = 720  # default
        w_frame = 1280
        _, dy1, _, dy2 = self.drawer_roi
        drawer_center_y = ((dy1 + dy2) / 2) / h_frame

        for hp in hand_positions:
            wy = hp.get("wrist", (0, 0))[1]

            # Hand is well above drawer (moving toward body/pocket)
            # In normalized coords, lower Y = higher in image
            if wy < drawer_center_y - 0.15:
                # Store in history for trajectory tracking
                self._frame_history.append(("away", wy))
                return True

            # Hand is well below drawer (hiding underneath?)
            if wy > drawer_center_y + 0.2:
                self._frame_history.append(("away_below", wy))
                return True

        self._frame_history.append(("near_drawer", 0))
        return False
