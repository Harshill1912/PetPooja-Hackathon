"""
PetPooja — Live Cash Detection Tester
======================================
Test the cash skimming detection system with your webcam.

Usage:
    python live_test.py

Controls:
    STEP 1: Draw DRAWER ROI
      - Click & drag on the video to draw a green rectangle around your drawer/desk area
      - Press ENTER to confirm

    STEP 2: Live Detection
      - Put notes INTO the green ROI  → they appear as GREEN boxes (deposited)
      - Take notes AWAY from the ROI  → they appear as RED boxes (diverted)

    Keyboard:
      1-6  = Simulate POS cash sale (1=Rs100, 2=Rs200, 3=Rs300, 4=Rs400, 5=Rs500, 6=Rs1000)
      r    = Reset all counters
      d    = Toggle drawer state (open/closed)
      q    = Quit

What you'll see:
    - Green boxes around detected notes in drawer
    - Red boxes around notes outside drawer
    - Live counter: notes in / notes out / Rs deposited / Rs diverted
    - SKIMMING ALERT banner when theft ratio exceeds threshold
"""

import cv2
import numpy as np
import time
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Denomination colours for overlay ──
DENOM_COLOURS_BGR = {
    10:  (60, 94, 139),    # Brown
    20:  (66, 179, 124),   # Green
    50:  (243, 150, 33),   # Blue
    100: (216, 147, 206),  # Lavender
    200: (0, 214, 255),    # Yellow
    500: (174, 164, 144),  # Grey
}


class LiveTester:
    """Interactive live cash detection tester."""

    def __init__(self):
        self.cap = None
        self.drawer_roi = None       # [x1, y1, x2, y2]
        self.drawing = False
        self.ix, self.iy = 0, 0
        self.frame_w, self.frame_h = 0, 0

        # Detection state
        self.drawer_open = True
        self.prev_drawer_notes = 0
        self.prev_outside_notes = 0
        self.total_deposited = 0
        self.total_diverted = 0
        self.rupees_deposited = 0
        self.rupees_diverted = 0
        self.denomination_log = []

        # Transaction state
        self.active_txn = None
        self.txn_start = None
        self.txn_window = 15  # seconds
        self.txn_count = 0
        self.skimming_alerts = []

        # Detection params — STRICT to avoid false positives
        self.min_note_area = 2500          # real notes at arm's length are at least this
        self.max_note_area_ratio = 0.40    # note can't be >40% of the ROI
        self.note_aspect_range = (1.6, 3.0)  # Indian notes ≈ 2.2:1
        self.min_solidity = 0.75           # must be a solid rectangle
        self.min_extent = 0.55             # contour must fill its bounding rect
        self.min_colour_confidence = 0.12  # reject if colour match < 12%

    # ────────────────────────────────────────
    # MOUSE CALLBACK for ROI selection
    # ────────────────────────────────────────
    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.ix, self.iy = x, y
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            pass  # Drawing handled in main loop
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            x1 = min(self.ix, x)
            y1 = min(self.iy, y)
            x2 = max(self.ix, x)
            y2 = max(self.iy, y)
            if (x2 - x1) > 30 and (y2 - y1) > 30:
                self.drawer_roi = [x1, y1, x2, y2]

    # ────────────────────────────────────────
    # ROI SELECTION PHASE
    # ────────────────────────────────────────
    def select_roi(self):
        """Let user draw the drawer ROI on the webcam feed."""
        print("\n" + "=" * 60)
        print("  STEP 1: Draw the DRAWER area")
        print("  Click & drag to draw a rectangle around your drawer/desk")
        print("  Press ENTER when done, ESC to quit")
        print("=" * 60 + "\n")

        cv2.namedWindow("PetPooja - Select Drawer ROI")
        cv2.setMouseCallback("PetPooja - Select Drawer ROI", self._mouse_callback)

        temp_roi = None
        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue

            display = frame.copy()
            self.frame_h, self.frame_w = frame.shape[:2]

            # Draw instruction text
            cv2.rectangle(display, (0, 0), (self.frame_w, 60), (0, 0, 0), -1)
            cv2.putText(display, "DRAW a rectangle around your DRAWER area, then press ENTER",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1, cv2.LINE_AA)
            cv2.putText(display, "Click & drag with mouse  |  ESC = quit",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

            # Show current drawing
            if self.drawing:
                cv2.rectangle(display, (self.ix, self.iy),
                              (cv2.getWindowProperty("PetPooja - Select Drawer ROI", cv2.WND_PROP_VISIBLE) and
                               self.ix, self.iy),
                              (0, 255, 0), 2)

            # Show confirmed ROI
            if self.drawer_roi:
                x1, y1, x2, y2 = self.drawer_roi
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(display, "DRAWER ROI", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(display, f"[{x1},{y1},{x2},{y2}]", (x1, y2 + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)

            cv2.imshow("PetPooja - Select Drawer ROI", display)

            key = cv2.waitKey(30) & 0xFF
            if key == 27:  # ESC
                return False
            elif key == 13:  # ENTER
                if self.drawer_roi:
                    cv2.destroyWindow("PetPooja - Select Drawer ROI")
                    return True
                else:
                    print("  [!] Draw a rectangle first!")

        return False

    # ────────────────────────────────────────
    # NOTE DETECTION
    # ────────────────────────────────────────
    def detect_notes(self, frame, roi_crop, roi_offset=(0, 0)):
        """
        Detect rectangular note-like objects in a cropped region.
        Uses STRICT filtering to avoid false positives from people/objects.
        Returns list of {"bbox": (x,y,w,h), "denomination": int, ...}
        """
        if roi_crop.size == 0:
            return []

        gray = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2HSV)
        roi_h, roi_w = roi_crop.shape[:2]
        roi_area = roi_h * roi_w

        if roi_area < 500:
            return []

        # ── Step 1: Edge detection with moderate thresholds ──
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 120)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2))
        edges = cv2.dilate(edges, kernel, iterations=1)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        notes = []

        for contour in contours:
            area = cv2.contourArea(contour)

            # ── Filter 1: Area bounds ──
            if area < self.min_note_area:
                continue
            area_ratio = area / roi_area
            if area_ratio > self.max_note_area_ratio:
                continue  # too large — probably background

            # ── Filter 2: Must be very rectangular (4 corners) ──
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.03 * peri, True)
            if len(approx) < 4 or len(approx) > 6:
                continue  # notes are rectangles (4 corners, allow slight noise)

            bx, by, bw, bh = cv2.boundingRect(contour)
            if bh == 0 or bw == 0:
                continue

            # ── Filter 3: Aspect ratio (Indian notes ~2.2:1) ──
            aspect = max(bw, bh) / min(bw, bh)
            if not (self.note_aspect_range[0] <= aspect <= self.note_aspect_range[1]):
                continue

            # ── Filter 4: Solidity (contour area / convex hull area) ──
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            if solidity < self.min_solidity:
                continue  # jagged/irregular = not a note

            # ── Filter 5: Extent (contour area / bounding rect area) ──
            rect_area = bw * bh
            extent = area / rect_area if rect_area > 0 else 0
            if extent < self.min_extent:
                continue  # must fill most of its bounding box

            # ── Filter 6: Reject skin-coloured / person-like detections ──
            sample_hsv = hsv[by:by + bh, bx:bx + bw]
            if sample_hsv.size > 0:
                avg_s = np.mean(sample_hsv[:, :, 1])
                avg_v = np.mean(sample_hsv[:, :, 2])
                # Skin is typically low-saturation warm tone; walls/ceiling are very low sat
                # Real currency notes have noticeable colour saturation
                if avg_s < 20 and avg_v > 150:
                    continue  # likely a white/grey wall or ceiling
                # Check for skin colour (H:0-25, S:30-170, V:80-255)
                skin_mask = cv2.inRange(
                    sample_hsv,
                    np.array([0, 30, 80]),
                    np.array([25, 170, 255])
                )
                skin_ratio = cv2.countNonZero(skin_mask) / max(sample_hsv.shape[0] * sample_hsv.shape[1], 1)
                if skin_ratio > 0.5:
                    continue  # more than 50% skin → it's a hand/face, not a note

            # ── Filter 7: Colour-based denomination (with confidence) ──
            denom, colour_conf = self._guess_denomination_colour(hsv, bx, by, bw, bh)
            if colour_conf < self.min_colour_confidence:
                continue  # doesn't look like any known currency colour

            notes.append({
                "bbox": (bx + roi_offset[0], by + roi_offset[1], bw, bh),
                "bbox_local": (bx, by, bw, bh),
                "denomination": denom,
                "area": area,
                "confidence": colour_conf,
            })

        return notes

    def _guess_denomination_colour(self, hsv_roi, bx, by, bw, bh):
        """
        Sample centre of note, match to Indian currency colours.
        Returns (denomination, confidence) where confidence is 0-1.
        """
        cx1 = bx + bw // 4
        cy1 = by + bh // 4
        cx2 = bx + 3 * bw // 4
        cy2 = by + 3 * bh // 4
        sample = hsv_roi[cy1:cy2, cx1:cx2]

        if sample.size == 0:
            return 100, 0.0

        # Tighter HSV ranges for Indian currency (2023+ new series)
        DENOM_HSV = {
            500: (np.array([0, 0, 100]),    np.array([18, 50, 195])),    # Stone grey
            200: (np.array([8, 100, 160]),  np.array([25, 255, 255])),   # Bright orange
            100: (np.array([100, 35, 130]), np.array([140, 110, 230])),  # Lavender/blue
            50:  (np.array([95, 90, 130]),  np.array([125, 255, 255])),  # Fluorescent blue
            20:  (np.array([25, 80, 100]),  np.array([42, 200, 225])),   # Yellow-green
            10:  (np.array([5, 65, 85]),    np.array([18, 175, 175])),   # Chocolate brown
        }

        best_denom = 100
        best_score = 0.0

        for denom, (lower, upper) in DENOM_HSV.items():
            mask = cv2.inRange(sample, lower, upper)
            score = cv2.countNonZero(mask) / max(sample.shape[0] * sample.shape[1], 1)
            if score > best_score:
                best_score = score
                best_denom = denom

        return best_denom, best_score

    # ────────────────────────────────────────
    # SIMULATE POS TRANSACTION
    # ────────────────────────────────────────
    def start_transaction(self, amount: float):
        """Simulate a POS cash sale event."""
        self.txn_count += 1
        self.active_txn = {
            "id": f"TXN-{self.txn_count:04d}",
            "amount": amount,
        }
        self.txn_start = time.time()
        self.total_deposited = 0
        self.total_diverted = 0
        self.rupees_deposited = 0
        self.rupees_diverted = 0
        self.denomination_log = []
        self.prev_drawer_notes = 0
        self.prev_outside_notes = 0
        print(f"\n  [POS] Transaction {self.active_txn['id']} = Rs {amount:.0f}")
        print(f"        Tracking for {self.txn_window}s — put notes in drawer now!")

    def finalize_transaction(self):
        """End tracking window and compute result."""
        if not self.active_txn:
            return None

        total = max(self.total_deposited + self.total_diverted, 1)
        deposit_ratio = self.total_deposited / total
        divert_ratio = self.total_diverted / total
        pos_amount = self.active_txn["amount"]

        # Use denomination amounts if we have them, otherwise ratio
        if self.rupees_deposited > 0 or self.rupees_diverted > 0:
            est_deposit = self.rupees_deposited
            est_theft = self.rupees_diverted
            method = "DENOMINATION"
        else:
            est_deposit = round(pos_amount * deposit_ratio, 2)
            est_theft = round(pos_amount * divert_ratio, 2)
            method = "RATIO"

        is_skimming = (
            self.total_diverted > 0
            and (divert_ratio >= 0.20 or est_theft >= 50)
        )

        result = {
            "txn_id": self.active_txn["id"],
            "pos_amount": pos_amount,
            "notes_in": self.total_deposited,
            "notes_out": self.total_diverted,
            "rupees_in": self.rupees_deposited,
            "rupees_out": self.rupees_diverted,
            "est_deposit": est_deposit,
            "est_theft": est_theft,
            "deposit_ratio": deposit_ratio,
            "divert_ratio": divert_ratio,
            "is_skimming": is_skimming,
            "method": method,
            "denominations": list(self.denomination_log),
        }

        if is_skimming:
            self.skimming_alerts.append(result)
            print(f"\n  !!! SKIMMING ALERT [{method}] !!!")
            print(f"      POS = Rs {pos_amount:.0f}")
            print(f"      Deposited = Rs {est_deposit:.0f} ({self.total_deposited} notes)")
            print(f"      STOLEN    = Rs {est_theft:.0f} ({self.total_diverted} notes)")
        else:
            print(f"\n  [OK] Transaction complete")
            print(f"      POS = Rs {pos_amount:.0f}")
            print(f"      Deposited = Rs {est_deposit:.0f} ({self.total_deposited} notes)")

        self.active_txn = None
        self.txn_start = None
        return result

    # ────────────────────────────────────────
    # DRAW OVERLAYS
    # ────────────────────────────────────────
    def draw_overlays(self, frame, drawer_notes, outside_notes):
        """Draw all detection overlays on the frame."""
        h, w = frame.shape[:2]

        # ── Draw drawer ROI ──
        x1, y1, x2, y2 = self.drawer_roi
        roi_colour = (0, 255, 0) if self.drawer_open else (0, 0, 200)
        cv2.rectangle(frame, (x1, y1), (x2, y2), roi_colour, 2)
        state_text = "DRAWER: OPEN" if self.drawer_open else "DRAWER: CLOSED"
        cv2.putText(frame, state_text, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, roi_colour, 2, cv2.LINE_AA)

        # ── Draw detected notes IN drawer (GREEN) ──
        for note in drawer_notes:
            bx, by, bw, bh = note["bbox"]
            denom = note["denomination"]
            colour = DENOM_COLOURS_BGR.get(denom, (0, 255, 0))
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 220, 0), 2)
            cv2.putText(frame, f"Rs{denom}", (bx, by - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2, cv2.LINE_AA)

        # ── Draw detected notes OUTSIDE drawer (RED) ──
        for note in outside_notes:
            bx, by, bw, bh = note["bbox"]
            denom = note["denomination"]
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
            cv2.putText(frame, f"Rs{denom} DIVERTED!", (bx, by - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)

        # ── Top-left: Live counters panel ──
        panel_h = 210 if self.active_txn else 150
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (320, panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        y = 22
        cv2.putText(frame, "PetPooja Live Cash Tester", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA)
        y += 28

        cv2.putText(frame, f"Notes in drawer:  {len(drawer_notes)}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1, cv2.LINE_AA)
        y += 22
        cv2.putText(frame, f"Notes outside:    {len(outside_notes)}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255) if outside_notes else (120, 120, 120), 1, cv2.LINE_AA)
        y += 22

        drawer_rs = sum(n["denomination"] for n in drawer_notes)
        outside_rs = sum(n["denomination"] for n in outside_notes)
        cv2.putText(frame, f"Rs in drawer:  Rs {drawer_rs}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1, cv2.LINE_AA)
        y += 22
        cv2.putText(frame, f"Rs outside:    Rs {outside_rs}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255) if outside_rs > 0 else (120, 120, 120), 1, cv2.LINE_AA)
        y += 22

        # ── Transaction tracking ──
        if self.active_txn:
            elapsed = time.time() - self.txn_start
            remaining = max(0, self.txn_window - elapsed)
            pct = min(elapsed / self.txn_window, 1.0)

            y += 5
            cv2.line(frame, (10, y), (310, y), (50, 50, 50), 2)
            cv2.line(frame, (10, y), (10 + int(300 * pct), y), (0, 200, 255), 2)
            y += 16

            cv2.putText(frame, f"TXN: {self.active_txn['id']} | Rs {self.active_txn['amount']:.0f}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 200, 255), 1, cv2.LINE_AA)
            y += 20
            cv2.putText(frame, f"Deposited: {self.total_deposited} notes (Rs {self.rupees_deposited})",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA)
            y += 18
            cv2.putText(frame, f"Diverted:  {self.total_diverted} notes (Rs {self.rupees_diverted})",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (0, 0, 255) if self.total_diverted > 0 else (120, 120, 120), 1, cv2.LINE_AA)
            y += 18
            cv2.putText(frame, f"Time left: {remaining:.0f}s",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1, cv2.LINE_AA)

        # ── Top-right: Controls ──
        ctrl_lines = [
            "1-6: POS Sale (1=Rs100...6=Rs1000)",
            "d: toggle drawer  |  r: reset",
            "q: quit",
        ]
        for i, line in enumerate(ctrl_lines):
            cv2.putText(frame, line, (w - 340, 22 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1, cv2.LINE_AA)

        # ── SKIMMING ALERT BANNER ──
        if self.skimming_alerts:
            last = self.skimming_alerts[-1]
            banner_age = time.time() - (self.skimming_alerts[-1].get("_time", 0) if "_time" in last else 0)
            # Show banner for all recent alerts
            cv2.rectangle(frame, (0, h - 55), (w, h), (0, 0, 200), -1)
            txt = f"SKIMMING: {last['txn_id']} | POS Rs{last['pos_amount']:.0f} | Stolen Rs{last['est_theft']:.0f} ({last['notes_out']} notes)"
            cv2.putText(frame, txt, (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Total alerts: {len(self.skimming_alerts)}", (w - 200, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 255), 1, cv2.LINE_AA)

        return frame

    # ────────────────────────────────────────
    # MAIN LOOP
    # ────────────────────────────────────────
    def run(self):
        """Main entry point."""
        print("\n" + "=" * 60)
        print("  PetPooja — Live Cash Detection Tester")
        print("=" * 60)

        # Open webcam
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("  [ERROR] Cannot open webcam!")
            print("  Make sure camera is connected and not used by another app.")
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        print("  [OK] Webcam opened.")

        # Step 1: Select ROI
        if not self.select_roi():
            print("  Cancelled.")
            self.cap.release()
            cv2.destroyAllWindows()
            return

        print(f"\n  [OK] Drawer ROI set: {self.drawer_roi}")
        print("\n" + "=" * 60)
        print("  STEP 2: LIVE DETECTION")
        print("  Put notes in/out of the drawer area")
        print("  Press 1-6 to simulate a POS cash sale:")
        print("    1=Rs100  2=Rs200  3=Rs300  4=Rs400  5=Rs500  6=Rs1000")
        print("  Press 'd' to toggle drawer open/closed")
        print("  Press 'r' to reset  |  'q' to quit")
        print("=" * 60 + "\n")

        cv2.namedWindow("PetPooja - Live Cash Detection", cv2.WINDOW_NORMAL)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue

            x1, y1, x2, y2 = self.drawer_roi
            h, w = frame.shape[:2]

            # ── Detect notes inside drawer ROI ──
            drawer_crop = frame[y1:y2, x1:x2]
            drawer_notes = self.detect_notes(frame, drawer_crop, roi_offset=(x1, y1))

            # ── Detect notes outside drawer (only in a NARROW band around ROI) ──
            # Only scan a tight 80px border around the drawer to avoid picking
            # up people, furniture, walls, fans, etc.
            SCAN_MARGIN = 80
            outside_notes = []

            # Above drawer
            if y1 > 30:
                top = max(0, y1 - SCAN_MARGIN)
                crop = frame[top:y1, x1:x2]
                outside_notes.extend(
                    self.detect_notes(frame, crop, roi_offset=(x1, top))
                )
            # Below drawer
            if y2 < h - 30:
                bot = min(h, y2 + SCAN_MARGIN)
                crop = frame[y2:bot, x1:x2]
                outside_notes.extend(
                    self.detect_notes(frame, crop, roi_offset=(x1, y2))
                )
            # Left of drawer
            if x1 > 30:
                left = max(0, x1 - SCAN_MARGIN)
                crop = frame[y1:y2, left:x1]
                outside_notes.extend(
                    self.detect_notes(frame, crop, roi_offset=(left, y1))
                )
            # Right of drawer
            if x2 < w - 30:
                right = min(w, x2 + SCAN_MARGIN)
                crop = frame[y1:y2, x2:right]
                outside_notes.extend(
                    self.detect_notes(frame, crop, roi_offset=(x2, y1))
                )

            # ── Track deposits/diversions during active transaction ──
            if self.active_txn and self.drawer_open:
                curr_drawer = len(drawer_notes)
                curr_outside = len(outside_notes)

                # New notes deposited
                if curr_drawer > self.prev_drawer_notes:
                    new = curr_drawer - self.prev_drawer_notes
                    self.total_deposited += new
                    # Sum denomination of new notes
                    new_notes = drawer_notes[self.prev_drawer_notes:]
                    for n in new_notes:
                        self.rupees_deposited += n["denomination"]
                        self.denomination_log.append({
                            "denomination": n["denomination"],
                            "location": "drawer",
                        })

                # Notes taken away (diverted)
                if curr_outside > self.prev_outside_notes:
                    new = curr_outside - self.prev_outside_notes
                    self.total_diverted += new
                    new_notes = outside_notes[self.prev_outside_notes:]
                    for n in new_notes:
                        self.rupees_diverted += n["denomination"]
                        self.denomination_log.append({
                            "denomination": n["denomination"],
                            "location": "diverted",
                        })

                self.prev_drawer_notes = curr_drawer
                self.prev_outside_notes = curr_outside

                # Check timeout
                elapsed = time.time() - self.txn_start
                if elapsed >= self.txn_window:
                    self.finalize_transaction()

            # ── Draw everything ──
            display = self.draw_overlays(frame, drawer_notes, outside_notes)

            cv2.imshow("PetPooja - Live Cash Detection", display)

            # ── Keyboard input ──
            key = cv2.waitKey(30) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('1'):
                self.start_transaction(100)
            elif key == ord('2'):
                self.start_transaction(200)
            elif key == ord('3'):
                self.start_transaction(300)
            elif key == ord('4'):
                self.start_transaction(400)
            elif key == ord('5'):
                self.start_transaction(500)
            elif key == ord('6'):
                self.start_transaction(1000)
            elif key == ord('d'):
                self.drawer_open = not self.drawer_open
                state = "OPEN" if self.drawer_open else "CLOSED"
                print(f"  [DRAWER] {state}")
                if not self.drawer_open and self.active_txn:
                    self.finalize_transaction()
            elif key == ord('r'):
                self.total_deposited = 0
                self.total_diverted = 0
                self.rupees_deposited = 0
                self.rupees_diverted = 0
                self.denomination_log = []
                self.skimming_alerts = []
                self.active_txn = None
                self.txn_start = None
                self.prev_drawer_notes = 0
                self.prev_outside_notes = 0
                print("  [RESET] All counters cleared.")

        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        print("\n  Goodbye!")


if __name__ == "__main__":
    tester = LiveTester()
    tester.run()
