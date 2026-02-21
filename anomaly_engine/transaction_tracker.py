"""
Transaction Tracker — real-time per-transaction cash flow monitoring.

When a CASH_SALE POS event arrives, opens a tracking window.
During the window, accumulates note counts from CashCounter.
When the window closes (timeout or drawer close), computes:
  - deposit ratio (notes deposited / total notes)
  - estimated theft amount
  - CASH_SKIMMING alert if threshold exceeded

This module bridges the CashCounter (per-frame) with the
AnomalyDetector (per-event) to detect partial cash theft in real-time.
"""

import time
from collections import deque
from utils.logger import setup_logger

logger = setup_logger("transaction_tracker")


class TransactionTracker:
    """
    Tracks cash flow per transaction and detects real-time skimming.

    Usage:
        tracker = TransactionTracker(config)

        # When POS CASH_SALE arrives:
        tracker.on_pos_event(pos_event)

        # Every video frame (when drawer is open):
        tracker.on_video_frame(cash_count_result)

        # Check for completed transaction results:
        result = tracker.get_completed_result()
    """

    def __init__(self, config: dict):
        cash_cfg = config.get("cash_counting", {})
        self.window_sec = cash_cfg.get("transaction_window_sec", 15)
        self.skimming_ratio = cash_cfg.get("skimming_ratio_threshold", 0.20)
        self.min_theft_amount = cash_cfg.get("min_theft_amount", 50)

        # Active transaction state
        self._active = False
        self._txn_id = None
        self._pos_amount = 0.0
        self._start_time = None

        # Accumulators
        self._total_deposits = 0
        self._total_diverts = 0
        self._total_notes = 0
        self._rupees_deposited = 0
        self._rupees_diverted = 0
        self._deposit_events = 0     # number of frames where deposit happened
        self._divert_events = 0      # number of frames where diversion happened
        self._peak_notes_in_drawer = 0
        self._denomination_log = []

        # Results queue
        self._completed = deque(maxlen=50)

        # History of all tracked transactions
        self.transaction_history = deque(maxlen=200)

        logger.info(
            f"Transaction tracker initialized | "
            f"Window: {self.window_sec}s | "
            f"Skimming threshold: {self.skimming_ratio*100:.0f}% divert ratio | "
            f"Min theft: Rs{self.min_theft_amount}"
        )

    # ------------------------------------------------------------------ #
    #  EVENT HANDLERS
    # ------------------------------------------------------------------ #

    def on_pos_event(self, pos_event: dict):
        """
        Called when a POS event arrives.
        Only CASH_SALE events with amount > 0 trigger tracking.
        """
        event_type = pos_event.get("event_type", "")
        amount = float(pos_event.get("amount", 0))

        if event_type != "CASH_SALE" or amount <= 0:
            return

        # If there's already an active transaction, finalize it first
        if self._active:
            self._finalize("new_txn_started")

        self._active = True
        self._txn_id = pos_event.get("transaction_id", f"TXN-{int(time.time())}")
        self._pos_amount = amount
        self._start_time = time.time()
        self._total_deposits = 0
        self._total_diverts = 0
        self._total_notes = 0
        self._rupees_deposited = 0
        self._rupees_diverted = 0
        self._deposit_events = 0
        self._divert_events = 0
        self._peak_notes_in_drawer = 0
        self._denomination_log = []

        logger.info(
            f"Tracking started: {self._txn_id} | Rs{amount:.2f} | "
            f"Window: {self.window_sec}s"
        )

    def on_video_frame(self, cash_count: dict):
        """
        Called every video frame with CashCounter output.

        Args:
            cash_count: dict from CashCounter.count() with keys:
                notes_in_drawer, notes_in_hand, deposit_event, divert_event
        """
        if not self._active:
            return

        # Accumulate
        notes_drawer = cash_count.get("notes_in_drawer", 0)
        self._peak_notes_in_drawer = max(self._peak_notes_in_drawer, notes_drawer)

        if cash_count.get("deposit_event", False):
            self._deposit_events += 1
            # Count the notes deposited in this frame
            self._total_deposits += max(1, notes_drawer - (self._peak_notes_in_drawer - 1))
            self._total_notes += max(1, notes_drawer - (self._peak_notes_in_drawer - 1))
            self._rupees_deposited += cash_count.get("rupees_deposited_this_frame", 0)

        if cash_count.get("divert_event", False):
            self._divert_events += 1
            hand_notes = cash_count.get("notes_in_hand", 0)
            self._total_diverts += max(1, hand_notes)
            self._total_notes += max(1, hand_notes)
            self._rupees_diverted += cash_count.get("rupees_diverted_this_frame", 0)

        # Log denominations if present
        if "drawer_denominations" in cash_count:
            for d in cash_count["drawer_denominations"]:
                self._denomination_log.append({"denom": d["denomination"], "loc": "drawer"})

        # Check timeout
        elapsed = time.time() - self._start_time
        if elapsed >= self.window_sec:
            self._finalize("timeout")

    def on_drawer_closed(self):
        """
        Called when the drawer state transitions from open to closed.
        This ends the transaction window immediately.
        """
        if self._active:
            self._finalize("drawer_closed")

    # ------------------------------------------------------------------ #
    #  FINALIZE
    # ------------------------------------------------------------------ #

    def _finalize(self, reason: str):
        """
        Close the active transaction and compute results.
        """
        if not self._active:
            return

        total = max(self._total_notes, 1)
        deposit_ratio = self._total_deposits / total
        divert_ratio = self._total_diverts / total

        # ── Choose best estimation method ──
        has_denomination_data = self._rupees_deposited > 0 or self._rupees_diverted > 0

        if has_denomination_data:
            estimated_deposit = self._rupees_deposited
            estimated_theft = self._rupees_diverted
            method = "denomination"
        else:
            estimated_deposit = round(self._pos_amount * deposit_ratio, 2)
            estimated_theft = round(self._pos_amount * divert_ratio, 2)
            method = "ratio"

        # Determine if this is skimming — DUAL THRESHOLD:
        is_skimming = (
            self._total_diverts > 0
            and (
                divert_ratio >= self.skimming_ratio           # ratio check
                or estimated_theft >= self.min_theft_amount   # absolute amount check
            )
        )

        result = {
            "transaction_id": self._txn_id,
            "pos_amount": self._pos_amount,
            "notes_deposited": self._total_deposits,
            "notes_diverted": self._total_diverts,
            "total_notes_seen": self._total_notes,
            "rupees_deposited": self._rupees_deposited,
            "rupees_diverted": self._rupees_diverted,
            "deposit_ratio": round(deposit_ratio, 2),
            "divert_ratio": round(divert_ratio, 2),
            "estimated_deposit": estimated_deposit,
            "estimated_theft": estimated_theft,
            "is_skimming": is_skimming,
            "method": method,
            "close_reason": reason,
            "duration_sec": round(time.time() - self._start_time, 1),
            "timestamp": time.time(),
        }

        self._completed.append(result)
        self.transaction_history.append(result)

        if is_skimming:
            logger.warning(
                f"CASH SKIMMING: {self._txn_id} | "
                f"POS Rs{self._pos_amount:.2f} | "
                f"Deposited ~Rs{estimated_deposit:.2f} | "
                f"THEFT ~Rs{estimated_theft:.2f} | "
                f"Notes: {self._total_deposits} in, {self._total_diverts} diverted"
            )
        else:
            logger.info(
                f"Transaction complete: {self._txn_id} | "
                f"POS Rs{self._pos_amount:.2f} | "
                f"Ratio: {deposit_ratio:.0%} deposited | "
                f"Reason: {reason}"
            )

        # Reset
        self._active = False
        self._txn_id = None
        self._pos_amount = 0.0
        self._start_time = None

    # ------------------------------------------------------------------ #
    #  QUERY
    # ------------------------------------------------------------------ #

    def get_completed_result(self) -> dict | None:
        """
        Pop the next completed transaction result (if any).
        Returns None if no completed transactions in queue.
        """
        if self._completed:
            return self._completed.popleft()
        return None

    def get_all_completed(self) -> list:
        """Drain all completed results."""
        results = list(self._completed)
        self._completed.clear()
        return results

    def is_tracking(self) -> bool:
        """Check if a transaction is currently being tracked."""
        return self._active

    def get_live_status(self) -> dict | None:
        """
        Get the current in-progress transaction status.
        Useful for real-time dashboard display.
        """
        if not self._active:
            return None

        elapsed = time.time() - self._start_time
        total = max(self._total_notes, 1)

        return {
            "transaction_id": self._txn_id,
            "pos_amount": self._pos_amount,
            "notes_deposited": self._total_deposits,
            "notes_diverted": self._total_diverts,
            "total_notes": self._total_notes,
            "deposit_ratio": round(self._total_deposits / total, 2),
            "divert_ratio": round(self._total_diverts / total, 2),
            "estimated_deposit": round(self._pos_amount * (self._total_deposits / total), 2),
            "estimated_theft": round(self._pos_amount * (self._total_diverts / total), 2),
            "elapsed_sec": round(elapsed, 1),
            "remaining_sec": round(max(0, self.window_sec - elapsed), 1),
            "status": "TRACKING",
        }

    def get_recent_skimming_alerts(self, count: int = 10) -> list:
        """Get recent transactions flagged as skimming."""
        return [
            t for t in list(self.transaction_history)[-count:]
            if t.get("is_skimming", False)
        ]

    def get_shift_theft_total(self) -> float:
        """Total estimated theft across all tracked transactions."""
        return sum(
            t["estimated_theft"]
            for t in self.transaction_history
            if t.get("is_skimming", False)
        )
