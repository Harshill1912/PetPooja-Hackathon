"""
Event Correlator — the core brain of the theft detection system.

Cross-references video events with POS events using temporal alignment.
Produces correlated event bundles for the anomaly detector to evaluate.

Also forwards CASH_SALE POS events to the TransactionTracker and feeds
per-frame CashCounter results to detect real-time cash skimming.
"""

import time
from queue import Queue, Empty
from collections import deque
from utils.logger import setup_logger

logger = setup_logger("correlator")


class EventCorrelator:
    """
    Matches video events <-> POS events by timestamp.
    Uses sliding-window buffers with configurable temporal tolerance.

    Optionally integrates with TransactionTracker for per-transaction
    cash skimming detection.
    """

    def __init__(self, config: dict, video_queue: Queue, pos_queue: Queue,
                 transaction_tracker=None):
        self.video_queue = video_queue
        self.pos_queue = pos_queue
        self.tolerance_ms = config["detection"]["temporal_tolerance_ms"]
        self.transaction_tracker = transaction_tracker

        # Sliding-window buffers
        self.video_buffer = deque(maxlen=300)   # ~10s at 30fps
        self.pos_buffer = deque(maxlen=100)

        # Track drawer state for close-detection
        self._prev_drawer_state = "closed"

        logger.info(
            f"Event correlator initialized. "
            f"Temporal tolerance: +/-{self.tolerance_ms}ms | "
            f"Transaction tracker: {'ENABLED' if transaction_tracker else 'DISABLED'}"
        )

    def _drain_queues(self):
        """Move all pending events from queues into buffers."""
        while True:
            try:
                self.video_buffer.append(self.video_queue.get_nowait())
            except Empty:
                break

        while True:
            try:
                pos_event = self.pos_queue.get_nowait()
                self.pos_buffer.append(pos_event)

                # Forward CASH_SALE events to transaction tracker
                if self.transaction_tracker:
                    event_type = pos_event.get("event_type", "")
                    if event_type == "CASH_SALE":
                        self.transaction_tracker.on_pos_event(pos_event)
            except Empty:
                break

    def get_next_correlated_event(self, timeout: float = 0.5):
        """
        Get the next correlated event bundle.

        Returns:
            dict or None:
                {
                    "video_event": {...},
                    "matching_pos_events": [...],
                    "has_pos_match": bool,
                    "temporal_gap_ms": float or None,
                    "cash_count": dict or None,
                }
        """
        time.sleep(timeout)
        self._drain_queues()

        if not self.video_buffer:
            return None

        # Process the oldest unprocessed video event
        video_event = self.video_buffer.popleft()
        v_ts = video_event["timestamp_ms"]

        # ── Feed cash counter data to transaction tracker ──
        cash_count = video_event.get("cash_count")
        if cash_count and self.transaction_tracker:
            self.transaction_tracker.on_video_frame(cash_count)

        # ── Detect drawer close → notify tracker ──
        drawer = video_event.get("drawer", {})
        current_drawer = drawer.get("state", "closed")
        if self._prev_drawer_state == "open" and current_drawer == "closed":
            if self.transaction_tracker:
                self.transaction_tracker.on_drawer_closed()
        self._prev_drawer_state = current_drawer

        action = video_event.get("action") or {}

        is_drawer_event = (
            drawer.get("state_changed", False) or
            drawer.get("state") == "open"
        )
        is_suspicious_action = action.get("suspicion_score", 0) >= 0.5

        if not is_drawer_event and not is_suspicious_action:
            return None  # Skip non-interesting frames

        # ── Find matching POS events within temporal tolerance ──
        matching_pos = []
        min_gap = None

        for pos_event in self.pos_buffer:
            gap = abs(v_ts - pos_event["timestamp_ms"])
            if gap <= self.tolerance_ms:
                matching_pos.append(pos_event)
                if min_gap is None or gap < min_gap:
                    min_gap = gap

        correlated = {
            "video_event": video_event,
            "matching_pos_events": matching_pos,
            "has_pos_match": len(matching_pos) > 0,
            "temporal_gap_ms": min_gap,
            "cash_count": cash_count,
        }

        if is_drawer_event:
            logger.debug(
                f"Correlated: drawer={drawer.get('state')}, "
                f"pos_match={correlated['has_pos_match']}, "
                f"gap={min_gap}"
            )

        return correlated
