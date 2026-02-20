"""
Event Correlator — the core brain of the theft detection system.

Cross-references video events with POS events using temporal alignment.
Produces correlated event bundles for the anomaly detector to evaluate.
"""

import time
from queue import Queue, Empty
from collections import deque
from utils.logger import setup_logger

logger = setup_logger("correlator")


class EventCorrelator:
    """
    Matches video events ↔ POS events by timestamp.
    Uses sliding-window buffers with configurable temporal tolerance.
    """

    def __init__(self, config: dict, video_queue: Queue, pos_queue: Queue):
        self.video_queue = video_queue
        self.pos_queue = pos_queue
        self.tolerance_ms = config["detection"]["temporal_tolerance_ms"]

        # Sliding-window buffers
        self.video_buffer = deque(maxlen=300)   # ~10s at 30fps
        self.pos_buffer = deque(maxlen=100)

        logger.info(
            f"Event correlator initialized. "
            f"Temporal tolerance: ±{self.tolerance_ms}ms"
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
                self.pos_buffer.append(self.pos_queue.get_nowait())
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
                }
        """
        time.sleep(timeout)
        self._drain_queues()

        if not self.video_buffer:
            return None

        # Process the oldest unprocessed video event
        video_event = self.video_buffer.popleft()
        v_ts = video_event["timestamp_ms"]

        # ── Decide if this event is worth correlating ──
        drawer = video_event.get("drawer", {})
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
        }

        if is_drawer_event:
            logger.debug(
                f"Correlated: drawer={drawer.get('state')}, "
                f"pos_match={correlated['has_pos_match']}, "
                f"gap={min_gap}"
            )

        return correlated
