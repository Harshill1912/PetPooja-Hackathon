"""
Real-time POS event listener.
Polls the POS log file for new entries and pushes them to an event queue.
"""

import time
from queue import Queue
from pos_integration.log_parser import POSLogParser
from utils.logger import setup_logger

logger = setup_logger("pos_event_stream")


class POSEventStream:
    """Continuously watches POS logs and emits new events."""

    def __init__(self, pos_config: dict, event_queue: Queue):
        self.parser = POSLogParser(pos_config)
        self.event_queue = event_queue
        self.poll_interval = pos_config.get("poll_interval_ms", 100) / 1000.0
        self._running = False

        # Set initial baseline so we only get new events
        initial_df = self.parser.load_all()
        self.parser._last_read_index = len(initial_df)
        logger.info(
            f"POS event stream initialized. "
            f"Baseline: {len(initial_df)} existing events. "
            f"Poll interval: {self.poll_interval * 1000:.0f}ms"
        )

    def start_listening(self):
        """
        Blocking loop — poll the POS log file and push new events.
        Run this in a separate thread.
        """
        self._running = True
        logger.info("POS event stream listening started.")

        while self._running:
            try:
                new_events = self.parser.get_new_events()
                for event in new_events:
                    self.event_queue.put(event)
                    logger.debug(
                        f"POS event queued: {event['event_type']} "
                        f"(txn={event.get('transaction_id', 'N/A')})"
                    )
            except Exception as e:
                logger.error(f"Error polling POS log: {e}")

            time.sleep(self.poll_interval)

    def stop(self):
        """Stop the listening loop."""
        self._running = False
        logger.info("POS event stream stopped.")
