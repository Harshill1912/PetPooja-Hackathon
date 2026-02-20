"""
Parses POS (Point of Sale) transaction logs from CSV files.

Expected CSV format:
  timestamp, event_type, transaction_id, amount, biller_id

Event types:
  - CASH_SALE   : A cash transaction was completed
  - DRAWER_OPEN : Drawer opened for non-sale reason (e.g., change)
  - SHIFT_END   : Shift change — authorized drawer access
  - DAY_END     : End of business day — authorized drawer access
"""

import os
import pandas as pd
from utils.logger import setup_logger

logger = setup_logger("pos_log_parser")


class POSLogParser:
    """Reads and parses POS transaction logs with millisecond timestamps."""

    AUTHORIZED_EVENTS = {"CASH_SALE", "DRAWER_OPEN", "SHIFT_END", "DAY_END"}

    def __init__(self, pos_config: dict):
        self.log_file = pos_config["log_file"]
        self.ts_format = pos_config["timestamp_format"]
        self._last_read_index = 0

        if not os.path.exists(self.log_file):
            logger.warning(f"POS log file not found: {self.log_file}")

    def load_all(self) -> pd.DataFrame:
        """Load entire POS log file into a DataFrame."""
        if not os.path.exists(self.log_file):
            return pd.DataFrame(columns=[
                "timestamp", "event_type", "transaction_id", "amount",
                "biller_id", "timestamp_ms"
            ])

        df = pd.read_csv(self.log_file, parse_dates=["timestamp"])
        df["timestamp_ms"] = df["timestamp"].apply(
            lambda t: t.timestamp() * 1000
        )
        return df

    def get_new_events(self) -> list:
        """
        Incremental read — returns only rows added since last read.

        Returns:
            list of event dicts.
        """
        if not os.path.exists(self.log_file):
            return []

        df = pd.read_csv(self.log_file, parse_dates=["timestamp"])
        new_rows = df.iloc[self._last_read_index:]
        self._last_read_index = len(df)

        events = []
        for _, row in new_rows.iterrows():
            events.append({
                "timestamp_ms": row["timestamp"].timestamp() * 1000,
                "event_type": row["event_type"],
                "transaction_id": row.get("transaction_id", ""),
                "amount": row.get("amount", 0),
                "biller_id": row.get("biller_id", ""),
            })

        if events:
            logger.info(f"Parsed {len(events)} new POS event(s).")
        return events

    def get_events_in_window(self, center_ms: float, window_ms: float = 5000) -> list:
        """
        Return POS events within ±window_ms of a given timestamp.

        Args:
            center_ms: Center timestamp in epoch milliseconds.
            window_ms: Half-width of the time window.

        Returns:
            list of matching event dicts.
        """
        df = self.load_all()
        if df.empty:
            return []

        mask = (
            (df["timestamp_ms"] >= center_ms - window_ms) &
            (df["timestamp_ms"] <= center_ms + window_ms)
        )
        return df[mask].to_dict("records")

    def is_authorized_event(self, event_type: str) -> bool:
        """Check if an event type is an authorized drawer-open trigger."""
        return event_type in self.AUTHORIZED_EVENTS
