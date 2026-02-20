"""
Petty Cash Manager
==================
Tracks legitimate cash removals during a shift.

Each entry: timestamp, amount, reason, cashier_id, shift_id
Stored in CSV for a full audit trail.

Usage:
    mgr = PettyCashManager()
    mgr.add_entry("SH-001", "B001", 50.0, "Milk / Tea / Snacks", "Morning tea")
    total = mgr.get_shift_total("SH-001")
"""

import os
import csv
import time
from datetime import datetime
from utils.logger import setup_logger

logger = setup_logger("petty_cash")

DATA_DIR = "data"
STORE_FILE = os.path.join(DATA_DIR, "petty_cash_log.csv")
FIELDS = ["timestamp", "timestamp_ms", "shift_id", "cashier_id",
          "amount", "reason", "note"]


class PettyCashManager:
    """Manages petty cash entries for shifts."""

    def __init__(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        if not os.path.exists(STORE_FILE):
            with open(STORE_FILE, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writeheader()
            logger.info(f"Created petty cash log: {STORE_FILE}")

    # ------------------------------------------------------------------ #
    #  WRITE
    # ------------------------------------------------------------------ #
    def add_entry(self, shift_id: str, cashier_id: str,
                  amount: float, reason: str, note: str = "") -> dict:
        """
        Record a petty cash removal.

        Args:
            shift_id:   Current shift identifier (e.g. "SH-A1B2C3D4")
            cashier_id: Who removed the cash
            amount:     Amount removed (positive number, Rs)
            reason:     Category from the dropdown
            note:       Optional free-text explanation

        Returns:
            The recorded entry dict.
        """
        now = datetime.now()
        entry = {
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S.%f"),
            "timestamp_ms": now.timestamp() * 1000,
            "shift_id": shift_id,
            "cashier_id": cashier_id,
            "amount": round(abs(amount), 2),
            "reason": reason,
            "note": note,
        }

        with open(STORE_FILE, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(entry)

        logger.info(f"Petty cash recorded: Rs{entry['amount']:.2f} | "
                    f"{reason} | Shift={shift_id} | Cashier={cashier_id}")
        return entry

    # ------------------------------------------------------------------ #
    #  READ
    # ------------------------------------------------------------------ #
    def get_shift_entries(self, shift_id: str) -> list:
        """Get all petty cash entries for a given shift."""
        entries = []
        if not os.path.exists(STORE_FILE):
            return entries
        with open(STORE_FILE, "r") as f:
            for row in csv.DictReader(f):
                if row["shift_id"] == shift_id:
                    row["amount"] = float(row["amount"])
                    row["timestamp_ms"] = float(row["timestamp_ms"])
                    entries.append(row)
        return entries

    def get_shift_total(self, shift_id: str) -> float:
        """Total petty cash amount for a shift."""
        return sum(e["amount"] for e in self.get_shift_entries(shift_id))

    def get_all_entries(self) -> list:
        """Return every petty cash entry ever recorded."""
        entries = []
        if not os.path.exists(STORE_FILE):
            return entries
        with open(STORE_FILE, "r") as f:
            for row in csv.DictReader(f):
                row["amount"] = float(row["amount"])
                row["timestamp_ms"] = float(row["timestamp_ms"])
                entries.append(row)
        return entries

    # ------------------------------------------------------------------ #
    #  VALIDATION  (cross-check with video)
    # ------------------------------------------------------------------ #
    def has_recent_entry(self, shift_id: str, within_ms: float = 120000) -> bool:
        """
        Check if a petty cash entry exists within the last `within_ms` ms.
        Used to cross-validate video-detected cash removals.

        Args:
            shift_id:  Active shift
            within_ms: Lookback window in milliseconds (default 2 min)

        Returns:
            True if a petty cash entry was logged recently.
        """
        now_ms = time.time() * 1000
        for entry in reversed(self.get_shift_entries(shift_id)):
            if now_ms - entry["timestamp_ms"] <= within_ms:
                return True
        return False

    def find_entry_near(self, shift_id: str, target_ms: float,
                        window_ms: float = 120000) -> dict | None:
        """
        Find a petty cash entry closest to a given timestamp.

        Returns:
            The entry dict if found within window, else None.
        """
        best = None
        best_gap = float("inf")
        for entry in self.get_shift_entries(shift_id):
            gap = abs(entry["timestamp_ms"] - target_ms)
            if gap <= window_ms and gap < best_gap:
                best_gap = gap
                best = entry
        return best
