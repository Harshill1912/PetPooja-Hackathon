"""
Shift Manager
=============
Tracks shift lifecycle and cashier assignments.

  start_shift(cashier_id)  ->  shift runs  ->  end_shift(actual_cash, ...)

Shift history is persisted to data/shift_history.csv for audit and
repeat-offender tracking.
"""

import os
import csv
import uuid
from datetime import datetime
from utils.logger import setup_logger

logger = setup_logger("shift_manager")

DATA_DIR = "data"
HISTORY_FILE = os.path.join(DATA_DIR, "shift_history.csv")
FIELDS = [
    "shift_id", "cashier_id", "start_time", "end_time",
    "opening_cash", "closing_cash_actual", "total_cash_sales",
    "total_petty_cash", "expected_cash", "difference", "status",
]


class ShiftManager:
    """Manages shift start/end and cashier tracking."""

    def __init__(self, config: dict):
        """
        Args:
            config: reconciliation section from config.yaml
        """
        self.opening_cash_default = config.get("opening_cash_default", 2000)
        self.mismatch_threshold = config.get("cash_mismatch_threshold", 100)
        self.current_shift = None

        os.makedirs(DATA_DIR, exist_ok=True)
        if not os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writeheader()
            logger.info(f"Created shift history: {HISTORY_FILE}")

    # ------------------------------------------------------------------ #
    #  LIFECYCLE
    # ------------------------------------------------------------------ #
    def start_shift(self, cashier_id: str, opening_cash: float = None) -> dict:
        """
        Start a new shift.

        Args:
            cashier_id:   Employee ID
            opening_cash: Cash float in drawer at start (default from config)

        Returns:
            The new shift record dict.
        """
        self.current_shift = {
            "shift_id": f"SH-{uuid.uuid4().hex[:8].upper()}",
            "cashier_id": cashier_id,
            "start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "end_time": None,
            "opening_cash": opening_cash if opening_cash is not None else self.opening_cash_default,
            "closing_cash_actual": None,
            "total_cash_sales": 0.0,
            "total_petty_cash": 0.0,
            "expected_cash": 0.0,
            "difference": 0.0,
            "status": "ACTIVE",
        }
        logger.info(f"Shift started: {self.current_shift['shift_id']} | "
                    f"Cashier: {cashier_id} | "
                    f"Opening: Rs{self.current_shift['opening_cash']:.2f}")
        return self.current_shift

    def end_shift(self, actual_cash: float, total_cash_sales: float,
                  total_petty_cash: float) -> dict:
        """
        Close the current shift and compute reconciliation.

        Formula:
            Expected = Opening + CashSales - PettyCash
            Difference = Actual - Expected

        Args:
            actual_cash:      Physical cash counted in drawer
            total_cash_sales: Sum of POS CASH_SALE amounts during shift
            total_petty_cash: Sum of petty cash removed during shift

        Returns:
            Completed shift record.
        """
        if not self.current_shift:
            raise ValueError("No active shift to end.")

        opening = self.current_shift["opening_cash"]
        expected = opening + total_cash_sales - total_petty_cash
        difference = actual_cash - expected

        self.current_shift.update({
            "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "closing_cash_actual": round(actual_cash, 2),
            "total_cash_sales": round(total_cash_sales, 2),
            "total_petty_cash": round(total_petty_cash, 2),
            "expected_cash": round(expected, 2),
            "difference": round(difference, 2),
            "status": self._classify_status(difference),
        })

        self._save_shift(self.current_shift)

        logger.info(f"Shift ended: {self.current_shift['shift_id']} | "
                    f"Expected: Rs{expected:.2f} | Actual: Rs{actual_cash:.2f} | "
                    f"Diff: Rs{difference:.2f} | Status: {self.current_shift['status']}")

        result = self.current_shift.copy()
        self.current_shift = None
        return result

    # ------------------------------------------------------------------ #
    #  STATUS CLASSIFICATION
    # ------------------------------------------------------------------ #
    def _classify_status(self, difference: float) -> str:
        """Classify shift status based on cash difference."""
        abs_diff = abs(difference)
        if abs_diff <= 5:
            return "BALANCED"
        elif abs_diff <= self.mismatch_threshold * 0.5:
            return "MINOR_VARIANCE"
        elif difference < 0:
            return "UNEXPLAINED_LOSS"
        else:
            return "UNEXPLAINED_SURPLUS"

    # ------------------------------------------------------------------ #
    #  PERSISTENCE
    # ------------------------------------------------------------------ #
    def _save_shift(self, shift: dict):
        with open(HISTORY_FILE, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writerow({k: shift.get(k, "") for k in FIELDS})

    # ------------------------------------------------------------------ #
    #  HISTORY / REPEAT OFFENDER TRACKING
    # ------------------------------------------------------------------ #
    def get_all_shifts(self) -> list:
        """Return all historical shifts."""
        shifts = []
        if not os.path.exists(HISTORY_FILE):
            return shifts
        with open(HISTORY_FILE, "r") as f:
            for row in csv.DictReader(f):
                shifts.append(row)
        return shifts

    def get_cashier_history(self, cashier_id: str) -> list:
        """Get all shifts for a specific cashier."""
        return [s for s in self.get_all_shifts()
                if s.get("cashier_id") == cashier_id]

    def count_mismatches(self, cashier_id: str) -> int:
        """Count shifts with unexplained losses for a cashier."""
        return sum(
            1 for s in self.get_cashier_history(cashier_id)
            if s.get("status") == "UNEXPLAINED_LOSS"
        )

    def is_repeat_offender(self, cashier_id: str, threshold: int = 3) -> bool:
        """Check if cashier has exceeded the mismatch threshold."""
        return self.count_mismatches(cashier_id) >= threshold
