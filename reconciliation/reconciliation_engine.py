"""
Reconciliation Engine
=====================
Combines shift data, petty cash, POS logs, and CCTV anomalies
into a final cash reconciliation verdict with full explainability.

Alert Rules:
    1. CASH_SHORTAGE       — Actual Cash < Expected Cash beyond threshold
    2. UNAUTHORIZED_REMOVAL — Video detects cash removal without petty cash entry
    3. REPEAT_OFFENDER      — Same cashier has multiple unexplained losses
    4. CASH_SURPLUS         — More cash than expected (possible unreported sale)
"""

import time
from datetime import datetime
from reconciliation.shift_manager import ShiftManager
from reconciliation.petty_cash import PettyCashManager
from utils.logger import setup_logger

logger = setup_logger("reconciliation_engine")


class ReconciliationEngine:
    """Core cash reconciliation logic with alert generation."""

    def __init__(self, config: dict):
        """
        Args:
            config: 'reconciliation' section from config.yaml
        """
        self.threshold = config.get("cash_mismatch_threshold", 100)
        self.removal_window_ms = config.get("unauthorized_removal_window_ms", 120000)
        self.repeat_limit = config.get("repeat_offender_threshold", 3)

        self.shift_mgr = ShiftManager(config)
        self.petty_cash_mgr = PettyCashManager()

        logger.info(f"Reconciliation engine initialized | "
                    f"Threshold: Rs{self.threshold} | "
                    f"Removal window: {self.removal_window_ms}ms | "
                    f"Repeat limit: {self.repeat_limit}")

    # ------------------------------------------------------------------ #
    #  SHIFT OPERATIONS (delegates to ShiftManager)
    # ------------------------------------------------------------------ #
    def start_shift(self, cashier_id: str, opening_cash: float = None) -> dict:
        return self.shift_mgr.start_shift(cashier_id, opening_cash)

    def get_current_shift(self) -> dict | None:
        return self.shift_mgr.current_shift

    # ------------------------------------------------------------------ #
    #  PETTY CASH (delegates to PettyCashManager)
    # ------------------------------------------------------------------ #
    def add_petty_cash(self, amount: float, reason: str, note: str = "") -> dict:
        shift = self.shift_mgr.current_shift
        if not shift:
            raise ValueError("No active shift. Start a shift first.")
        return self.petty_cash_mgr.add_entry(
            shift["shift_id"], shift["cashier_id"], amount, reason, note
        )

    def get_petty_cash_log(self) -> list:
        shift = self.shift_mgr.current_shift
        if not shift:
            return []
        return self.petty_cash_mgr.get_shift_entries(shift["shift_id"])

    def get_petty_cash_total(self) -> float:
        shift = self.shift_mgr.current_shift
        if not shift:
            return 0.0
        return self.petty_cash_mgr.get_shift_total(shift["shift_id"])

    # ------------------------------------------------------------------ #
    #  END-OF-SHIFT RECONCILIATION
    # ------------------------------------------------------------------ #
    def reconcile_shift(self, actual_cash: float,
                        total_cash_sales: float) -> dict:
        """
        Perform end-of-shift cash reconciliation.

        Args:
            actual_cash:      Physical cash counted in drawer
            total_cash_sales: Sum from POS CASH_SALE events

        Returns:
            dict with:
                shift_record:    completed shift data
                alerts:          list of triggered alert dicts
                explainability:  human-readable breakdown
        """
        shift = self.shift_mgr.current_shift
        if not shift:
            raise ValueError("No active shift to reconcile.")

        shift_id = shift["shift_id"]
        cashier_id = shift["cashier_id"]
        opening = shift["opening_cash"]
        total_petty = self.petty_cash_mgr.get_shift_total(shift_id)

        # Close the shift (computes expected, difference, status)
        shift_record = self.shift_mgr.end_shift(
            actual_cash, total_cash_sales, total_petty
        )

        expected = shift_record["expected_cash"]
        difference = shift_record["difference"]
        status = shift_record["status"]

        # ── Build alerts ──
        alerts = []

        # Rule 1: Cash shortage
        if difference < -self.threshold:
            alerts.append({
                "type": "CASH_SHORTAGE",
                "severity": "HIGH" if abs(difference) < self.threshold * 2 else "CRITICAL",
                "score": min(abs(difference) / (self.threshold * 3), 1.0),
                "description": (
                    f"Cash shortage of Rs{abs(difference):.2f} detected at shift end. "
                    f"Expected Rs{expected:.2f} but found Rs{actual_cash:.2f}."
                ),
                "rule": "Actual Cash < Expected Cash",
                "calculation": {
                    "opening_cash": opening,
                    "cash_sales": total_cash_sales,
                    "petty_cash": total_petty,
                    "expected": expected,
                    "actual": actual_cash,
                    "difference": difference,
                },
            })

        # Rule 2: Cash surplus (unusual too)
        if difference > self.threshold:
            alerts.append({
                "type": "CASH_SURPLUS",
                "severity": "MEDIUM",
                "score": min(difference / (self.threshold * 3), 1.0),
                "description": (
                    f"Unexpected cash surplus of Rs{difference:.2f}. "
                    f"Expected Rs{expected:.2f} but found Rs{actual_cash:.2f}. "
                    f"Possible unreported cash sale."
                ),
                "rule": "Actual Cash > Expected Cash",
                "calculation": {
                    "opening_cash": opening,
                    "cash_sales": total_cash_sales,
                    "petty_cash": total_petty,
                    "expected": expected,
                    "actual": actual_cash,
                    "difference": difference,
                },
            })

        # Rule 3: Repeat offender
        mismatch_count = self.shift_mgr.count_mismatches(cashier_id)
        if mismatch_count >= self.repeat_limit:
            alerts.append({
                "type": "REPEAT_OFFENDER",
                "severity": "CRITICAL",
                "score": min(mismatch_count / (self.repeat_limit * 2), 1.0),
                "description": (
                    f"Cashier {cashier_id} has {mismatch_count} shifts with "
                    f"unexplained cash losses (threshold: {self.repeat_limit}). "
                    f"Pattern suggests systematic cash theft."
                ),
                "rule": "Repeated Cash Mismatches Per Cashier",
                "cashier_id": cashier_id,
                "mismatch_count": mismatch_count,
            })

        # ── Explainability ──
        petty_entries = self.petty_cash_mgr.get_shift_entries(shift_id)
        petty_breakdown = [
            f"  Rs{e['amount']:.2f} — {e['reason']}"
            + (f" ({e['note']})" if e.get("note") else "")
            for e in petty_entries
        ]

        explainability = {
            "summary": f"Shift {shift_id} | Cashier: {cashier_id} | Status: {status}",
            "formula": (
                f"Expected = Opening(Rs{opening:.2f}) "
                f"+ CashSales(Rs{total_cash_sales:.2f}) "
                f"- PettyCash(Rs{total_petty:.2f}) "
                f"= Rs{expected:.2f}"
            ),
            "actual_vs_expected": (
                f"Actual: Rs{actual_cash:.2f} | "
                f"Expected: Rs{expected:.2f} | "
                f"Difference: Rs{difference:+.2f}"
            ),
            "petty_cash_breakdown": petty_breakdown if petty_breakdown else ["  (none)"],
            "verdict": self._get_verdict(status, difference, alerts),
        }

        for alert in alerts:
            logger.warning(f"RECONCILIATION ALERT: {alert['type']} | "
                           f"{alert['severity']} | {alert['description']}")

        return {
            "shift_record": shift_record,
            "alerts": alerts,
            "explainability": explainability,
        }

    # ------------------------------------------------------------------ #
    #  VIDEO CROSS-CHECK
    # ------------------------------------------------------------------ #
    def check_unauthorized_removal(self, video_event: dict) -> dict | None:
        """
        Cross-check a video-detected cash removal against petty cash log.

        Call this when the CCTV detects a hand removing cash from the drawer
        (behavioral anomaly). If no petty cash entry exists within the
        configured time window, raise an UNAUTHORIZED_REMOVAL alert.

        Args:
            video_event: dict with at least 'timestamp_ms' and 'action'

        Returns:
            Alert dict if unauthorized, else None.
        """
        shift = self.shift_mgr.current_shift
        if not shift:
            return None

        timestamp_ms = video_event.get("timestamp_ms", time.time() * 1000)
        action = video_event.get("action", {})
        action_label = action.get("action", "")

        # Only check for cash-removal-type actions
        if action_label not in ("hand_to_pocket", "concealment"):
            return None

        # Look for a petty cash entry near this timestamp
        match = self.petty_cash_mgr.find_entry_near(
            shift["shift_id"], timestamp_ms, self.removal_window_ms
        )

        if match is None:
            return {
                "type": "UNAUTHORIZED_REMOVAL",
                "severity": "HIGH",
                "score": 0.88,
                "description": (
                    f"Video detected cash removal ('{action_label}') at "
                    f"{datetime.fromtimestamp(timestamp_ms / 1000).strftime('%H:%M:%S')} "
                    f"but NO petty cash entry was logged within "
                    f"{self.removal_window_ms / 1000:.0f}s. "
                    f"This removal is UNAUTHORIZED."
                ),
                "rule": "Cash Removal Without Petty Cash Entry",
                "video_action": action_label,
                "timestamp_ms": timestamp_ms,
            }

        # A petty cash entry exists — removal is explained
        logger.info(f"Cash removal at {timestamp_ms:.0f} matched petty cash: "
                    f"Rs{match['amount']:.2f} ({match['reason']})")
        return None

    # ------------------------------------------------------------------ #
    #  HELPERS
    # ------------------------------------------------------------------ #
    def _get_verdict(self, status: str, difference: float, alerts: list) -> str:
        if status == "BALANCED":
            return "CLEAN — Cash tallies perfectly. No discrepancies."
        elif status == "MINOR_VARIANCE":
            return (f"MINOR VARIANCE — Rs{abs(difference):.2f} difference. "
                    f"Within acceptable range, likely rounding.")
        elif status == "UNEXPLAINED_LOSS":
            if any(a["type"] == "REPEAT_OFFENDER" for a in alerts):
                return (f"CRITICAL — Rs{abs(difference):.2f} loss AND cashier "
                        f"is a repeat offender. Immediate investigation required.")
            return (f"UNEXPLAINED LOSS — Rs{abs(difference):.2f} missing. "
                    f"Review CCTV footage and petty cash records.")
        elif status == "UNEXPLAINED_SURPLUS":
            return (f"SURPLUS — Rs{difference:.2f} extra cash. "
                    f"Possible unreported cash sale or accounting error.")
        return "UNKNOWN — Unable to classify."

    def get_shift_summary(self) -> dict | None:
        """
        Get a real-time summary of the current active shift.
        Useful for the dashboard to display ongoing totals.
        """
        shift = self.shift_mgr.current_shift
        if not shift:
            return None

        total_petty = self.petty_cash_mgr.get_shift_total(shift["shift_id"])
        petty_entries = self.petty_cash_mgr.get_shift_entries(shift["shift_id"])

        return {
            "shift_id": shift["shift_id"],
            "cashier_id": shift["cashier_id"],
            "start_time": shift["start_time"],
            "opening_cash": shift["opening_cash"],
            "total_petty_cash": total_petty,
            "petty_entries": petty_entries,
            "status": "ACTIVE",
        }
