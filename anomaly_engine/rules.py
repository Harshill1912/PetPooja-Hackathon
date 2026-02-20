"""
Rule-based anomaly classification for five threat types:

1. LOGICAL_ANOMALY        - Drawer opens without a matching POS command
2. PHYSICAL_ANOMALY       - Drawer accessed when station is unattended
3. BEHAVIORAL_ANOMALY     - Suspicious hand movements during authorized access
4. CASH_SHORTAGE          - End-of-shift cash count below expected amount
5. UNAUTHORIZED_REMOVAL   - Cash removed without petty cash entry logged
"""


class AnomalyRules:
    """Static rule checks for anomaly classification."""

    @staticmethod
    def check_logical_anomaly(correlated_event: dict) -> dict | None:
        """
        RULE: Drawer opens but NO matching POS command within tolerance window.

        This catches unauthorized/physical drawer access.
        """
        drawer = correlated_event["video_event"].get("drawer", {})

        if drawer.get("state") == "open" and drawer.get("state_changed"):
            if not correlated_event["has_pos_match"]:
                return {
                    "type": "LOGICAL_ANOMALY",
                    "description": (
                        "Cash drawer opened without a corresponding POS command. "
                        "No CASH_SALE, SHIFT_END, or DAY_END event found within "
                        "the temporal tolerance window."
                    ),
                    "severity": "HIGH",
                    "score": 0.9,
                    "rule": "Drawer Open <-> POS Command Mismatch",
                }
        return None

    @staticmethod
    def check_physical_anomaly(correlated_event: dict) -> dict | None:
        """
        RULE: Drawer is opened/disturbed when no person is at the counter.

        This catches tampering when the station is unattended.
        """
        drawer = correlated_event["video_event"].get("drawer", {})
        person = correlated_event["video_event"].get("person", {})

        if drawer.get("state") == "open" and not person.get("present", True):
            return {
                "type": "PHYSICAL_ANOMALY",
                "description": (
                    "Cash drawer accessed while the billing station is unattended. "
                    "No authorized personnel detected at the counter."
                ),
                "severity": "CRITICAL",
                "score": 0.95,
                "rule": "Unattended Station + Drawer Access",
            }
        return None

    @staticmethod
    def check_behavioral_anomaly(correlated_event: dict) -> dict | None:
        """
        RULE: Drawer is open (POS-authorized), but biller makes suspicious
        movements (hand-to-pocket / concealment).

        This catches cash pocketing during legitimate transactions.
        """
        drawer = correlated_event["video_event"].get("drawer", {})
        action = correlated_event["video_event"].get("action") or {}

        if drawer.get("state") == "open" and correlated_event["has_pos_match"]:
            suspicion = action.get("suspicion_score", 0)
            action_label = action.get("action", "")

            if action_label in ("hand_to_pocket", "concealment") and suspicion > 0.5:
                severity = "MEDIUM" if suspicion < 0.75 else "HIGH"
                return {
                    "type": "BEHAVIORAL_ANOMALY",
                    "description": (
                        f"Suspicious action '{action_label}' detected during "
                        f"authorized drawer access. The biller's hand movements "
                        f"are inconsistent with standard cash handling "
                        f"(suspicion score: {suspicion:.2f})."
                    ),
                    "severity": severity,
                    "score": suspicion,
                    "rule": f"Suspicious Hand Movement: {action_label}",
                }
        return None

    # ------------------------------------------------------------------ #
    #  NEW: Cash Reconciliation Rules
    # ------------------------------------------------------------------ #

    @staticmethod
    def check_cash_shortage(reconciliation_result: dict) -> dict | None:
        """
        RULE: End-of-shift actual cash is significantly less than expected.

        Args:
            reconciliation_result: Output from ReconciliationEngine.reconcile_shift()

        Returns:
            Alert dict or None.
        """
        shift = reconciliation_result.get("shift_record", {})
        difference = float(shift.get("difference", 0))
        status = shift.get("status", "")

        if status == "UNEXPLAINED_LOSS":
            expected = float(shift.get("expected_cash", 0))
            actual = float(shift.get("closing_cash_actual", 0))
            return {
                "type": "CASH_SHORTAGE",
                "severity": "HIGH" if abs(difference) < 200 else "CRITICAL",
                "score": min(abs(difference) / 500, 1.0),
                "description": (
                    f"Cash shortage detected at shift end. "
                    f"Expected Rs{expected:.2f} but only Rs{actual:.2f} found. "
                    f"Unexplained loss of Rs{abs(difference):.2f}."
                ),
                "rule": "Shift Cash Reconciliation: Actual < Expected",
                "calculation": {
                    "opening": float(shift.get("opening_cash", 0)),
                    "cash_sales": float(shift.get("total_cash_sales", 0)),
                    "petty_cash": float(shift.get("total_petty_cash", 0)),
                    "expected": expected,
                    "actual": actual,
                    "difference": difference,
                },
            }
        return None

    @staticmethod
    def check_unauthorized_removal(video_event: dict,
                                    has_petty_cash_match: bool) -> dict | None:
        """
        RULE: Video detects cash removal but no petty cash entry was logged.

        Args:
            video_event: Video event dict with 'action' sub-dict
            has_petty_cash_match: True if a petty cash entry was found nearby

        Returns:
            Alert dict or None.
        """
        action = video_event.get("action") or {}
        action_label = action.get("action", "")
        suspicion = action.get("suspicion_score", 0)

        if action_label in ("hand_to_pocket", "concealment") and suspicion > 0.5:
            if not has_petty_cash_match:
                return {
                    "type": "UNAUTHORIZED_REMOVAL",
                    "severity": "HIGH",
                    "score": 0.88,
                    "description": (
                        f"Cash removal detected by CCTV (action: '{action_label}', "
                        f"suspicion: {suspicion:.2f}) but NO petty cash entry was "
                        f"logged for this time. The removal is UNAUTHORIZED."
                    ),
                    "rule": "Cash Removal Without Petty Cash Entry",
                }
        return None
