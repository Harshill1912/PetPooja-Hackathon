"""
Rule-based anomaly classification for seven threat types:

1. LOGICAL_ANOMALY        - Drawer opens without a matching POS command
2. PHYSICAL_ANOMALY       - Drawer accessed when station is unattended
3. BEHAVIORAL_ANOMALY     - Suspicious hand movements during authorized access
4. CASH_SKIMMING          - Per-transaction: notes diverted instead of deposited
5. CASH_SHORTAGE          - End-of-shift cash count below expected amount
6. UNAUTHORIZED_REMOVAL   - Cash removed without petty cash entry logged
7. POSE_ANOMALY           - PoseLift-inspired: body pose deviates from learned normal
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
    #  REAL-TIME: Per-Transaction Cash Skimming
    # ------------------------------------------------------------------ #

    @staticmethod
    def check_cash_skimming(transaction_result: dict) -> dict | None:
        """
        RULE: Video-estimated cash deposit is significantly less than POS amount.

        Detects partial cash theft during a transaction using denomination-aware
        detection or note-count ratios:
          - POS says Rs400 (4x Rs100 notes)
          - 3 notes (Rs300) go into drawer, 1 note (Rs100) goes to pocket
          - Estimated theft = Rs100 (EXACT when denomination detected)

        Uses DUAL THRESHOLD:
          - divert_ratio >= 20% (catches 1-in-4 = 25%)
          - OR absolute theft >= Rs50 (catches even small diversions)

        Args:
            transaction_result: Output from TransactionTracker._finalize()
                                or CashCounter._finalize_transaction()

        Returns:
            Alert dict or None.
        """
        if not transaction_result or not transaction_result.get("is_skimming"):
            return None

        pos_amount = transaction_result["pos_amount"]
        est_deposit = transaction_result["estimated_deposit"]
        est_theft = transaction_result["estimated_theft"]
        notes_deposited = transaction_result["notes_deposited"]
        notes_diverted = transaction_result["notes_diverted"]
        divert_ratio = transaction_result["divert_ratio"]
        txn_id = transaction_result["transaction_id"]
        estimation_method = transaction_result.get("estimation_method", "ratio")

        severity = "HIGH" if est_theft < 300 else "CRITICAL"
        score = min(divert_ratio + 0.3, 1.0)

        # Build denomination breakdown string if available
        denom_log = transaction_result.get("denomination_log", [])
        deposited_notes_str = ""
        diverted_notes_str = ""
        if denom_log:
            deposited_denoms = [d["denomination"] for d in denom_log if d["location"] == "drawer"]
            diverted_denoms = [d["denomination"] for d in denom_log if d["location"] == "diverted"]
            if deposited_denoms:
                deposited_notes_str = " [" + "+".join(f"Rs{d}" for d in deposited_denoms) + "]"
            if diverted_denoms:
                diverted_notes_str = " [" + "+".join(f"Rs{d}" for d in diverted_denoms) + "]"

        method_label = "EXACT denomination" if estimation_method == "denomination" else "ratio estimate"

        return {
            "type": "CASH_SKIMMING",
            "severity": severity,
            "score": round(score, 2),
            "description": (
                f"Real-time cash skimming detected ({method_label}) in {txn_id}. "
                f"POS recorded Rs{pos_amount:.0f} but only Rs{est_deposit:.0f} "
                f"deposited{deposited_notes_str}. "
                f"Theft: Rs{est_theft:.0f}{diverted_notes_str}. "
                f"({notes_deposited} notes in, {notes_diverted} diverted)"
            ),
            "rule": "Per-Transaction Cash Deposit vs POS Amount Mismatch",
            "transaction": {
                "transaction_id": txn_id,
                "pos_amount": pos_amount,
                "estimated_deposit": est_deposit,
                "estimated_theft": est_theft,
                "rupees_deposited": transaction_result.get("rupees_deposited", 0),
                "rupees_diverted": transaction_result.get("rupees_diverted", 0),
                "notes_deposited": notes_deposited,
                "notes_diverted": notes_diverted,
                "deposit_ratio": transaction_result["deposit_ratio"],
                "divert_ratio": divert_ratio,
                "estimation_method": estimation_method,
                "denomination_log": denom_log,
            },
        }

    # ------------------------------------------------------------------ #
    #  END-OF-SHIFT: Cash Reconciliation Rules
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
    def check_pose_anomaly(pose_result: dict) -> dict | None:
        """
        RULE (PoseLift-inspired): Cashier body pose deviates significantly
        from the learned normal pattern. Detects pocketing, concealment,
        and other suspicious postures using z-score anomaly detection
        on 12 pose features extracted from MediaPipe keypoints.

        Based on: "Exploring Pose-Based Anomaly Detection for Retail Security"
        (WACV 2025, TeCSAR-UNCC/PoseLift)

        Args:
            pose_result: Output from PoseAnomalyDetector.process_pose()

        Returns:
            Alert dict or None.
        """
        if not pose_result or not pose_result.get("is_calibrated"):
            return None

        score = pose_result.get("anomaly_score", 0)
        threshold = pose_result.get("threshold", 2.5)
        anomaly_type = pose_result.get("anomaly_type", "NORMAL")

        if score >= threshold and anomaly_type not in ("NORMAL", "NO_POSE"):
            severity_map = {
                "POCKETING": "CRITICAL",
                "FAST_MOVEMENT": "HIGH",
                "ASYMMETRIC_HANDS": "MEDIUM",
                "HAND_NEAR_BODY": "HIGH",
                "POSE_DEVIATION": "MEDIUM",
            }
            severity = severity_map.get(anomaly_type, "MEDIUM")
            return {
                "type": "POSE_ANOMALY",
                "description": (
                    f"PoseLift anomaly: '{anomaly_type}' detected. "
                    f"Cashier body pose deviates from normal pattern "
                    f"(z-score: {score:.2f}, threshold: {threshold:.1f}). "
                    f"Possible theft-related posture change."
                ),
                "severity": severity,
                "score": min(score / 5.0, 1.0),
                "rule": f"PoseLift Pose Anomaly: {anomaly_type}",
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
