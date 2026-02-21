"""
PetPooja — Theft Detection & Secure-Counter Anomaly Detection System
====================================================================
Main entry point — orchestrates all subsystems:
  * Video processing pipeline (drawer, person, action, cash-note detection)
  * POS log monitoring
  * Event correlation & anomaly detection
  * Per-transaction cash skimming detection
  * Alert management

Usage:
  python main.py
"""

import os
import sys
import threading
import time
import yaml
from queue import Queue

from video_processor.stream_handler import VideoStreamHandler
from video_processor.drawer_detector import DrawerDetector
from video_processor.person_detector import PersonDetector
from video_processor.action_recognizer import ActionRecognizer
from video_processor.cash_counter import CashCounter
from pos_integration.event_stream import POSEventStream
from anomaly_engine.correlator import EventCorrelator
from anomaly_engine.detector import AnomalyDetector
from anomaly_engine.transaction_tracker import TransactionTracker
from alerts.alert_manager import AlertManager
from reconciliation.reconciliation_engine import ReconciliationEngine
from utils.logger import setup_logger


def load_config(path: str = "config.yaml") -> dict:
    """Load YAML configuration file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    logger = setup_logger("main")
    logger.info("=" * 60)
    logger.info("  PetPooja Theft Detection System — Starting Up")
    logger.info("=" * 60)

    # Load configuration
    config = load_config()

    # Create required directories
    os.makedirs("logs", exist_ok=True)
    os.makedirs("pos_logs", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    # ── Shared Event Queues ──
    video_event_queue = Queue()
    pos_event_queue = Queue()
    alert_queue = Queue()

    # ── Initialize Video Processing Pipeline ──
    logger.info("Initializing video processing pipeline...")
    try:
        stream = VideoStreamHandler(config["video"])
    except RuntimeError as e:
        logger.error(f"Video stream failed: {e}")
        logger.info("Tip: Set video.source in config.yaml to a video file path or 0 for webcam.")
        sys.exit(1)

    drawer_detector = DrawerDetector(config)
    person_detector = PersonDetector(config)
    action_recognizer = ActionRecognizer(config)
    cash_counter = CashCounter(config)

    # ── Initialize POS Integration ──
    logger.info("Initializing POS log monitoring...")
    pos_stream = POSEventStream(config["pos"], pos_event_queue)

    # ── Initialize Transaction Tracker (real-time skimming) ──
    logger.info("Initializing transaction tracker for real-time cash skimming detection...")
    transaction_tracker = TransactionTracker(config)

    # ── Initialize Anomaly Engine ──
    logger.info("Initializing anomaly engine...")
    correlator = EventCorrelator(
        config, video_event_queue, pos_event_queue,
        transaction_tracker=transaction_tracker,
    )
    anomaly_detector = AnomalyDetector(config)

    # ── Initialize Alert Manager ──
    logger.info("Initializing alert manager...")
    alert_manager = AlertManager(config["alerts"], alert_queue)

    # ── Initialize Reconciliation Engine ──
    logger.info("Initializing reconciliation engine for shift-end features...")
    reconciliation_engine = ReconciliationEngine(config["reconciliation"])
    # Start a default shift for live mode
    reconciliation_engine.start_shift("WEB-OPERATOR-01")

    # ────────────────────────────────────────
    # PROCESSING LOOPS (run as daemon threads)
    # ────────────────────────────────────────

    def video_processing_loop():
        """
        Main video processing loop.
        Reads frames and extracts: drawer state, person, action, cash notes.
        """
        logger.info("Video processing loop STARTED.")
        frame_count = 0

        while True:
            frame, timestamp_ms = stream.read_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            frame_count += 1

            # 1) Detect drawer state
            drawer_state = drawer_detector.detect(frame, timestamp_ms)

            # 2) Detect person/biller presence
            person_state = person_detector.detect(frame, timestamp_ms)

            # 3) Recognize hand actions (only if person is present)
            action_state = None
            hand_positions = None
            if person_state.get("present", False):
                action_state = action_recognizer.analyze(frame, timestamp_ms)
                hand_positions = action_state.get("hand_positions") if action_state else None

            # 4) Count cash notes (drawer must be open to count)
            cash_count = cash_counter.count(
                frame,
                timestamp_ms,
                hand_positions=hand_positions,
                drawer_state=drawer_state.get("state", "closed"),
            )

            # 5) Push video event to correlator (includes cash_count)
            video_event = {
                "timestamp_ms": timestamp_ms,
                "drawer": drawer_state,
                "person": person_state,
                "action": action_state,
                "cash_count": cash_count,
                "frame": frame,
            }
            video_event_queue.put(video_event)

            if frame_count % 300 == 0:
                logger.info(f"Processed {frame_count} frames.")

    def anomaly_detection_loop():
        """Continuously correlates events and checks for anomalies."""
        logger.info("Anomaly detection loop STARTED.")

        while True:
            correlated = correlator.get_next_correlated_event(timeout=0.5)
            
            # 1) Handle POS events directly for multi-event logic (like SHIFT_END)
            while not pos_event_queue.empty():
                pe = pos_event_queue.get()
                if pe.get("event_type") == "SHIFT_END":
                    logger.info("SHIFT_END received from POS. Reconciling...")
                    # In live mode, we might need actual_cash from a terminal/UI
                    # Here we simulate with a placeholder or default mismatch check
                    recon_res = reconciliation_engine.reconcile_shift(
                        actual_cash=pe.get("amount", 0), # POS might pass expected
                        total_cash_sales=transaction_tracker._total_pos_cash # Tracking live
                    )
                    for recon_alert in recon_res["alerts"]:
                        alert_queue.put({
                            "is_anomaly": True,
                            "anomaly_type": recon_alert["type"],
                            "severity": recon_alert["severity"],
                            "score": recon_alert["score"],
                            "description": recon_alert["description"],
                            "timestamp": time.time()
                        })

            if correlated is None:
                _check_transaction_results()
                continue

            result = anomaly_detector.evaluate(correlated)
            if result["is_anomaly"]:
                alert_queue.put(result)

            # Check for completed transaction skimming alerts
            _check_transaction_results()

    def _check_transaction_results():
        """Poll TransactionTracker for completed transactions and generate alerts."""
        completed = transaction_tracker.get_all_completed()
        for txn_result in completed:
            alert = anomaly_detector.evaluate_transaction(txn_result)
            if alert:
                alert_queue.put(alert)

    # ── Launch All Threads ──
    threads = [
        threading.Thread(
            target=video_processing_loop,
            name="VideoProcessor",
            daemon=True,
        ),
        threading.Thread(
            target=pos_stream.start_listening,
            name="POSListener",
            daemon=True,
        ),
        threading.Thread(
            target=anomaly_detection_loop,
            name="AnomalyDetector",
            daemon=True,
        ),
        threading.Thread(
            target=alert_manager.run,
            name="AlertManager",
            daemon=True,
        ),
    ]

    for t in threads:
        t.start()
        logger.info(f"Thread started: {t.name}")

    logger.info("")
    logger.info("All systems ONLINE. Monitoring active.")
    logger.info("Real-time cash skimming detection ENABLED.")
    logger.info("Press Ctrl+C to stop.")
    logger.info("")

    # Keep main thread alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutdown requested. Stopping...")
        stream.release()
        pos_stream.stop()
        logger.info("System stopped.")


if __name__ == "__main__":
    main()
