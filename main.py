"""
PetPooja — Theft Detection & Secure-Counter Anomaly Detection System
====================================================================
Main entry point — orchestrates all subsystems:
  • Video processing pipeline (drawer, person, action detection)
  • POS log monitoring
  • Event correlation & anomaly detection
  • Alert management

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
from pos_integration.event_stream import POSEventStream
from anomaly_engine.correlator import EventCorrelator
from anomaly_engine.detector import AnomalyDetector
from alerts.alert_manager import AlertManager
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

    # ── Initialize POS Integration ──
    logger.info("Initializing POS log monitoring...")
    pos_stream = POSEventStream(config["pos"], pos_event_queue)

    # ── Initialize Anomaly Engine ──
    logger.info("Initializing anomaly engine...")
    correlator = EventCorrelator(config, video_event_queue, pos_event_queue)
    anomaly_detector = AnomalyDetector(config)

    # ── Initialize Alert Manager ──
    logger.info("Initializing alert manager...")
    alert_manager = AlertManager(config["alerts"], alert_queue)

    # ────────────────────────────────────────
    # PROCESSING LOOPS (run as daemon threads)
    # ────────────────────────────────────────

    def video_processing_loop():
        """Main video processing loop — reads frames and extracts events."""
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
            if person_state.get("present", False):
                action_state = action_recognizer.analyze(frame, timestamp_ms)

            # 4) Push video event to correlator
            video_event = {
                "timestamp_ms": timestamp_ms,
                "drawer": drawer_state,
                "person": person_state,
                "action": action_state,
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
            if correlated is None:
                continue

            result = anomaly_detector.evaluate(correlated)
            if result["is_anomaly"]:
                alert_queue.put(result)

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
