"""
Live Test Utility — Simulate POS events while running live camera.
================================================================
Use this to test the 3 main cases:
1. LOGICAL: Press 'L' to simulate drawer open without POS.
2. BEHAVIORAL: Press 'B' to simulate a suspicious hand-to-pocket action.
3. SHIFT END: Press 'S' to simulate a shift end with cash mismatch.

Requirements:
  - Webcam connected
  - SMTP configured in config.yaml (for email alerts)
"""

import cv2
import time
import yaml
import threading
from queue import Queue
from main import load_config
from video_processor.stream_handler import VideoStreamHandler
from video_processor.drawer_detector import DrawerDetector
from video_processor.person_detector import PersonDetector
from video_processor.action_recognizer import ActionRecognizer
from anomaly_engine.detector import AnomalyDetector
from alerts.alert_manager import AlertManager
from reconciliation.reconciliation_engine import ReconciliationEngine
from utils.logger import setup_logger

def live_test():
    logger = setup_logger("live_test")
    config = load_config()
    
    # Queues
    video_event_queue = Queue()
    pos_event_queue = Queue()
    alert_queue = Queue()
    
    # Subsystems
    stream = VideoStreamHandler(config["video"])
    drawer_detector = DrawerDetector(config)
    person_detector = PersonDetector(config)
    action_recognizer = ActionRecognizer(config)
    anomaly_detector = AnomalyDetector(config)
    alert_manager = AlertManager(config["alerts"], alert_queue)
    recon_engine = ReconciliationEngine(config["reconciliation"])
    
    # Start Alert Manager in thread
    threading.Thread(target=alert_manager.run, daemon=True).start()
    
    logger.info("="*60)
    logger.info("  LIVE TEST UTILITY STARTED")
    logger.info("  1. LOGICAL: Press 'l' (Trigger Drawer Open - NO POS)")
    logger.info("  2. BEHAVIORAL: Press 'b' (Simulate Hand-to-Pocket)")
    logger.info("  3. SHIFT END: Press 's' (Trigger Shift End Mismatch)")
    logger.info("  4. EXIT: Press 'q'")
    logger.info("="*60)

    # Start a dummy shift
    recon_engine.start_shift("TEST-USER-01", opening_cash=2000)

    try:
        while True:
            frame, ts_ms = stream.read_frame()
            if frame is None: continue
            
            # Simple UI
            display_frame = frame.copy()
            cv2.putText(display_frame, "PRESS: [L]ogical, [B]ehavioral, [S]hift End, [Q]uit", 
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # Real-time Detectors
            drawer = drawer_detector.detect(frame, ts_ms)
            person = person_detector.detect(frame, ts_ms)
            action = action_recognizer.analyze(frame, ts_ms) if person.get("present") else None
            
            # Correlation Simulation (Live)
            correlated = {
                "video_event": {
                    "timestamp_ms": ts_ms,
                    "drawer": drawer,
                    "person": person,
                    "action": action,
                    "frame": frame
                },
                "has_pos_match": False # Default to NO POS MATCH for logical detection
            }
            
            # Evaluate Anomaly
            result = anomaly_detector.evaluate(correlated)
            if result["is_anomaly"]:
                logger.warning(f"LIVE ANOMALY DETECTED: {result['anomaly_type']}")
                alert_queue.put(result)
            
            cv2.imshow("PetPooja Live Detection - Press Keys to Test", display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('l'):
                logger.info("SIMULATING LOGICAL ANOMALY...")
                # Force a drawer-open state change event
                drawer["state"] = "open"
                drawer["state_changed"] = True
                correlated["video_event"]["drawer"] = drawer
                result = anomaly_detector.evaluate(correlated)
                alert_queue.put(result)
            elif key == ord('b'):
                logger.info("SIMULATING BEHAVIORAL ANOMALY...")
                action = {"action": "hand_to_pocket", "suspicion_score": 0.9}
                correlated["video_event"]["action"] = action
                correlated["video_event"]["drawer"]["state"] = "open"
                correlated["has_pos_match"] = True # Behavioral usually during legit sale
                result = anomaly_detector.evaluate(correlated)
                alert_queue.put(result)
            elif key == ord('s'):
                logger.info("SIMULATING SHIFT END MISMATCH...")
                # Total cash sales: 500, Actual cash: 2200 (should be 2500)
                recon_result = recon_engine.reconcile_shift(actual_cash=2200, total_cash_sales=500)
                for alert in recon_result["alerts"]:
                    # Convert recon alert to standard anomaly format
                    alert_queue.put({
                        "is_anomaly": True,
                        "anomaly_type": alert["type"],
                        "severity": alert["severity"],
                        "score": alert["score"],
                        "description": alert["description"],
                        "timestamp": time.time()
                    })

    finally:
        stream.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    live_test()
