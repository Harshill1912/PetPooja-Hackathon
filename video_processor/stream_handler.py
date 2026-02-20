"""
Handles video stream ingestion with precise millisecond timestamping.
Supports webcam, RTSP streams, and video files.
"""

import cv2
import time
from utils.logger import setup_logger

logger = setup_logger("stream_handler")


class VideoStreamHandler:
    """Captures video frames with synchronized timestamps."""

    def __init__(self, video_config: dict):
        self.source = video_config["source"]
        self.target_fps = video_config.get("fps", 30)
        self.resolution = tuple(video_config.get("resolution", [1280, 720]))

        self.cap = cv2.VideoCapture(self.source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])

        if not self.cap.isOpened():
            logger.error(f"Cannot open video source: {self.source}")
            raise RuntimeError(f"Cannot open video source: {self.source}")

        logger.info(
            f"Video stream opened: source={self.source}, "
            f"resolution={self.resolution}, target_fps={self.target_fps}"
        )

    def read_frame(self):
        """
        Read the next frame from the video source.
        
        Returns:
            tuple: (frame, timestamp_ms) or (None, None) on failure.
        """
        ret, frame = self.cap.read()
        if not ret:
            return None, None

        timestamp_ms = time.time() * 1000  # epoch milliseconds
        return frame, timestamp_ms

    def get_fps(self) -> float:
        """Return the actual FPS of the video source."""
        return self.cap.get(cv2.CAP_PROP_FPS) or self.target_fps

    def is_opened(self) -> bool:
        """Check if the video source is still open."""
        return self.cap.isOpened()

    def release(self):
        """Release the video capture resource."""
        if self.cap.isOpened():
            self.cap.release()
            logger.info("Video stream released.")
