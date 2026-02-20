"""
Utility for precise time synchronization.
Provides millisecond-accurate timestamps for event correlation.
"""

import time


def current_timestamp_ms() -> float:
    """Return current time as epoch milliseconds."""
    return time.time() * 1000


def ms_to_readable(timestamp_ms: float) -> str:
    """Convert epoch milliseconds to human-readable string."""
    return time.strftime(
        "%Y-%m-%d %H:%M:%S",
        time.localtime(timestamp_ms / 1000),
    ) + f".{int(timestamp_ms % 1000):03d}"


def time_gap_ms(ts1: float, ts2: float) -> float:
    """Return absolute time gap in milliseconds between two timestamps."""
    return abs(ts1 - ts2)
