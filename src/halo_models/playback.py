"""Shared by the speech servers."""
import threading, time


class Playback:
    """Estimates when the streamed audio stops playing. The speech bridge sends each sentence of a reply
    as its own request, and only the first one keeps anybody waiting."""

    def __init__(self):
        self._ends, self._lock = 0.0, threading.Lock()

    def playing(self):
        with self._lock:
            return time.monotonic() < self._ends

    def add(self, seconds):
        with self._lock:
            self._ends = max(self._ends, time.monotonic()) + seconds
