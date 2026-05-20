"""FPS counter with rolling window."""
import time
from collections import deque


class FPSMeter:
    def __init__(self, window=60):
        self._ticks = deque(maxlen=window)

    def tick(self):
        self._ticks.append(time.perf_counter())

    @property
    def fps(self) -> float:
        if len(self._ticks) < 2:
            return 0.0
        return (len(self._ticks) - 1) / (self._ticks[-1] - self._ticks[0])
