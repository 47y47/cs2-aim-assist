"""OBS Virtual Camera screen capture backend."""
import time
import threading
from collections import deque

import cv2
import numpy as np

from .base import CaptureBackend


class OBSBackend(CaptureBackend):
    def __init__(self, camera_index=0, center_crop=(640, 640), target_fps=60):
        self.camera_index = camera_index
        self.crop_w, self.crop_h = center_crop
        self.target_fps = target_fps

        self._cap = None
        self._running = False
        self._thread = None
        self._frame = None
        self._lock = threading.Lock()
        self._fps_buffer = deque(maxlen=30)
        self._last_time = time.perf_counter()

    def start(self):
        self._cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        if not self._cap.isOpened():
            # Try without DSHOW
            self._cap = cv2.VideoCapture(self.camera_index)
            if not self._cap.isOpened():
                raise RuntimeError(
                    f"Cannot open OBS Virtual Camera (index {self.camera_index}).\n"
                    "Make sure OBS Virtual Camera is started in OBS."
                )

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._cap:
            self._cap.release()

    def _capture_loop(self):
        frame_time = 1.0 / self.target_fps if self.target_fps > 0 else 0
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.001)
                continue

            # Center-crop to square before resizing (preserves aspect ratio)
            h, w = frame.shape[:2]
            crop_size = min(h, w)
            cx, cy = w // 2, h // 2
            x1 = cx - crop_size // 2
            y1 = cy - crop_size // 2
            cropped = frame[y1:y1+crop_size, x1:x1+crop_size]

            # Resize to target size
            resized = cv2.resize(cropped, (self.crop_w, self.crop_h), interpolation=cv2.INTER_LINEAR)

            now = time.perf_counter()
            self._fps_buffer.append(now)
            self._last_time = now

            with self._lock:
                self._frame = resized

            elapsed = time.perf_counter() - now
            sleep_time = frame_time - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def grab(self) -> np.ndarray | None:
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    @property
    def fps(self) -> float:
        if len(self._fps_buffer) < 2:
            return 0.0
        times = list(self._fps_buffer)
        duration = times[-1] - times[0]
        return (len(times) - 1) / duration if duration > 0 else 0.0
