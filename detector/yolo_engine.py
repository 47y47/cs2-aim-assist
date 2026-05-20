"""YOLO model wrapper with FP16 inference and warmup."""
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


class YOLOEngine:
    def __init__(self, model_path, conf=0.45, iou=0.45, imgsz=640, device="cuda:0", fp16=True):
        self.model_path = Path(model_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.fp16 = fp16 and device.startswith("cuda")
        self.device = device if torch.cuda.is_available() else "cpu"
        self._model = None
        self._inference_times = []

    def load(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        self._model = YOLO(str(self.model_path))

    def warmup(self, iterations=10):
        dummy = np.random.randint(0, 255, (self.imgsz, self.imgsz, 3), dtype=np.uint8)
        for _ in range(iterations):
            self._model(dummy, conf=self.conf, iou=self.iou, verbose=False, device=self.device, half=self.fp16)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()

    def predict(self, frame: np.ndarray) -> list:
        t0 = time.perf_counter()
        results = self._model(
            frame,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
            device=self.device,
            half=self.fp16,
            imgsz=self.imgsz,
        )
        dt = (time.perf_counter() - t0) * 1000
        self._inference_times.append(dt)
        if len(self._inference_times) > 100:
            self._inference_times.pop(0)

        detections = []
        if results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i])
                cls_id = int(boxes.cls[i])
                cls_name = self._model.names.get(cls_id, str(cls_id))
                center_x = (xyxy[0] + xyxy[2]) / 2
                center_y = (xyxy[1] + xyxy[3]) / 2
                detections.append({
                    "bbox": tuple(int(x) for x in xyxy),
                    "center": (int(center_x), int(center_y)),
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": conf,
                })
        return detections

    @property
    def inference_time_ms(self) -> float:
        return sum(self._inference_times) / len(self._inference_times) if self._inference_times else 0.0
