"""
Diagnostic: verify OBS frame freshness, detection stability, and mouse movement.
"""
import ssl
import sys
import time
import math
from pathlib import Path
import cv2
import numpy as np

ssl._create_default_https_context = ssl._create_unverified_context
sys.path.insert(0, str(Path(__file__).parent))

from config import Config
from screen_capture.obs_backend import OBSBackend
from detector.yolo_engine import YOLOEngine
from aimbot.mouse_driver import MouseDriver


def main():
    cfg = Config.from_yaml()
    crosshair = (cfg.capture.center_crop[0] // 2, cfg.capture.center_crop[1] // 2)

    print("=" * 50)
    print("  DIAGNOSTIC MODE")
    print(f"  Crosshair (model coords): {crosshair}")
    print("=" * 50)

    # Start capture
    capture = OBSBackend(
        camera_index=cfg.capture.obs_camera_index,
        center_crop=cfg.capture.center_crop,
        target_fps=cfg.capture.target_fps,
    )
    capture.start()
    time.sleep(1.0)  # Let buffer fill

    # Load detector
    detector = YOLOEngine(
        model_path=cfg.detection.model_path,
        conf=cfg.detection.conf_threshold,
        iou=cfg.detection.iou_threshold,
        imgsz=cfg.detection.imgsz,
        device=cfg.detection.device,
        fp16=cfg.detection.fp16,
    )
    detector.load()
    detector.warmup(cfg.detection.warmup_iterations)

    mouse = MouseDriver()

    # ---- Test 1: Frame freshness ----
    print("\n[Test 1] Frame freshness (5 frames, 200ms apart)...")
    prev_frame = None
    for i in range(5):
        frame = capture.grab()
        if frame is not None:
            diff = 0.0
            if prev_frame is not None:
                diff = np.abs(frame.astype(np.float32) - prev_frame.astype(np.float32)).mean()
            print(f"  Frame {i+1}: shape={frame.shape}, mean={frame.mean():.1f}, diff_from_prev={diff:.1f}")
            prev_frame = frame.copy()
            # Save first frame for inspection
            if i == 0:
                cv2.imwrite("debug_frame0.png", frame)
                print(f"  -> Saved debug_frame0.png")
        else:
            print(f"  Frame {i+1}: None!")
        time.sleep(0.2)

    # ---- Test 2: Detection stability ----
    print("\n[Test 2] Detection stability (10 inferences on same frame)...")
    frame = capture.grab()
    if frame is not None:
        for i in range(10):
            dets = detector.predict(frame)
            print(f"  Inference {i+1}: {len(dets)} detections", end="")
            if dets:
                d = dets[0]
                print(f" | center={d['center']} conf={d['confidence']:.3f} cls={d['class_name']}")
            else:
                print()
        # Save with detections drawn
        draw_frame = frame.copy()
        dets = detector.predict(frame)
        for d in dets:
            x1, y1, x2, y2 = d['bbox']
            cv2.rectangle(draw_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(draw_frame, d['center'], 3, (0, 0, 255), -1)
        cv2.drawMarker(draw_frame, crosshair, (255, 0, 0), cv2.MARKER_CROSS, 20, 2)
        cv2.imwrite("debug_detections.png", draw_frame)
        print(f"  -> Saved debug_detections.png with crosshair")
    else:
        print("  Frame is None!")

    # ---- Test 3: Live detection variance ----
    print("\n[Test 3] Live detection variance (10 live frames)...")
    prev_center = None
    for i in range(10):
        frame = capture.grab()
        if frame is not None:
            dets = detector.predict(frame)
            if dets:
                best = min(dets, key=lambda d: ((d['center'][0]-crosshair[0])**2 + (d['center'][1]-crosshair[1])**2)**0.5)
                dx = best['center'][0] - crosshair[0]
                dy = best['center'][1] - crosshair[1]
                dist = math.sqrt(dx*dx + dy*dy)
                jump = ""
                if prev_center:
                    jx = best['center'][0] - prev_center[0]
                    jy = best['center'][1] - prev_center[1]
                    jump = f" | jump=({jx:+d},{jy:+d})"
                print(f"  Frame {i+1}: center={best['center']} dist={dist:.0f}px conf={best['confidence']:.3f}{jump}")
                prev_center = best['center']
            else:
                print(f"  Frame {i+1}: 0 detections")
                prev_center = None
        time.sleep(0.05)

    # ---- Test 4: Simple mouse movement ----
    print("\n[Test 4] Simple mouse move: +50 right, wait, -50 left...")
    print("  Moving +50 right in 1s...", flush=True)
    time.sleep(1)
    mouse.move_relative(50, 0)
    time.sleep(0.5)
    print("  Moving -50 left...", flush=True)
    mouse.move_relative(-50, 0)
    print("  Done. Did the mouse move right then left?")

    # ---- Summary ----
    print("\n" + "=" * 50)
    print("  DIAGNOSTIC COMPLETE")
    print("  Check: debug_frame0.png, debug_detections.png")
    print("=" * 50)

    capture.stop()


if __name__ == "__main__":
    main()
