"""
CS2 AI Aim Assist
OBS Virtual Camera -> YOLOv11n -> Mouse Aiming
"""
import ssl
import sys
import time
import math

ssl._create_default_https_context = ssl._create_unverified_context

import cv2
import pydirectinput
pydirectinput.FAILSAFE = False

from ultralytics import YOLO

# --- Config ------------------------------------------------------------
MODEL_PATH = "models/cs2_head_yolov11n.pt"
CONF = 0.25
IOU = 0.45
IMGSZ = 640
DEVICE = "cuda:0"
FP16 = True

CAMERA_INDEX = 1
CROP_SIZE = 640

EXIT_KEY = "f8"

SMOOTHNESS = 0.4
SENS_SCALE = 2.0
DEAD_ZONE = 4
MAX_STEP = 30

# --- Hotkeys -----------------------------------------------------------
import ctypes
from pynput import keyboard

running = True

def on_press(key):
    global running
    try:
        if key.char == EXIT_KEY:
            running = False
            return False
    except AttributeError:
        pass

keyboard.Listener(on_press=on_press).start()

VK_XBUTTON2 = 0x06  # mouse5

def is_mouse5_held():
    return ctypes.windll.user32.GetAsyncKeyState(VK_XBUTTON2) & 0x8000 != 0

# --- OBS Camera --------------------------------------------------------
print("Opening OBS Virtual Camera...")
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

if not cap.isOpened():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("ERROR: Cannot open OBS Virtual Camera")
        sys.exit(1)

# --- YOLO Model --------------------------------------------------------
print(f"Loading model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

import numpy as np
dummy = np.random.randint(0, 255, (IMGSZ, IMGSZ, 3), dtype=np.uint8)
for _ in range(10):
    model(dummy, conf=CONF, iou=IOU, verbose=False, device=DEVICE, half=FP16)

CROSSHAIR = (CROP_SIZE // 2, CROP_SIZE // 2)

print("=" * 50)
print(f"  Running! Hold mouse5 to aim | f8 to exit")
print(f"  Crosshair: {CROSSHAIR}")
print("=" * 50)

# --- State -------------------------------------------------------------
locked_bbox = None       # (x1,y1,x2,y2) of locked target
smooth_cx = None         # smoothed center x
smooth_cy = None         # smoothed center y
EMA = 0.80               # smoothing factor (higher = smoother)
lock_lost = 0
LOCK_MAX_LOST = 8        # release lock after N frames without match

def iou(a, b):
    xa = max(a[0], b[0]); ya = max(a[1], b[1])
    xb = min(a[2], b[2]); yb = min(a[3], b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-8)

# --- Main Loop ---------------------------------------------------------
last_print = 0

while running:
    aiming = is_mouse5_held()

    ret, frame = cap.read()
    if not ret:
        time.sleep(0.001)
        continue

    # Center crop
    h, w = frame.shape[:2]
    size = min(h, w)
    cx, cy = w // 2, h // 2
    x1, y1 = cx - size // 2, cy - size // 2
    crop = frame[y1:y1 + size, x1:x1 + size]
    img = cv2.resize(crop, (CROP_SIZE, CROP_SIZE))

    # YOLO inference
    results = model(img, conf=CONF, iou=IOU, verbose=False, device=DEVICE, half=FP16)

    # Extract detections
    detections = []
    if results[0].boxes is not None:
        boxes = results[0].boxes
        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].cpu().numpy()
            conf = float(boxes.conf[i])
            detections.append({
                "bbox": (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                "cx": int((xyxy[0] + xyxy[2]) / 2),
                "cy": int((xyxy[1] + xyxy[3]) / 2),
                "conf": conf,
            })

    # --- Target locking ---
    if not aiming:
        locked_bbox = None
        smooth_cx = None
        smooth_cy = None
        lock_lost = 0

    target = None
    if detections:
        if locked_bbox is not None:
            # Find best IoU match for locked target
            best_iou = 0
            best_det = None
            for d in detections:
                i = iou(locked_bbox, d["bbox"])
                if i > best_iou:
                    best_iou = i
                    best_det = d
            if best_iou >= 0.2:
                locked_bbox = best_det["bbox"]
                target = best_det
                lock_lost = 0
            else:
                lock_lost += 1
                if lock_lost >= LOCK_MAX_LOST:
                    locked_bbox = None
        else:
            # Acquire closest target
            target = min(detections, key=lambda d: (d["cx"] - CROSSHAIR[0])**2 + (d["cy"] - CROSSHAIR[1])**2)
            locked_bbox = target["bbox"]
            lock_lost = 0

    if target is None and locked_bbox is not None:
        lock_lost += 1
        if lock_lost >= LOCK_MAX_LOST:
            locked_bbox = None
            smooth_cx = None
            smooth_cy = None

    # --- Smooth target center ---
    if target is not None:
        if smooth_cx is None:
            smooth_cx = float(target["cx"])
            smooth_cy = float(target["cy"])
        else:
            smooth_cx = smooth_cx * EMA + target["cx"] * (1 - EMA)
            smooth_cy = smooth_cy * EMA + target["cy"] * (1 - EMA)

    # --- Mouse movement ---
    sent = ""
    if target is not None and smooth_cx is not None and aiming:
        dx = int(smooth_cx - CROSSHAIR[0])
        dy = int(smooth_cy - CROSSHAIR[1])
        dist = math.sqrt(dx**2 + dy**2)

        if dist >= DEAD_ZONE:
            step = min(dist * (1.0 - 0.9 * SMOOTHNESS), MAX_STEP)
            if step < 1:
                step = 1
            ratio = step / dist
            mx = int(dx * ratio * SENS_SCALE)
            my = int(dy * ratio * SENS_SCALE)
            if mx != 0 or my != 0:
                pydirectinput.moveRel(mx, my, relative=True)
                sent = f" sent=({mx:+d},{my:+d})"

    # --- Debug print ---
    now = time.perf_counter()
    if now - last_print >= 1.0:
        parts = [f"dets={len(detections)}"]
        if target is not None:
            raw_dx = target["cx"] - CROSSHAIR[0]
            raw_dy = target["cy"] - CROSSHAIR[1]
            raw_dist = math.sqrt(raw_dx**2 + raw_dy**2)
            if smooth_cx is not None:
                sm_dx = int(smooth_cx - CROSSHAIR[0])
                sm_dy = int(smooth_cy - CROSSHAIR[1])
                sm_dist = math.sqrt(sm_dx**2 + sm_dy**2)
                parts.append(f"raw=({raw_dx:+d},{raw_dy:+d})={raw_dist:.0f} sm=({sm_dx:+d},{sm_dy:+d})={sm_dist:.0f} conf={target['conf']:.2f}{sent}")
            else:
                parts.append(f"raw=({raw_dx:+d},{raw_dy:+d})={raw_dist:.0f} conf={target['conf']:.2f}")
        if aiming:
            parts.append("AIM")
        print("\r" + " | ".join(parts), end="", flush=True)
        last_print = now

cap.release()
print("\nDone.")
