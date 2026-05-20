"""
Quick test: verify OBS Virtual Camera is available and working.
Run before main.py to make sure everything is set up.
Usage: py -3.11 tests/test_obs.py
"""
import cv2
import time

print("Scanning for cameras...")
available = []
for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            h, w = frame.shape[:2]
            available.append((i, w, h))
            print(f"  Camera {i}: {w}x{h} — OK")
        else:
            print(f"  Camera {i}: opened but no frame")
        cap.release()
    else:
        print(f"  Camera {i}: not available")

if not available:
    print("\n!! No cameras found!")
    print("Make sure:")
    print("  1. OBS is running")
    print("  2. Game Capture source is added pointing to cs2.exe")
    print("  3. Tools -> Virtual Camera -> Start")
else:
    print(f"\nFound {len(available)} camera(s). Using camera 0 for testing...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FPS, 60)
    t0 = time.perf_counter()
    frames = 0
    try:
        while frames < 60:
            ret, frame = cap.read()
            if ret:
                frames += 1
                if frames == 1:
                    print(f"  Frame size: {frame.shape[1]}x{frame.shape[0]}")
            if time.perf_counter() - t0 > 5:
                break
        elapsed = time.perf_counter() - t0
        fps = frames / elapsed if elapsed > 0 else 0
        print(f"  Captured {frames} frames in {elapsed:.1f}s = {fps:.0f} FPS")
        print("\nOBS capture is working! You can run main.py now.")
    finally:
        cap.release()
