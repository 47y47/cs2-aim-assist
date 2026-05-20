"""
Camera scanner — identifies which index is OBS Virtual Camera.
"""
import cv2

print("Available cameras:")
for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        # Get backend name
        backend = cap.getBackendName()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"  Camera {i}: {w}x{h} @ {fps:.0f} FPS (backend: {backend})")

        # Try to read a frame
        ret, frame = cap.read()
        if ret:
            # Check if it looks like a game screen (not solid color webcam)
            mean_val = frame.mean()
            print(f"    Frame OK, mean pixel={mean_val:.0f}")
        cap.release()
    else:
        # Try without DSHOW
        cap2 = cv2.VideoCapture(i)
        if cap2.isOpened():
            w = int(cap2.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap2.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"  Camera {i}: {w}x{h} (MSMF backend)")
            cap2.release()
        else:
            print(f"  Camera {i}: not available")
