# CS2 AI Aim Assist

YOLOv11n-based head detection aim assist for Counter-Strike 2, using OBS Virtual Camera for screen capture.

## Requirements

- **Python** 3.11 (3.14 alpha has C extension incompatibilities)
- **NVIDIA GPU** with CUDA (RTX 3060+ recommended)
- **OBS Studio** with Virtual Camera plugin enabled
- **Counter-Strike 2** running at 1920x1080

## Installation

```bash
pip install opencv-python ultralytics pydirectinput pynput pyyaml
```

## Usage

1. Start OBS Studio and enable **Virtual Camera** (Tools → VirtualCam → Start)
2. In OBS, add a **Game Capture** source pointing to CS2
3. Launch CS2 and enter a game
4. Run the aim assist:

```bash
python main.py
```

Or double-click `run.bat`.

## Controls

| Key | Action |
|-----|--------|
| **Mouse5** (side button) | Hold to aim |
| **F8** | Exit program |

## How It Works

```
OBS Virtual Camera (1920x1080)
    → Center-crop to 1080x1080
    → Resize to 640x640
    → YOLOv11n FP16 inference (CUDA)
    → Target locking (IoU tracking)
    → EMA smoothing
    → Mouse movement (SendInput)
```

## Configuration

Edit `config.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `sensitivity_scale` | 2.0 | Model pixels → mouse counts multiplier |
| `smoothness` | 0.4 | 0=instant, 1=very slow |
| `max_step_size` | 30 | Max mouse counts per frame |
| `dead_zone` | 4 | Stop when error < N pixels |
| `conf_threshold` | 0.25 | YOLO confidence threshold |

## Model

The default model `models/cs2_head_yolov11n.pt` was trained on a CS2 head dataset using YOLOv11n. The model runs at ~15-30ms inference time on RTX 4060 Laptop GPU (FP16).

Training scripts are in `training/`.

## Project Structure

```
game_aim_assist/
├── main.py              # Entry point
├── config.py            # Config dataclasses
├── config.yaml          # User configuration
├── run.bat              # Windows launch script
├── aimbot/              # Mouse driver
├── detector/            # YOLO inference engine
├── screen_capture/      # OBS Virtual Camera capture
├── utils/               # Hotkey manager, FPS meter
├── models/              # Trained YOLO models
├── training/            # Dataset download & training scripts
└── tests/               # Camera scanning utilities
```

## Troubleshooting

**No detections:** Ensure OBS Virtual Camera is started and Game Capture source is pointing to CS2.

**Mouse not moving:** CS2 raw input may block SendInput. Try disabling raw input in CS2 settings.

**Erratic mouse movement:** Adjust `smoothness` higher (e.g., 0.6) and `sensitivity_scale` lower.

**Python segfault on import:** You're likely using Python 3.14. Switch to Python 3.11.

## License

MIT
