"""
Train YOLOv11n on merged CS2 head detection dataset (v2).
Usage: py -3.11 training/train_yolo.py
"""
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

from pathlib import Path
from ultralytics import YOLO

DATA_DIR = Path(__file__).parent.parent / "data_new"
MODELS_DIR = Path(__file__).parent.parent / "models"
YAML_PATH = DATA_DIR / "data.yaml"
BASE_MODEL = MODELS_DIR / "yolo11n.pt"
OUTPUT_NAME = "cs2_head_yolov11n_v3"

def main():
    print(f"Data yaml: {YAML_PATH}")
    print(f"Base model: {BASE_MODEL}")
    print(f"Exists: yaml={YAML_PATH.exists()}, model={BASE_MODEL.exists()}")

    model = YOLO(str(BASE_MODEL))

    results = model.train(
        data=str(YAML_PATH),
        epochs=150,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        cos_lr=True,
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.1,
        copy_paste=0.1,
        patience=30,
        save_period=20,
        val=True,
        project=str(MODELS_DIR),
        name=OUTPUT_NAME,
        exist_ok=True,
    )

    best_pt = MODELS_DIR / OUTPUT_NAME / "weights" / "best.pt"
    print(f"\nTraining complete!")
    print(f"Best model: {best_pt}")

    # Copy best model to models/ root for easy access
    import shutil
    dest = MODELS_DIR / f"{OUTPUT_NAME}.pt"
    shutil.copy2(best_pt, dest)
    print(f"Copied to: {dest}")


if __name__ == "__main__":
    main()
