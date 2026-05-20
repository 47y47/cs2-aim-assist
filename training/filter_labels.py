"""
Filter CS2 dataset labels: keep only head classes (CT_HEAD=1, T_HEAD=3),
merge into single class enemy_head=0. Remove images with no head labels.
"""
import os
from pathlib import Path
import shutil

DATA_DIR = Path("D:/claude ccode/game_aim_assist/data")
HEAD_IDS = {1, 3}  # CT_HEAD=1, T_HEAD=3

splits = ["train", "valid", "test"]
total_kept = 0
total_removed = 0
empty_images = []

for split in splits:
    label_dir = DATA_DIR / split / "labels"
    img_dir = DATA_DIR / split / "images"
    if not label_dir.exists():
        print(f"  {split}: no labels dir, skipping")
        continue

    label_files = list(label_dir.glob("*.txt"))
    split_kept = 0
    split_removed = 0
    split_empty = 0

    for lf in label_files:
        lines = lf.read_text().strip().split("\n")
        new_lines = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            cls_id = int(parts[0])
            if cls_id in HEAD_IDS:
                new_lines.append("0 " + " ".join(parts[1:]))
                split_kept += 1
            else:
                split_removed += 1

        if new_lines:
            lf.write_text("\n".join(new_lines) + "\n")
        else:
            # Remove empty label and corresponding image
            lf.unlink()
            for ext in [".jpg", ".jpeg", ".png"]:
                img_path = img_dir / lf.name.replace(".txt", ext)
                # Handle roboflow naming (file.rf.hash.txt -> file.rf.hash.jpg)
                base = lf.stem
                candidates = list(img_dir.glob(base + ".*"))
                for c in candidates:
                    if c.suffix in [".jpg", ".jpeg", ".png"]:
                        c.unlink()
                        empty_images.append(f"{split}/{c.name}")
            split_empty += 1

    print(f"  {split}: kept {split_kept} head labels, removed {split_removed} body labels, dropped {split_empty} empty images")
    total_kept += split_kept
    total_removed += split_removed

# Update data.yaml
yaml_path = DATA_DIR / "data.yaml"
yaml_path.write_text("""train: ../train/images
val: ../valid/images
test: ../test/images

nc: 1
names:
  0: enemy_head

roboflow:
  workspace: jasii-tay
  project: cs2-xs9b3-o23tj
  version: 1
  license: CC BY 4.0
  url: https://universe.roboflow.com/jasii-tay/cs2-xs9b3-o23tj/dataset/1
""")

print(f"\nDone. Total: kept {total_kept} head annotations, removed {total_removed} body annotations")
print(f"Removed {len(empty_images)} images with no heads")

# Verify final label format
for split in ["train", "valid", "test"]:
    label_dir = DATA_DIR / split / "labels"
    if label_dir.exists():
        files = list(label_dir.glob("*.txt"))
        if files:
            sample = files[0].read_text().strip().split("\n")[0]
            print(f"  {split} sample: {sample} ({len(files)} files)")
