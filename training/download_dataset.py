"""
Download CS2 dataset from Roboflow and filter to keep only head classes.
Merges CT_HEAD and T_HEAD into a single "enemy_head" class.
"""
import os
import shutil
from pathlib import Path
from roboflow import Roboflow

API_KEY = "HZioDqf7DNx3oMWteqZF"
WORKSPACE = "jasii-tay"
PROJECT = "cs2-xs9b3-m62z3"
DATA_DIR = Path(__file__).parent.parent / "data"

# 1. Download dataset in YOLOv8 format
print("Downloading dataset from Roboflow...")
rf = Roboflow(api_key=API_KEY)
project = rf.workspace(WORKSPACE).project(PROJECT)

# Try version 1 first, fall back to unversioned download
try:
    dataset = project.version(1).download("yolov8", location=str(DATA_DIR))
    print(f"Downloaded version 1 to {dataset.location}")
except Exception as e:
    print(f"Version download failed: {e}")
    print("Trying direct download...")
    dataset = project.download("yolov8", location=str(DATA_DIR))

# 2. Find the downloaded data directory
dataset_path = Path(dataset.location) if hasattr(dataset, 'location') else DATA_DIR
print(f"Dataset location: {dataset_path}")

# Find the yaml file
yaml_files = list(dataset_path.rglob("data.yaml"))
if not yaml_files:
    yaml_files = list(dataset_path.rglob("*.yaml"))
    yaml_files = [f for f in yaml_files if f.name != "data.yaml"] or yaml_files

if yaml_files:
    yaml_path = yaml_files[0]
    print(f"Found dataset yaml: {yaml_path}")
else:
    print("Could not find dataset yaml, checking directory structure...")
    for root, dirs, files in os.walk(str(dataset_path)):
        print(f"  {root}: {dirs[:5]} | {files[:5]}")
    raise FileNotFoundError("No dataset yaml found")

# 3. Read and update the yaml: keep only head classes → single enemy_head
original_yaml = yaml_path.read_text()
print(f"\nOriginal yaml:\n{original_yaml}")

# The original classes are: CT, CT_HEAD, T, T_HEAD (usually in this order)
# We want to merge CT_HEAD and T_HEAD into "enemy_head"
# New class mapping: keep only head annotations, map to class 0 = enemy_head
new_yaml_content = """# CS2 Enemy Head Detection Dataset
# Original: CT=0, CT_HEAD=1, T=2, T_HEAD=3 (or similar)
# Filtered: only head classes -> enemy_head=0

path: .
train: train/images
val: valid/images
test: test/images

nc: 1
names:
  0: enemy_head
"""
yaml_path.write_text(new_yaml_content)
print("Updated yaml to single class: enemy_head")

# 4. Filter label files: keep only head annotations (class 1 and 3 typically)
# Map depends on original class ordering. Let's detect it.
label_dirs = list(dataset_path.rglob("labels"))
print(f"\nFound {len(label_dirs)} label directories")

# Figure out class mapping from original yaml
import re
class_map = {}
orig_lines = original_yaml.split("\n")
in_names = False
class_idx = 0
for line in orig_lines:
    if line.strip().startswith("names:"):
        in_names = True
        continue
    if in_names:
        match = re.match(r'\s*(\d+):\s*(\S+)', line)
        if match:
            idx = int(match.group(1))
            name = match.group(2)
            class_map[idx] = name
            class_idx = idx + 1
        elif line.strip() and not line.strip().startswith('#'):
            if class_idx == 0:
                continue
            break

print(f"Detected class mapping: {class_map}")

# Identify which IDs are head classes
head_ids = [idx for idx, name in class_map.items() if 'HEAD' in name.upper()]
body_ids = [idx for idx, name in class_map.items() if 'HEAD' not in name.upper()]
print(f"Head class IDs: {head_ids}, Body class IDs: {body_ids}")

# Process all label files
total_removed = 0
total_kept = 0
empty_images = []

for label_dir in label_dirs:
    label_files = list(label_dir.glob("*.txt"))
    print(f"  Processing {len(label_files)} label files in {label_dir}...")

    for label_file in label_files:
        lines = label_file.read_text().strip().split("\n")
        if not lines or lines == ['']:
            continue

        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            class_id = int(parts[0])
            if class_id in head_ids:
                # Map to class 0 (enemy_head)
                new_lines.append(f"0 {' '.join(parts[1:])}")
                total_kept += 1
            else:
                total_removed += 1

        if new_lines:
            label_file.write_text("\n".join(new_lines) + "\n")
        else:
            # No heads in this image — need to remove the image too
            label_file.unlink()  # Delete empty label
            # Also remove corresponding image
            for img_ext in ['.jpg', '.jpeg', '.png']:
                img_path = label_file.parent.parent / "images" / label_file.with_suffix(img_ext).name
                if img_path.exists():
                    img_path.unlink()
                    empty_images.append(img_path.name)
                    break

print(f"\nFiltering complete:")
print(f"  Kept {total_kept} head annotations")
print(f"  Removed {total_removed} body annotations")
print(f"  Removed {len(empty_images)} images with no head labels")

# 5. Verify final structure
print("\nFinal dataset structure:")
for root, dirs, files in os.walk(str(dataset_path)):
    level = root.replace(str(dataset_path), '').count(os.sep)
    indent = ' ' * 2 * level
    print(f'{indent}{os.path.basename(root)}/')
    if level > 3:
        continue
    for file in files[:5]:
        print(f'{indent}  {file}')
    if len(files) > 5:
        print(f'{indent}  ... ({len(files)} files)')

print("\nDone! Dataset ready for training.")
