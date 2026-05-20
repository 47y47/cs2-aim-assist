"""
Download multiple CS2 datasets from Roboflow, filter to head-only labels,
and merge into a single consistent dataset.
"""
import os
import shutil
import re
import ssl
from pathlib import Path

ssl._create_default_https_context = ssl._create_unverified_context

from roboflow import Roboflow

API_KEY = "HZioDqf7DNx3oMWteqZF"
BASE_DIR = Path(__file__).parent.parent
DATA_NEW = BASE_DIR / "data_new"

# Datasets to download: (workspace, project, version)
DATASETS = [
    ("rafael-l", "cs2-aimbot-v11", 1),       # CS2 AIMBOT V11 — Head, Body
    ("ai-cs2", "aim-cs2-ai", 1),              # AIM CS2 AI — ct_body, ct_head, t_body, t_head
    ("cs2-xlaxl", "cs2-33u9n", 1),            # cs2 — head class present
]

HEAD_KEYWORDS = ["head", "ct_head", "t_head", "thead", "cthead", "police-head"]


def download_dataset(rf, workspace, project_name, version, dest_dir):
    """Download a single dataset from Roboflow, return the downloaded path."""
    print(f"\n{'='*60}")
    print(f"Downloading: {workspace}/{project_name} v{version}")
    print(f"{'='*60}")

    project = rf.workspace(workspace).project(project_name)
    try:
        dataset = project.version(version).download("yolov8", location=str(dest_dir))
        loc = Path(dataset.location)
    except Exception as e:
        print(f"  Version download failed: {e}, trying direct...")
        dataset = project.download("yolov8", location=str(dest_dir))
        loc = dest_dir

    print(f"  Downloaded to: {loc}")
    return loc


def detect_head_ids(yaml_path):
    """Parse dataset yaml and find head class IDs."""
    content = yaml_path.read_text()
    class_map = {}

    # Try to parse YAML names section
    in_names = False
    for line in content.split("\n"):
        line_stripped = line.strip()
        if line_stripped.startswith("names:"):
            in_names = True
            continue
        if in_names:
            match = re.match(r'\s*(\d+):\s*(\S+)', line)
            if match:
                idx = int(match.group(1))
                name = match.group(2).strip("'\"")
                class_map[idx] = name.lower()
            elif line_stripped and not line_stripped.startswith('#'):
                if not line_stripped.startswith(('nc:', 'path:', 'train:', 'val:', 'test:')):
                    break

    print(f"  Class mapping: {class_map}")

    head_ids = []
    for idx, name in class_map.items():
        if any(kw in name for kw in HEAD_KEYWORDS):
            head_ids.append(idx)

    return head_ids


def filter_and_copy(dataset_path, output_dir, head_ids, file_counter_start):
    """
    Filter labels to keep only head classes, copy images+labels to flat structure.
    Returns (images_copied, labels_copied, next_counter).
    """
    # Find train/valid/test splits
    splits = {}
    for yaml_file in dataset_path.rglob("data.yaml"):
        yaml_dir = yaml_file.parent
        content = yaml_file.read_text()
        for line in content.split("\n"):
            line = line.strip()
            if line.startswith("train:"):
                p = line.split(":", 1)[1].strip()
                splits["train"] = (yaml_dir / p).resolve()
            elif line.startswith("val:") or line.startswith("valid:"):
                p = line.split(":", 1)[1].strip()
                splits["valid"] = (yaml_dir / p).resolve()
            elif line.startswith("test:"):
                p = line.split(":", 1)[1].strip()
                splits["test"] = (yaml_dir / p).resolve()

    # If no splits found, look for label directories directly
    if not splits:
        for subdir in dataset_path.rglob("labels"):
            rel = subdir.relative_to(dataset_path)
            name = rel.parts[0] if len(rel.parts) > 1 else "train"
            splits[name] = subdir.parent  # parent has images/ and labels/

    print(f"  Found splits: {list(splits.keys())}")

    counter = file_counter_start
    total_copied = 0

    for split_name, split_dir in splits.items():
        # Determine output split
        if split_name in ("train", "valid"):
            out_split = split_name
        elif split_name in ("test",):
            out_split = "valid"
        else:
            out_split = "train"

        # Find label files
        label_dir = split_dir / "labels"
        if not label_dir.exists():
            # Try alternative structures
            alt_label = list(split_dir.rglob("labels")) if split_dir.is_dir() else []
            if alt_label:
                label_dir = alt_label[0]
            else:
                print(f"  Warning: no labels found in {split_dir}")
                continue

        label_files = list(label_dir.glob("*.txt"))
        print(f"  Processing {len(label_files)} files in {split_name}...")

        for lf in label_files:
            lines = lf.read_text().strip().split("\n")
            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if not parts:
                    continue
                cls_id = int(parts[0])
                if cls_id in head_ids:
                    new_lines.append(f"0 {' '.join(parts[1:])}")

            if not new_lines:
                continue  # Skip images with no head labels

            # Copy image
            img_copied = False
            for ext in [".jpg", ".jpeg", ".png"]:
                # Try various image locations
                img_dir = split_dir / "images"
                if not img_dir.exists():
                    # Images might be alongside labels
                    alt_img = list(split_dir.rglob("images"))
                    if alt_img:
                        img_dir = alt_img[0]

                stem = lf.stem
                candidates = list(img_dir.glob(stem + ".*"))
                for cand in candidates:
                    if cand.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                        new_name = f"img_{counter:06d}{cand.suffix.lower()}"
                        shutil.copy2(cand, output_dir / "images" / out_split / new_name)
                        img_copied = True
                        break
                if img_copied:
                    break

            if not img_copied:
                continue

            # Write label
            label_out = output_dir / "labels" / out_split / f"img_{counter:06d}.txt"
            label_out.write_text("\n".join(new_lines) + "\n")

            counter += 1
            total_copied += 1

    return total_copied, counter


def main():
    rf = Roboflow(api_key=API_KEY)

    # Create output structure
    for split in ["train", "valid"]:
        (DATA_NEW / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATA_NEW / "labels" / split).mkdir(parents=True, exist_ok=True)

    counter = 0
    total_all = 0
    temp_base = BASE_DIR / "temp_datasets"
    temp_base.mkdir(exist_ok=True)

    for workspace, project_name, version in DATASETS:
        temp_dir = temp_base / f"{workspace}_{project_name}"
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        temp_dir.mkdir(parents=True)

        try:
            dataset_path = download_dataset(rf, workspace, project_name, version, temp_dir)

            # Find yaml
            yaml_files = list(dataset_path.rglob("*.yaml"))
            if not yaml_files:
                print("  No yaml found, skipping")
                continue

            head_ids = detect_head_ids(yaml_files[0])
            if not head_ids:
                print("  No head classes found, skipping")
                continue
            print(f"  Head class IDs: {head_ids}")

            copied, counter = filter_and_copy(dataset_path, DATA_NEW, head_ids, counter)
            total_all += copied
            print(f"  -> Copied {copied} images (total: {total_all})")

        except Exception as e:
            print(f"  ERROR downloading {workspace}/{project_name}: {e}")
            import traceback
            traceback.print_exc()

    # Write data.yaml
    yaml_out = DATA_NEW / "data.yaml"
    yaml_out.write_text(f"""# CS2 Enemy Head Detection — Merged Dataset
# Sources: CS2 AIMBOT V11, AIM CS2 AI, cs2-xlaxl
train: images/train
val: images/valid

nc: 1
names:
  0: enemy_head
""")

    # Count
    train_imgs = len(list((DATA_NEW / "images" / "train").glob("*")))
    valid_imgs = len(list((DATA_NEW / "images" / "valid").glob("*")))
    print(f"\n{'='*60}")
    print(f"Done! Merged dataset: {train_imgs} train + {valid_imgs} valid = {total_all} images")
    print(f"Output: {DATA_NEW}")

    # Cleanup
    if temp_base.exists():
        shutil.rmtree(temp_base)


if __name__ == "__main__":
    main()
