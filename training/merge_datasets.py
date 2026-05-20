"""
Merge original CS2 dataset with 3 small Roboflow datasets (head-only),
creating a unified dataset in data_new/.
"""
import ssl
import shutil
from pathlib import Path

ssl._create_default_https_context = ssl._create_unverified_context

from roboflow import Roboflow

API_KEY = "HZioDqf7DNx3oMWteqZF"
BASE = Path(__file__).parent.parent
DATA_ORIG = BASE / "data"
DATA_NEW = BASE / "data_new"

# New datasets to download and merge
NEW_DATASETS = [
    ("rafael-l", "cs2-aimbot-v11", 1, [1]),           # Head=class 1
    ("ai-cs2", "aim-cs2-ai", 1, [1, 3]),              # ct_head=1, t_head=3
    ("cs2-xlaxl", "cs2-33u9n", 1, [1, 3]),            # head=1, police-head=3
]


def copy_original():
    """Copy original filtered dataset to data_new."""
    print("Copying original dataset...")
    for split in ["train", "valid", "test"]:
        src_img = DATA_ORIG / split / "images"
        src_lbl = DATA_ORIG / split / "labels"
        if not src_img.exists():
            continue
        # Map 'test' to 'valid' in output (keep train/valid split)
        out_split = "valid" if split == "test" else split
        dst_img = DATA_NEW / "images" / out_split
        dst_lbl = DATA_NEW / "labels" / out_split
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)

        for img in src_img.iterdir():
            if img.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                shutil.copy2(img, dst_img / img.name)
        for lbl in src_lbl.iterdir():
            if lbl.suffix == ".txt":
                shutil.copy2(lbl, dst_lbl / lbl.name)
        imgs = len(list(dst_img.iterdir()))
        lbls = len(list(dst_lbl.iterdir()))
        print(f"  {split} -> {out_split}: {imgs} images, {lbls} labels")


def download_and_merge():
    """Download new datasets, filter to head-only, merge into data_new."""
    rf = Roboflow(api_key=API_KEY)
    counter = 0

    for workspace, project_name, version, head_ids in NEW_DATASETS:
        print(f"\nDownloading {workspace}/{project_name}...")
        try:
            project = rf.workspace(workspace).project(project_name)
            dataset = project.version(version).download("yolov8", location=str(BASE / "_temp_dl"))
            loc = Path(dataset.location)
        except Exception as e:
            print(f"  Download failed: {e}")
            continue

        # Process each split
        for split in ["train", "valid", "test"]:
            split_dir = loc / split
            if not split_dir.exists():
                continue

            img_dir = split_dir / "images"
            lbl_dir = split_dir / "labels"
            if not img_dir.exists() or not lbl_dir.exists():
                continue

            out_split = "valid" if split == "test" else split

            for lbl_file in lbl_dir.glob("*.txt"):
                lines = lbl_file.read_text().strip().split("\n")
                new_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    cls_id = int(parts[0])
                    if cls_id in head_ids:
                        new_lines.append(f"0 {' '.join(parts[1:])}")

                if not new_lines:
                    continue

                # Find and copy image
                stem = lbl_file.stem
                img_copied = False
                for cand in img_dir.glob(stem + ".*"):
                    if cand.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                        new_name = f"new_{counter:05d}{cand.suffix.lower()}"
                        shutil.copy2(cand, DATA_NEW / "images" / out_split / new_name)

                        lbl_out = DATA_NEW / "labels" / out_split / f"new_{counter:05d}.txt"
                        lbl_out.write_text("\n".join(new_lines) + "\n")

                        counter += 1
                        img_copied = True
                        break

        # Cleanup temp
        shutil.rmtree(loc, ignore_errors=True)
        print(f"  Added {counter} images so far")

    # Cleanup temp base
    tmp = BASE / "_temp_dl"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)

    return counter


def write_yaml():
    train_imgs = len(list((DATA_NEW / "images" / "train").glob("*")))
    valid_imgs = len(list((DATA_NEW / "images" / "valid").glob("*")))
    (DATA_NEW / "data.yaml").write_text(f"""# CS2 Enemy Head Detection — Merged Dataset
train: images/train
val: images/valid

nc: 1
names:
  0: enemy_head
""")
    return train_imgs, valid_imgs


def main():
    if DATA_NEW.exists():
        shutil.rmtree(DATA_NEW)
    for split in ["train", "valid"]:
        (DATA_NEW / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATA_NEW / "labels" / split).mkdir(parents=True, exist_ok=True)

    copy_original()
    new_count = download_and_merge()
    train_n, valid_n = write_yaml()

    print(f"\n{'='*60}")
    print(f"Merged dataset: {train_n} train + {valid_n} valid")
    print(f"  Original: 3,442 images")
    print(f"  New: {new_count} images")
    print(f"  Total: {train_n + valid_n} images")
    print(f"Output: {DATA_NEW}")


if __name__ == "__main__":
    main()
