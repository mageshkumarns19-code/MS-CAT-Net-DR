# =============================================================
#  DR Image Fusion Script
#  Copies all images from 3 datasets into one unified folder:
#
#  Fused_DR_Dataset/
#  └── images/
#      ├── No_DR/
#      ├── Mild/
#      ├── Moderate/
#      ├── Severe/
#      ├── Proliferate_DR/
#      └── unlabelled/        <- DS2 images with no label
#
#  Novel contribution:
#    - DS1 (224x224 class folders)  -> labelled by folder name
#    - DS2 (16935 detection images) -> unlabelled/ subfolder
#    - DS3 (train/valid/test split) -> labelled via DR_id.csv
#    - Duplicates handled: DS3 wins over DS1 (same image, 
#      DS3 has official split metadata)
#    - Every copied file renamed: SOURCE__ORIGINALNAME.ext
#      so origin is always traceable
# =============================================================

import os
import re
import shutil
import pandas as pd
from pathlib import Path

# ── PATHS ────────────────────────────────────────────────────
BASE       = Path(r"E:\Research\28.07.26\Dataset")
DS1_ROOT   = BASE / "Diabetic Retinopathy 224x224"
DS2_ROOT   = BASE / "Diabetic Retinopathy Detection" / "resized_train"
DS3_ROOT   = BASE / "Diabetic Retinopathy"
DS3_CSV    = DS3_ROOT / "DR_id.csv"
OUT_ROOT   = BASE / "Fused_DR_Dataset" / "images"

CLASS_NAMES = {
    0: "No_DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferate_DR"
}
FOLDER_TO_LABEL = {v: k for k, v in CLASS_NAMES.items()}
IMG_EXTS        = {".jpg", ".jpeg", ".png"}


def make_output_folders():
    for name in list(CLASS_NAMES.values()) + ["unlabelled"]:
        (OUT_ROOT / name).mkdir(parents=True, exist_ok=True)
    print(f"  Output folder ready: {OUT_ROOT}")


def copy_file(src: Path, dest_folder: Path, prefix: str, seen_ids: set):
    """
    Copy src image to dest_folder.
    Filename: PREFIX__STEM.EXT
    Returns the id (stem) so we can track duplicates.
    """
    stem    = src.stem
    new_name = f"{prefix}__{stem}{src.suffix.lower()}"
    dest    = dest_folder / new_name

    # Skip if already copied (duplicate across datasets)
    if stem in seen_ids:
        return stem, False

    shutil.copy2(src, dest)
    return stem, True


# ── DS1: class-organised 224x224 ────────────────────────────
def fuse_ds1(seen_ids: set):
    print("\n-- Fusing DS1 (224x224 class folders) --")
    copied = skipped = 0
    for folder_name, label in FOLDER_TO_LABEL.items():
        folder = DS1_ROOT / folder_name
        if not folder.exists():
            print(f"  [DS1] Folder not found, skipping: {folder_name}")
            continue
        dest_folder = OUT_ROOT / CLASS_NAMES[label]
        for img_path in folder.glob("*.*"):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            stem, was_copied = copy_file(img_path, dest_folder, "ds1", seen_ids)
            if was_copied:
                seen_ids.add(stem)
                copied += 1
            else:
                skipped += 1
    print(f"  Copied : {copied}  |  Skipped (duplicate): {skipped}")
    return copied


# ── DS2: detection pool (unlabelled) ────────────────────────
def fuse_ds2(seen_ids: set):
    print("\n-- Fusing DS2 (detection — unlabelled) --")
    dest_folder = OUT_ROOT / "unlabelled"
    copied = 0
    for img_path in DS2_ROOT.glob("*.*"):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        # DS2 images have unique patient_id_side format — always copy
        new_name = f"ds2__{img_path.stem}{img_path.suffix.lower()}"
        dest     = dest_folder / new_name
        if not dest.exists():
            shutil.copy2(img_path, dest)
            copied += 1
    print(f"  Copied : {copied}")
    return copied


# ── DS3: official split with DR_id.csv labels ───────────────
def fuse_ds3(seen_ids: set):
    print("\n-- Fusing DS3 (train/valid/test with labels) --")
    dr_csv       = pd.read_csv(DS3_CSV)
    label_lookup = dict(zip(
        dr_csv["id_code"].str.strip(),
        dr_csv["diagnosis"].astype(int)
    ))
    copied = skipped = unlabelled = 0
    for split in ["train", "valid", "test"]:
        split_dir = DS3_ROOT / split
        if not split_dir.exists():
            continue
        for img_path in split_dir.glob("*.*"):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            id_code = img_path.stem.strip()
            label   = label_lookup.get(id_code, -1)
            if label == -1:
                unlabelled += 1
                continue
            dest_folder  = OUT_ROOT / CLASS_NAMES[label]
            stem, was_copied = copy_file(img_path, dest_folder, f"ds3_{split}", seen_ids)
            if was_copied:
                seen_ids.add(stem)
                copied += 1
            else:
                skipped += 1
    print(f"  Copied : {copied}  |  Skipped (duplicate): {skipped}  |  No label: {unlabelled}")
    return copied


# ── Summary ──────────────────────────────────────────────────
def print_summary():
    print("\n" + "=" * 55)
    print("  FUSION SUMMARY")
    print("=" * 55)
    total = 0
    for class_name in list(CLASS_NAMES.values()) + ["unlabelled"]:
        folder = OUT_ROOT / class_name
        count  = len([f for f in folder.glob("*.*") if f.suffix.lower() in IMG_EXTS])
        total += count
        print(f"  {class_name:<20} : {count} images")
    print(f"  {'TOTAL':<20} : {total} images")
    print(f"\n  Location: {OUT_ROOT}")
    print("\n  Prefix key:")
    print("    ds1__     = from Diabetic Retinopathy 224x224")
    print("    ds2__     = from Diabetic Retinopathy Detection")
    print("    ds3_train = from Diabetic Retinopathy / train")
    print("    ds3_valid = from Diabetic Retinopathy / valid")
    print("    ds3_test  = from Diabetic Retinopathy / test")


# ── Main ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  DR Image Fusion — Physical Copy")
    print("=" * 55)

    make_output_folders()

    seen_ids = set()

    # DS3 first so it wins over DS1 on duplicates
    fuse_ds3(seen_ids)
    fuse_ds1(seen_ids)
    fuse_ds2(seen_ids)

    print_summary()
    print("\nDone. All images fused into Fused_DR_Dataset/images/")
