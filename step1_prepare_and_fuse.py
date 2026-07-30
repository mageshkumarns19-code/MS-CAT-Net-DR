import os, re, json, random
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image

BASE        = Path(r"E:\Research\28.07.26\Dataset")
DS1_ROOT    = BASE / "Diabetic Retinopathy 224x224"
DS2_ROOT    = BASE / "Diabetic Retinopathy Detection" / "resized_train"
DS3_ROOT    = BASE / "Diabetic Retinopathy"
DS3_CSV     = DS3_ROOT / "DR_id.csv"
OUTPUT_DIR  = BASE / "Fused_DR_Dataset"
SEED        = 42
CLASS_NAMES     = {0:"No_DR", 1:"Mild", 2:"Moderate", 3:"Severe", 4:"Proliferate_DR"}
FOLDER_TO_LABEL = {v: k for k, v in CLASS_NAMES.items()}


# ── DS1: class-organised 224x224 folders ────────────────────
def build_ds1_manifest():
    records = []
    for folder_name, label in FOLDER_TO_LABEL.items():
        folder = DS1_ROOT / folder_name
        if not folder.exists():
            continue
        for img_path in folder.glob("*.*"):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                records.append({
                    "image_path": str(img_path),
                    "label":      label,
                    "source":     "cls224",
                    "id_code":    img_path.stem
                })
    print(f"  [DS1] {len(records)} images from class folders")
    return records


# ── DS2: detection pool — no matching labels, kept as unlabelled ─
def build_ds2_manifest():
    records = []
    for img_path in DS2_ROOT.glob("*.*"):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        records.append({
            "image_path": str(img_path),
            "label":      -1,           # unlabelled
            "source":     "detection",
            "id_code":    img_path.stem
        })
    print(f"  [DS2] {len(records)} images (unlabelled — no matching label CSV found)")
    return records


# ── DS3: official pre-split with DR_id.csv labels ───────────
def build_ds3_manifest():
    dr_csv = pd.read_csv(DS3_CSV)
    label_lookup = dict(zip(dr_csv["id_code"].str.strip(), dr_csv["diagnosis"].astype(int)))
    records = []
    for split in ["train", "valid", "test"]:
        split_dir = DS3_ROOT / split
        if not split_dir.exists():
            continue
        for img_path in split_dir.glob("*.*"):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            id_code = img_path.stem.strip()
            records.append({
                "image_path": str(img_path),
                "label":      label_lookup.get(id_code, -1),
                "source":     f"official_{split}",
                "id_code":    id_code
            })
    print(f"  [DS3] {len(records)} images from train/valid/test splits")
    return records


# ── Master manifest ──────────────────────────────────────────
def build_master_manifest():
    print("\n-- Building master manifest --")
    df1 = pd.DataFrame(build_ds1_manifest())
    df2 = pd.DataFrame(build_ds2_manifest())
    df3 = pd.DataFrame(build_ds3_manifest())

    # DS1 and DS3 share the same images; de-duplicate keeping DS3
    # (official split tag is more valuable for reproducibility)
    labelled_pool = pd.concat([df1, df3], ignore_index=True)
    labelled_pool = (labelled_pool[labelled_pool["label"] >= 0]
                     .sort_values("source")
                     .drop_duplicates(subset="id_code", keep="last"))

    unlabelled_pool = df2  # DS2 — all unlabelled

    print(f"\n  Labelled images  : {len(labelled_pool)}")
    print(f"  Unlabelled (DS2) : {len(unlabelled_pool)}")
    print("\n  Source breakdown (labelled):")
    for src, cnt in labelled_pool["source"].value_counts().items():
        print(f"    {src:<22}: {cnt}")
    print("\n  Class distribution:")
    for lbl, cnt in sorted(labelled_pool["label"].value_counts().items()):
        print(f"    {CLASS_NAMES[lbl]:<22}: {cnt}")

    return labelled_pool, unlabelled_pool


# ── Preserve DS3 official split exactly ─────────────────────
def create_fused_splits(labelled_df):
    print("\n-- Creating fused splits --")

    # DS1 images that do NOT appear in DS3 (new images to add)
    ds3_ids   = set(labelled_df[labelled_df["source"].str.startswith("official")]["id_code"])
    ds1_extra = labelled_df[
        (labelled_df["source"] == "cls224") &
        (~labelled_df["id_code"].isin(ds3_ids))
    ]

    # Official DS3 splits
    ds3_train = labelled_df[labelled_df["source"] == "official_train"]
    ds3_valid = labelled_df[labelled_df["source"] == "official_valid"]
    ds3_test  = labelled_df[labelled_df["source"] == "official_test"]

    print(f"  DS3 official  — train:{len(ds3_train)}  valid:{len(ds3_valid)}  test:{len(ds3_test)}")
    print(f"  DS1 extra images not in DS3: {len(ds1_extra)}")

    if len(ds1_extra) > 0:
        # Split DS1 extras 80/10/10 and add to official splits
        from sklearn.model_selection import train_test_split
        t, temp = train_test_split(ds1_extra, test_size=0.20,
                                   stratify=ds1_extra["label"], random_state=SEED)
        v, te   = train_test_split(temp, test_size=0.50,
                                   stratify=temp["label"], random_state=SEED)
        train_df = pd.concat([ds3_train, t],  ignore_index=True)
        valid_df = pd.concat([ds3_valid, v],  ignore_index=True)
        test_df  = pd.concat([ds3_test,  te], ignore_index=True)
    else:
        # DS1 and DS3 are identical — use DS3 official split as-is
        train_df = ds3_train.copy()
        valid_df = ds3_valid.copy()
        test_df  = ds3_test.copy()
        print("  DS1 == DS3 (same images). Using DS3 official split directly.")

    print(f"\n  Final — train:{len(train_df)}  valid:{len(valid_df)}  test:{len(test_df)}")
    return train_df, valid_df, test_df


# ── Save CSVs and class weights ──────────────────────────────
def save_manifests(train_df, valid_df, test_df, labelled_df, unlabelled_df):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(OUTPUT_DIR      / "fused_train.csv",      index=False)
    valid_df.to_csv(OUTPUT_DIR       / "fused_valid.csv",      index=False)
    test_df.to_csv(OUTPUT_DIR        / "fused_test.csv",       index=False)
    labelled_df.to_csv(OUTPUT_DIR    / "fused_master.csv",     index=False)
    unlabelled_df.to_csv(OUTPUT_DIR  / "fused_unlabelled.csv", index=False)

    class_counts = train_df["label"].value_counts().sort_index()
    total        = class_counts.sum()
    weights      = {int(k): round(total / (5 * v), 4) for k, v in class_counts.items()}
    with open(OUTPUT_DIR / "class_weights.json", "w") as f:
        json.dump(weights, f, indent=2)

    print(f"\n  All files saved to : {OUTPUT_DIR}")
    print(f"  Class weights      : {weights}")
    return weights


# ── PyTorch Dataset ──────────────────────────────────────────
class FusedDRDataset(Dataset):
    SOURCE_IDS = {
        "cls224": 0, "detection": 1,
        "official_train": 2, "official_valid": 3, "official_test": 4
    }

    def __init__(self, manifest_df, transform=None, return_source=False):
        self.df            = manifest_df.reset_index(drop=True)
        self.transform     = transform
        self.return_source = return_source

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(row["label"], dtype=torch.long)
        if self.return_source:
            src = torch.tensor(self.SOURCE_IDS.get(row["source"], -1), dtype=torch.long)
            return image, label, src
        return image, label

    def get_sample_weights(self):
        class_counts = Counter(self.df["label"].tolist())
        total        = sum(class_counts.values())
        cw           = {cls: total / (5 * cnt) for cls, cnt in class_counts.items()}
        return [cw[row["label"]] for _, row in self.df.iterrows()]


# ── Transforms ───────────────────────────────────────────────
def get_transforms(split="train", image_size=224):
    if split == "train":
        return transforms.Compose([
            transforms.Resize((image_size + 20, image_size + 20)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# ── Main ─────────────────────────────────────────────────────
if __name__ == "__main__":
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("=" * 55)
    print("  DR Dataset Fusion Pipeline")
    print("=" * 55)

    labelled_df, unlabelled_df = build_master_manifest()
    train_df, valid_df, test_df = create_fused_splits(labelled_df)
    save_manifests(train_df, valid_df, test_df, labelled_df, unlabelled_df)

    print("\n-- Verifying DataLoader --")
    train_ds = FusedDRDataset(train_df, transform=get_transforms("train"))
    loader   = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=0)
    images, labels = next(iter(loader))
    print(f"  Batch shape : {images.shape}")
    print(f"  Labels      : {labels.tolist()}")
    print("\nFusion complete. Download and run step2_model_and_train.py next.")
