import json, time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import models
from torch.utils.data import DataLoader, WeightedRandomSampler

from step1_prepare_and_fuse import (
    FusedDRDataset, get_transforms, OUTPUT_DIR, CLASS_NAMES
)

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 5
NUM_EPOCHS  = 30
BATCH_SIZE  = 32
IMAGE_SIZE  = 224
LR          = 1e-4
AUX_LAMBDA  = 0.3
NUM_WORKERS = 0
SAVE_PATH   = OUTPUT_DIR / "best_fused_dr_model.pth"


# ── Model ────────────────────────────────────────────────────
class SourceAwareDRNet(nn.Module):
    """
    Novel dual-head EfficientNet-B3.
    Primary head  -> DR severity (0-4)
    Auxiliary head -> dataset source (cls224 / detection / official)
    Auxiliary head used only during training to push backbone
    toward camera-agnostic retinal features.
    """
    def __init__(self, num_classes=5, num_sources=3, dropout=0.4):
        super().__init__()
        backbone    = models.efficientnet_b3(
            weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1
        )
        feature_dim = backbone.classifier[1].in_features  # 1536
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.pool     = nn.AdaptiveAvgPool2d(1)
        self.dropout  = nn.Dropout(p=dropout)
        self.primary_head = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes)
        )
        self.aux_head = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_sources)
        )

    def forward(self, x, return_aux=False):
        f = self.pool(self.backbone(x)).flatten(1)
        f = self.dropout(f)
        if return_aux:
            return self.primary_head(f), self.aux_head(f)
        return self.primary_head(f)


# ── Loss ─────────────────────────────────────────────────────
def build_loss(cw):
    w = torch.tensor([cw[i] for i in range(NUM_CLASSES)], dtype=torch.float32).to(DEVICE)
    return nn.CrossEntropyLoss(weight=w), nn.CrossEntropyLoss()


def map_source(source_ids):
    m = torch.zeros_like(source_ids)
    m[source_ids == 1] = 1
    m[source_ids >= 2] = 2
    return m


# ── Train one epoch ──────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, ploss, aloss):
    model.train()
    total_loss = correct = total = 0
    for batch in loader:
        use_aux = len(batch) == 3
        images  = batch[0].to(DEVICE)
        labels  = batch[1].to(DEVICE)
        optimizer.zero_grad()
        if use_aux:
            src = map_source(batch[2]).to(DEVICE)
            pl, al = model(images, return_aux=True)
            loss   = ploss(pl, labels) + AUX_LAMBDA * aloss(al, src)
        else:
            pl   = model(images, return_aux=False)
            loss = ploss(pl, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct    += (pl.argmax(1) == labels).sum().item()
        total      += images.size(0)
    return total_loss / total, correct / total


# ── Evaluate ─────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, ploss):
    model.eval()
    total_loss = 0
    preds, labs = [], []
    for batch in loader:
        images = batch[0].to(DEVICE)
        labels = batch[1].to(DEVICE)
        logits = model(images, return_aux=False)
        total_loss += ploss(logits, labels).item() * images.size(0)
        preds.extend(logits.argmax(1).cpu().numpy())
        labs.extend(labels.cpu().numpy())
    avg_loss = total_loss / len(loader.dataset)
    accuracy = float(np.mean(np.array(preds) == np.array(labs)))
    kappa    = cohen_kappa_score(labs, preds, weights="quadratic")
    return avg_loss, accuracy, kappa, preds, labs


# ── Train ────────────────────────────────────────────────────
def train():
    print("=" * 55)
    print(f"  Source-Aware DR Training  |  Device: {DEVICE}")
    print("=" * 55)

    with open(OUTPUT_DIR / "class_weights.json") as f:
        cw = {int(k): float(v) for k, v in json.load(f).items()}

    train_df = pd.read_csv(OUTPUT_DIR / "fused_train.csv")
    valid_df = pd.read_csv(OUTPUT_DIR / "fused_valid.csv")

    train_ds = FusedDRDataset(
        train_df, transform=get_transforms("train", IMAGE_SIZE), return_source=True
    )
    valid_ds = FusedDRDataset(
        valid_df, transform=get_transforms("valid", IMAGE_SIZE), return_source=False
    )

    sampler      = WeightedRandomSampler(train_ds.get_sample_weights(), len(train_ds))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=NUM_WORKERS, pin_memory=False)
    valid_loader = DataLoader(valid_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=False)

    model     = SourceAwareDRNet(num_classes=NUM_CLASSES).to(DEVICE)
    ploss, aloss = build_loss(cw)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

    best_kappa = -1.0
    history    = []

    print(f"\n  Epochs      : {NUM_EPOCHS}")
    print(f"  Batch size  : {BATCH_SIZE}")
    print(f"  Train size  : {len(train_ds)}")
    print(f"  Valid size  : {len(valid_ds)}\n")

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        tl, ta = train_one_epoch(model, train_loader, optimizer, ploss, aloss)
        vl, va, vk, _, _ = evaluate(model, valid_loader, ploss)
        scheduler.step()
        elapsed = time.time() - t0

        print(f"  Epoch [{epoch:02d}/{NUM_EPOCHS}]  "
              f"train_loss={tl:.4f}  train_acc={ta:.4f}  |  "
              f"val_loss={vl:.4f}  val_acc={va:.4f}  val_kappa={vk:.4f}  "
              f"({elapsed:.1f}s)")

        history.append({
            "epoch": epoch, "train_loss": round(tl, 4), "train_acc": round(ta, 4),
            "val_loss": round(vl, 4), "val_acc": round(va, 4), "val_kappa": round(vk, 4)
        })

        if vk > best_kappa:
            best_kappa = vk
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_kappa": vk, "val_acc": va, "class_weights": cw
            }, SAVE_PATH)
            print(f"    >> Best model saved  (kappa={vk:.4f})")

    pd.DataFrame(history).to_csv(OUTPUT_DIR / "training_history.csv", index=False)
    print(f"\n  Training done. Best val kappa: {best_kappa:.4f}")
    print(f"  Model saved to: {SAVE_PATH}")


# ── Test evaluation ──────────────────────────────────────────
def evaluate_test():
    print("\n" + "=" * 55)
    print("  Final Test Set Evaluation")
    print("=" * 55)

    ckpt  = torch.load(SAVE_PATH, map_location=DEVICE)
    model = SourceAwareDRNet(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])

    with open(OUTPUT_DIR / "class_weights.json") as f:
        cw = {int(k): float(v) for k, v in json.load(f).items()}

    test_df  = pd.read_csv(OUTPUT_DIR / "fused_test.csv")
    test_ds  = FusedDRDataset(test_df, transform=get_transforms("test", IMAGE_SIZE))
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=NUM_WORKERS)

    ploss, _ = build_loss(cw)
    _, acc, kappa, preds, labs = evaluate(model, test_loader, ploss)

    print(f"\n  Test Accuracy         : {acc:.4f}")
    print(f"  Quadratic Kappa       : {kappa:.4f}")
    print(f"\n{classification_report(labs, preds, target_names=[CLASS_NAMES[i] for i in range(NUM_CLASSES)])}")

    cm = confusion_matrix(labs, preds)
    print(f"  Confusion Matrix:\n{cm}")

    results = {
        "test_accuracy": round(acc, 4),
        "test_kappa":    round(kappa, 4),
        "confusion_matrix": cm.tolist()
    }
    with open(OUTPUT_DIR / "test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to: {OUTPUT_DIR / 'test_results.json'}")


# ── Main ─────────────────────────────────────────────────────
if __name__ == "__main__":
    train()
    evaluate_test()
