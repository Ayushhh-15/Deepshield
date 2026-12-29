import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

# ---------------- settings ----------------
SEED = 42
ROOT = Path(r"S:\DeepShield\data\processed")
MODELS = Path(r"S:\DeepShield\models")
METRICS = Path(r"S:\DeepShield\results\metrics")
EPOCHS = 8
BATCH = 32
LR = 3e-4
WORKERS = 0          # 0 is safest on Windows; raise to 2-4 later if you want speed
# ------------------------------------------

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class FaceSet(Dataset):
    def __init__(self, split, tf):
        self.items = []
        for label, cls in enumerate(["real", "fake"]):
            for p in sorted((ROOT / split / cls).glob("*.jpg")):
                self.items.append((p, label))
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def evaluate(model, loader, device, loss_fn):
    model.eval()
    probs, labels, total = [], [], 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x).squeeze(1)
                loss = loss_fn(out.float(), y.float())
            total += loss.item() * len(y)
            probs.extend(torch.sigmoid(out.float()).cpu().tolist())
            labels.extend(y.cpu().tolist())
    probs, labels = np.array(probs), np.array(labels)
    acc = float(((probs > 0.5) == labels).mean())
    auc = float(roc_auc_score(labels, probs))
    return total / len(labels), acc, auc


def main():
    seed_all(SEED)
    MODELS.mkdir(exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    train_tf = transforms.Compose([
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_ds, val_ds = FaceSet("train", train_tf), FaceSet("valid", eval_tf)
    g = torch.Generator().manual_seed(SEED)
    train_dl = DataLoader(train_ds, BATCH, shuffle=True, num_workers=WORKERS,
                          pin_memory=True, generator=g)
    val_dl = DataLoader(val_ds, BATCH, shuffle=False, num_workers=WORKERS, pin_memory=True)
    print(f"train={len(train_ds)}  valid={len(val_ds)}")

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    model.to(device)

    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda")

    history, best_auc = [], -1.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y in tqdm(train_dl, desc=f"epoch {epoch}/{EPOCHS}"):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x).squeeze(1)
                loss = loss_fn(out.float(), y.float())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * len(y)
            n += len(y)
        sched.step()

        val_loss, val_acc, val_auc = evaluate(model, val_dl, device, loss_fn)
        row = {"epoch": epoch, "train_loss": run_loss / n, "val_loss": val_loss,
               "val_acc": val_acc, "val_auc": val_auc, "seconds": time.time() - t0}
        history.append(row)
        print(row)

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), MODELS / "effb0_best.pt")
            print(f"  saved best checkpoint (val_auc={val_auc:.4f})")

        with open(METRICS / "train_history.json", "w") as f:
            json.dump(history, f, indent=1)

    with open(METRICS / "train_config.json", "w") as f:
        json.dump({"seed": SEED, "epochs": EPOCHS, "batch": BATCH, "lr": LR,
                   "model": "efficientnet_b0 (ImageNet pretrained)",
                   "labels": {"real": 0, "fake": 1}, "best_val_auc": best_auc}, f, indent=1)
    print("Done. Best val AUC:", best_auc)


if __name__ == "__main__":
    main()