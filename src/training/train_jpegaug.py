import io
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
EPOCHS = 10
BATCH = 32
LR = 3e-4
WORKERS = 0
JPEG_PROB = 0.8          # chance a training image is recompressed
JPEG_RANGE = (50, 95)    # random quality range
# ------------------------------------------

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def jpeg(img, q):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class FaceSet(Dataset):
    """mode: 'train' (random jpeg), 'clean' (no change), 'q70' (fixed q=70)."""

    def __init__(self, split, mode):
        self.items = [(p, l) for l, c in enumerate(["real", "fake"])
                      for p in sorted((ROOT / split / c).glob("*.jpg"))]
        self.mode = mode
        if mode == "train":
            self.tf = transforms.Compose([
                transforms.RandomCrop(224), transforms.RandomHorizontalFlip(),
                transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        else:
            self.tf = transforms.Compose([
                transforms.CenterCrop(224), transforms.ToTensor(),
                transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = Image.open(p).convert("RGB")
        if self.mode == "train" and random.random() < JPEG_PROB:
            img = jpeg(img, random.randint(*JPEG_RANGE))
        elif self.mode == "q70":
            img = jpeg(img, 70)
        return self.tf(img), y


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
    return (total / len(labels), float(((probs > 0.5) == labels).mean()),
            float(roc_auc_score(labels, probs)))


def main():
    seed_all(SEED)
    MODELS.mkdir(exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    train_ds = FaceSet("train", "train")
    g = torch.Generator().manual_seed(SEED)
    train_dl = DataLoader(train_ds, BATCH, shuffle=True, num_workers=WORKERS,
                          pin_memory=True, generator=g)
    val_clean = DataLoader(FaceSet("valid", "clean"), BATCH, num_workers=WORKERS)
    val_q70 = DataLoader(FaceSet("valid", "q70"), BATCH, num_workers=WORKERS)
    print(f"train={len(train_ds)}")

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    model.to(device)

    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda")

    history, best_score = [], -1.0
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

        _, c_acc, c_auc = evaluate(model, val_clean, device, loss_fn)
        _, q_acc, q_auc = evaluate(model, val_q70, device, loss_fn)
        score = (c_acc + q_acc) / 2          # checkpoint selection: clean + q70 accuracy
        row = {"epoch": epoch, "train_loss": run_loss / n,
               "val_clean_acc": c_acc, "val_clean_auc": c_auc,
               "val_q70_acc": q_acc, "val_q70_auc": q_auc,
               "score": score, "seconds": time.time() - t0}
        history.append(row)
        print(row)

        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), MODELS / "effb0_jpegaug.pt")
            print(f"  saved best checkpoint (score={score:.4f})")
        json.dump(history, open(METRICS / "train_history_jpegaug.json", "w"), indent=1)

    json.dump({"seed": SEED, "epochs": EPOCHS, "batch": BATCH, "lr": LR,
               "jpeg_prob": JPEG_PROB, "jpeg_range": JPEG_RANGE,
               "selection": "mean of val clean acc and val q70 acc",
               "best_score": best_score},
              open(METRICS / "train_config_jpegaug.json", "w"), indent=1)
    print("Done. Best score:", best_score)


if __name__ == "__main__":
    main()