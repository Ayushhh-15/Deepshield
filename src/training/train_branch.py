import io
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from torchvision import models

MODE = sys.argv[1] if len(sys.argv) > 1 else "freq"      # "freq" or "noise"
assert MODE in ("freq", "noise")

SEED, EPOCHS, BATCH, LR = 42, 14, 32, 3e-4
ROOT = Path(r"S:\DeepShield\data\processed")
MODELS = Path(r"S:\DeepShield\models")
METRICS = Path(r"S:\DeepShield\results\metrics")
WIN = np.outer(np.hanning(224), np.hanning(224)).astype(np.float32)


def jpeg(img, q):
    b = io.BytesIO()
    img.save(b, format="JPEG", quality=q)
    b.seek(0)
    return Image.open(b).convert("RGB")


def represent(img224, mode):
    """img224: RGB PIL 224x224 -> float tensor 3x224x224 (the branch input)."""
    if mode == "freq":
        g = np.asarray(img224.convert("L"), dtype=np.float32)
        g = (g - g.mean()) * WIN
        s = np.log(np.abs(np.fft.fftshift(np.fft.fft2(g))) + 1e-6)
        s = (s - s.mean()) / (s.std() + 1e-6)
        return torch.from_numpy(np.repeat(s[None], 3, 0).astype(np.float32))
    a = np.asarray(img224, dtype=np.float32)
    res = a - cv2.GaussianBlur(a, (0, 0), 1.0)
    return torch.from_numpy((res / 10.0).transpose(2, 0, 1).astype(np.float32))


class Branch(Dataset):
    def __init__(self, split, train=False, quality=None):
        self.items = [(p, l) for l, c in enumerate(["real", "fake"])
                      for p in sorted((ROOT / split / c).glob("*.jpg"))]
        self.train, self.q = train, quality

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = Image.open(p).convert("RGB")
        if self.train:
            if random.random() < 0.8:
                img = jpeg(img, random.randint(50, 95))
            x0, y0 = random.randint(0, 32), random.randint(0, 32)
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            if self.q:
                img = jpeg(img, self.q)
            x0 = y0 = 16
        img = img.crop((x0, y0, x0 + 224, y0 + 224))      # crop only, no resizing
        return represent(img, MODE), y


def build():
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    return m


def predict(model, loader, device):
    model.eval()
    P, L = [], []
    with torch.no_grad():
        for x, y in loader:
            with torch.autocast("cuda", dtype=torch.float16):
                o = model(x.to(device)).squeeze(1)
            P.extend(torch.sigmoid(o.float()).cpu().tolist())
            L.extend(y.tolist())
    P, L = np.array(P), np.array(L)
    return float(accuracy_score(L, P > 0.5)), float(roc_auc_score(L, P))


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = torch.device("cuda")
    METRICS.mkdir(parents=True, exist_ok=True)
    dl = lambda ds, sh=False: DataLoader(ds, BATCH, shuffle=sh, num_workers=0, pin_memory=True)
    train_dl = dl(Branch("train", train=True), True)
    val_clean, val_q70 = dl(Branch("valid")), dl(Branch("valid", quality=70))

    model = build().to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    ckpt = MODELS / f"effb0_{MODE}_long.pt"
    best, hist = -1.0, []

    for ep in range(1, EPOCHS + 1):
        model.train(); t0 = time.time(); tot = n = 0
        for x, y in tqdm(train_dl, desc=f"{MODE} epoch {ep}/{EPOCHS}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x).squeeze(1)
                loss = loss_fn(out.float(), y.float())
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        ca, cu = predict(model, val_clean, device)
        qa, qu = predict(model, val_q70, device)
        score = (ca + qa) / 2
        row = {"epoch": ep, "train_loss": tot / n, "val_clean_acc": ca, "val_clean_auc": cu,
               "val_q70_acc": qa, "val_q70_auc": qu, "score": score, "sec": time.time() - t0}
        hist.append(row); print(row)
        if score > best:
            best = score; torch.save(model.state_dict(), ckpt); print("  saved best")
        json.dump(hist, open(METRICS / f"train_history_{MODE}_long.json", "w"), indent=1)

    model.load_state_dict(torch.load(ckpt, map_location=device))
    res = {}
    for q in [None, 90, 70, 50]:
        a, u = predict(model, dl(Branch("test", quality=q)), device)
        res[str(q or "clean")] = {"accuracy": a, "auc": u}
        print(f"TEST {MODE} branch, JPEG {q or 'clean'}: acc={a:.4f} AUC={u:.4f}")
    json.dump(res, open(METRICS / f"test_{MODE}_branch_long.json", "w"), indent=1)


if __name__ == "__main__":
    main()