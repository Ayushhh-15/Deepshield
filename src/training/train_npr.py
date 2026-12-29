import io
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from tqdm import tqdm

SEED, EPOCHS, BATCH, LR = 42, 6, 32, 3e-4
ROOT = Path(r"S:\DeepShield\data\processed")
SD_DIR = Path(r"S:\sfhq_sample")
MODELS = Path(r"S:\DeepShield\models")
METRICS = Path(r"S:\DeepShield\results\metrics")
EXTS = {".jpg", ".jpeg", ".png", ".webp"}
CKPT = MODELS / "effb0_npr.pt"


def npr(img224):
    """x - up(down(x)) with nearest-neighbour, as in NPR (Tan et al., CVPR 2024)."""
    x = torch.from_numpy(np.asarray(img224, dtype=np.float32).transpose(2, 0, 1))[None]
    d = F.interpolate(x, scale_factor=0.5, mode="nearest")
    u = F.interpolate(d, scale_factor=2.0, mode="nearest")
    return ((x - u) / 20.0)[0]


def jpeg(img, q):
    b = io.BytesIO()
    img.save(b, format="JPEG", quality=q)
    b.seek(0)
    return Image.open(b).convert("RGB")


class DS(Dataset):
    def __init__(self, items, train=False, q=None):
        self.items, self.train, self.q = items, train, q

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = Image.open(p).convert("RGB")
        if img.size != (256, 256):
            img = img.resize((256, 256), Image.BICUBIC)
        if self.train:
            if random.random() < 0.8:
                img = jpeg(img, random.randint(50, 95))
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            x0, y0 = random.randint(0, 16) * 2, random.randint(0, 16) * 2   # even offsets keep pixel pairing
        else:
            if self.q:
                img = jpeg(img, self.q)
            x0 = y0 = 16
        return npr(img.crop((x0, y0, x0 + 224, y0 + 224))), y


def items_of(split, n=None, seed=0):
    out = []
    for label, cls in enumerate(["real", "fake"]):
        files = sorted((ROOT / split / cls).glob("*.jpg"))
        if n:
            files = random.Random(seed + label).sample(files, n)
        out += [(p, label) for p in files]
    return out


def predict(model, items, q=None):
    dl = DataLoader(DS(items, q=q), 64, shuffle=False, num_workers=0)
    model.eval()
    P, L = [], []
    with torch.no_grad():
        for x, y in dl:
            with torch.autocast("cuda", dtype=torch.float16):
                o = model(x.cuda()).squeeze(1)
            P.extend(torch.sigmoid(o.float()).cpu().tolist())
            L.extend(y.tolist())
    P, L = np.array(P), np.array(L)
    return float(accuracy_score(L, P > 0.5)), float(roc_auc_score(L, P))


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    METRICS.mkdir(parents=True, exist_ok=True)

    sd = sorted(p for p in SD_DIR.rglob("*") if p.suffix.lower() in EXTS)
    reals = random.Random(42).sample(sorted((ROOT / "test" / "real").glob("*.jpg")), len(sd))
    sd_items = [(p, 0) for p in reals] + [(p, 1) for p in sd]      # all 700 SD are UNSEEN here

    train_dl = DataLoader(DS(items_of("train"), train=True), BATCH, shuffle=True, num_workers=0, pin_memory=True)
    val = items_of("valid", 1000, 10)

    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    m = m.cuda()
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda")

    best, hist = -1.0, []
    for ep in range(1, EPOCHS + 1):
        m.train(); t0 = time.time()
        for x, y in tqdm(train_dl, desc=f"npr epoch {ep}/{EPOCHS}"):
            x, y = x.cuda(), y.cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(m(x).squeeze(1).float(), y.float())
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
        ca, cu = predict(m, val)
        qa, qu = predict(m, val, 70)
        score = (ca + qa) / 2
        row = {"epoch": ep, "val_clean_acc": ca, "val_clean_auc": cu, "val_q70_acc": qa,
               "val_q70_auc": qu, "score": score, "sec": time.time() - t0}
        hist.append(row); print(row)
        if score > best:
            best = score; torch.save(m.state_dict(), CKPT); print("  saved best")
    json.dump(hist, open(METRICS / "train_history_npr.json", "w"), indent=1)

    m.load_state_dict(torch.load(CKPT))
    out = {}
    sets = {"StyleGAN test (2000)": items_of("test", 1000, 20), "SD unseen (700+700)": sd_items}
    for name, items in sets.items():
        for q in [None, 70]:
            a, u = predict(m, items, q)
            out[f"{name} | {'clean' if q is None else 'q70'}"] = {"acc": a, "auc": u}
            print(f"NPR | {name:22s} | {'clean' if q is None else 'q70':5s} | acc={a:.4f} AUC={u:.4f}")
    json.dump(out, open(METRICS / "npr_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()