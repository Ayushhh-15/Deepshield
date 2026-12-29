import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

MODE = sys.argv[1] if len(sys.argv) > 1 else "rgb"      # "rgb" or "noise"
assert MODE in ("rgb", "noise")
sys.path.insert(0, r"S:\DeepShield\src\training")
sys.argv = [sys.argv[0]]
from train_branch import represent                       # noqa: E402

SEED, EPOCHS, BATCH, LR = 42, 5, 32, 1e-4
ROOT = Path(r"S:\DeepShield\data\processed")
SD_DIR = Path(r"S:\sfhq_sample")
MODELS = Path(r"S:\DeepShield\models")
METRICS = Path(r"S:\DeepShield\results\metrics")
EXTS = {".jpg", ".jpeg", ".png", ".webp"}
INIT = MODELS / ("effb0_jpegaug.pt" if MODE == "rgb" else "effb0_noise.pt")
CKPT = MODELS / f"effb0_multigen_{MODE}.pt"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
rgb_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def jpeg(img, q):
    b = io.BytesIO()
    img.save(b, format="JPEG", quality=q)
    b.seek(0)
    return Image.open(b).convert("RGB")


def pick(split, cls, n, seed):
    files = sorted((ROOT / split / cls).glob("*.jpg"))
    return random.Random(seed).sample(files, n)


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
            x0, y0 = random.randint(0, 32), random.randint(0, 32)
        else:
            if self.q:
                img = jpeg(img, self.q)
            x0 = y0 = 16
        img = img.crop((x0, y0, x0 + 224, y0 + 224))
        x = rgb_tf(img) if MODE == "rgb" else represent(img, "noise")
        return x, y


def build(path):
    m = models.efficientnet_b0()
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    m.load_state_dict(torch.load(path, map_location="cuda"))
    return m.cuda()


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
    sd = sorted(p for p in SD_DIR.rglob("*") if p.suffix.lower() in EXTS)
    random.Random(SEED).shuffle(sd)
    sd_tr, sd_va, sd_te = sd[:400], sd[400:500], sd[500:]
    print(f"SD split: train={len(sd_tr)} val={len(sd_va)} test={len(sd_te)}")
    METRICS.mkdir(parents=True, exist_ok=True)
    json.dump({"train": [str(p) for p in sd_tr], "val": [str(p) for p in sd_va],
               "test": [str(p) for p in sd_te]}, open(METRICS / "sd_split.json", "w"), indent=1)

    # training mix: real + StyleGAN fakes + SD fakes (repeated, each repeat gets new augmentation)
    train_items = ([(p, 0) for p in pick("train", "real", 4000, 1)] +
                   [(p, 1) for p in pick("train", "fake", 2000, 2)] +
                   [(p, 1) for p in sd_tr] * 4)
    val_sg = [(p, 0) for p in pick("valid", "real", 500, 3)] + [(p, 1) for p in pick("valid", "fake", 500, 4)]
    val_sd = [(p, 0) for p in pick("valid", "real", 100, 5)] + [(p, 1) for p in sd_va]
    test_sg = [(p, 0) for p in pick("test", "real", 1000, 6)] + [(p, 1) for p in pick("test", "fake", 1000, 7)]
    test_sd = [(p, 0) for p in pick("test", "real", len(sd_te), 8)] + [(p, 1) for p in sd_te]
    print(f"train images per epoch: {len(train_items)}")

    model = build(INIT)
    train_dl = DataLoader(DS(train_items, train=True), BATCH, shuffle=True, num_workers=0, pin_memory=True)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda")

    best, hist = -1.0, []
    for ep in range(1, EPOCHS + 1):
        model.train(); t0 = time.time()
        for x, y in tqdm(train_dl, desc=f"{MODE} epoch {ep}/{EPOCHS}"):
            x, y = x.cuda(), y.cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x).squeeze(1).float(), y.float())
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
        a_sg, _ = predict(model, val_sg)
        a_sd, _ = predict(model, val_sd)
        score = (a_sg + a_sd) / 2
        row = {"epoch": ep, "val_stylegan_acc": a_sg, "val_sd_acc": a_sd, "score": score,
               "sec": time.time() - t0}
        hist.append(row); print(row)
        if score > best:
            best = score; torch.save(model.state_dict(), CKPT); print("  saved best")
    json.dump(hist, open(METRICS / f"train_history_multigen_{MODE}.json", "w"), indent=1)

    # before vs after on held-out test sets
    out = {}
    for name, path in [("before", INIT), ("after", CKPT)]:
        m = build(path)
        for tname, items in [("StyleGAN test", test_sg), ("SD test (held-out 200)", test_sd)]:
            for q in [None, 70]:
                acc, auc = predict(m, items, q)
                out[f"{name} | {tname} | {'clean' if q is None else 'q70'}"] = {"acc": acc, "auc": auc}
                print(f"{name:6s} | {tname:24s} | {'clean' if q is None else 'q70':5s} | acc={acc:.4f} AUC={auc:.4f}")
    json.dump(out, open(METRICS / f"multigen_{MODE}_before_after.json", "w"), indent=1)


if __name__ == "__main__":
    main()