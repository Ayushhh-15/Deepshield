import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm

sys.path.insert(0, r"S:\DeepShield\src\training")
from train_npr import DS, predict, MODELS, METRICS, ROOT   # noqa: E402

SEED, EPOCHS, BATCH, LR = 42, 5, 32, 1e-4
INIT = MODELS / "effb0_npr.pt"
CKPT = MODELS / "effb0_multigen_npr.pt"


def pick(split, cls, n, seed):
    files = sorted((ROOT / split / cls).glob("*.jpg"))
    return random.Random(seed).sample(files, n)


def build(path):
    m = models.efficientnet_b0()
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    m.load_state_dict(torch.load(path, map_location="cuda"))
    return m.cuda()


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    split = json.load(open(METRICS / "sd_split.json"))
    sd_tr, sd_va, sd_te = [[Path(p) for p in split[k]] for k in ("train", "val", "test")]

    train_items = ([(p, 0) for p in pick("train", "real", 4000, 1)] +
                   [(p, 1) for p in pick("train", "fake", 2000, 2)] +
                   [(p, 1) for p in sd_tr] * 4)
    val_sg = [(p, 0) for p in pick("valid", "real", 500, 3)] + [(p, 1) for p in pick("valid", "fake", 500, 4)]
    val_sd = [(p, 0) for p in pick("valid", "real", 100, 5)] + [(p, 1) for p in sd_va]
    test_sg = [(p, 0) for p in pick("test", "real", 1000, 6)] + [(p, 1) for p in pick("test", "fake", 1000, 7)]
    test_sd = [(p, 0) for p in pick("test", "real", len(sd_te), 8)] + [(p, 1) for p in sd_te]

    model = build(INIT)
    dl = DataLoader(DS(train_items, train=True), BATCH, shuffle=True, num_workers=0, pin_memory=True)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda")

    best = -1.0
    for ep in range(1, EPOCHS + 1):
        model.train(); t0 = time.time()
        for x, y in tqdm(dl, desc=f"npr-multigen epoch {ep}/{EPOCHS}"):
            x, y = x.cuda(), y.cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x).squeeze(1).float(), y.float())
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()
        a1, _ = predict(model, val_sg)
        a2, _ = predict(model, val_sd)
        row = {"epoch": ep, "val_stylegan_acc": a1, "val_sd_acc": a2, "sec": time.time() - t0}
        print(row)
        if (a1 + a2) / 2 > best:
            best = (a1 + a2) / 2
            torch.save(model.state_dict(), CKPT); print("  saved best")

    out = {}
    for name, path in [("before", INIT), ("after", CKPT)]:
        m = build(path)
        for tname, items in [("StyleGAN test", test_sg), ("SD held-out test", test_sd)]:
            for q in [None, 70]:
                a, u = predict(m, items, q)
                out[f"{name} | {tname} | {'clean' if q is None else 'q70'}"] = {"acc": a, "auc": u}
                print(f"{name:6s} | {tname:18s} | {'clean' if q is None else 'q70':5s} | acc={a:.4f} AUC={u:.4f}")
    json.dump(out, open(METRICS / "npr_multigen_before_after.json", "w"), indent=1)


if __name__ == "__main__":
    main()