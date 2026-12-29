import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm

sys.path.insert(0, r"S:\DeepShield\src\forensics")
sys.path.insert(0, r"S:\DeepShield\src\training")
import torch                                              # noqa: E402
from fusion_learned import load_eff, jpeg, rgb_tf, represent   # noqa: E402
from train_npr import npr                                  # noqa: E402

ROOT = Path(r"S:\DeepShield\data\processed")
MODELS = Path(r"S:\DeepShield\models")
METRICS = Path(r"S:\DeepShield\results\metrics")


def pick(split, cls, n, seed):
    files = sorted((ROOT / split / cls).glob("*.jpg"))
    return random.Random(seed).sample(files, n)


def logits4(ms, img):
    c = img.crop((16, 16, 240, 240))
    xs = [rgb_tf(c), represent(c, "freq"), represent(c, "noise"), npr(c)]
    with torch.no_grad():
        return [float(m(x.unsqueeze(0).cuda()).squeeze().cpu()) for m, x in zip(ms, xs)]


def collect(items, ms, q=None, desc=""):
    X, y = [], []
    for p, label in tqdm(items, desc=desc):
        img = Image.open(p).convert("RGB")
        if img.size != (256, 256):
            img = img.resize((256, 256), Image.BICUBIC)
        if q:
            img = jpeg(img, q)
        X.append(logits4(ms, img)); y.append(label)
    return np.array(X), np.array(y)


if __name__ == "__main__":
    split = json.load(open(METRICS / "sd_split.json"))
    sd_va = [Path(p) for p in split["val"]]
    sd_te = [Path(p) for p in split["test"]]

    ms = [load_eff(MODELS / "effb0_multigen_rgb.pt"), load_eff(MODELS / "effb0_freq_long.pt"),
          load_eff(MODELS / "effb0_multigen_noise.pt"), load_eff(MODELS / "effb0_multigen_npr.pt")]

    val_sg = [(p, 0) for p in pick("valid", "real", 500, 3)] + [(p, 1) for p in pick("valid", "fake", 500, 4)]
    val_sd = [(p, 0) for p in pick("valid", "real", 100, 5)] + [(p, 1) for p in sd_va]
    test_sets = {
        "StyleGAN test": [(p, 0) for p in pick("test", "real", 1000, 6)] + [(p, 1) for p in pick("test", "fake", 1000, 7)],
        "SD held-out test": [(p, 0) for p in pick("test", "real", len(sd_te), 8)] + [(p, 1) for p in sd_te],
    }

    parts = [collect(items, ms, q, f"{n} q={q}") for q in [None, 70] for n, items in [("val_sg", val_sg), ("val_sd", val_sd)]]
    Xfit, yfit = np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    tests = {(t, "clean" if q is None else "q70"): collect(items, ms, q, f"{t} q={q}")
             for t, items in test_sets.items() for q in [None, 70]}

    combos = {"RGB only": [0], "RGB + noise": [0, 2], "RGB + NPR": [0, 3],
              "RGB + noise + NPR": [0, 2, 3], "All four (RGB+freq+noise+NPR)": [0, 1, 2, 3],
              "NPR only": [3]}
    lines, saved = [], {}
    for (tname, cond), (Xt, yt) in tests.items():
        lines.append(f"\n{tname}, {cond}:")
        for name, cols in combos.items():
            clf = LogisticRegression(max_iter=1000).fit(Xfit[:, cols], yfit)
            p = clf.predict_proba(Xt[:, cols])[:, 1]
            lines.append(f"  {name:32s} AUC={roc_auc_score(yt, p):.5f}  acc={accuracy_score(yt, p > 0.5):.4f}")
            saved[name] = clf
    pickle.dump(saved["All four (RGB+freq+noise+NPR)"], open(MODELS / "fusion_model_multigen4.pkl", "wb"))
    pickle.dump(saved["RGB + noise + NPR"], open(MODELS / "fusion_model_rgb_noise_npr.pkl", "wb"))
    lines.append(f"\nAll-four weights [rgb, freq, noise, npr]: {saved['All four (RGB+freq+noise+NPR)'].coef_[0]}")
    lines.append(f"RGB+noise+NPR weights [rgb, noise, npr]: {saved['RGB + noise + NPR'].coef_[0]}")
    (METRICS / "fusion_ablation_multigen4.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))