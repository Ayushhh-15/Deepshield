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
from fusion_learned import load_eff, branch_logits, jpeg   # noqa: E402

ROOT = Path(r"S:\DeepShield\data\processed")
MODELS = Path(r"S:\DeepShield\models")
METRICS = Path(r"S:\DeepShield\results\metrics")


def pick(split, cls, n, seed):
    files = sorted((ROOT / split / cls).glob("*.jpg"))
    return random.Random(seed).sample(files, n)


def collect(items, ms, q=None, desc=""):
    X, y = [], []
    for p, label in tqdm(items, desc=desc):
        img = Image.open(p).convert("RGB")
        if img.size != (256, 256):
            img = img.resize((256, 256), Image.BICUBIC)
        if q:
            img = jpeg(img, q)
        X.append(branch_logits(ms, img))
        y.append(label)
    return np.array(X), np.array(y)


if __name__ == "__main__":
    split = json.load(open(METRICS / "sd_split.json"))
    sd_va = [Path(p) for p in split["val"]]
    sd_te = [Path(p) for p in split["test"]]

    ms = [load_eff(MODELS / "effb0_multigen_rgb.pt"),
          load_eff(MODELS / "effb0_freq_long.pt"),
          load_eff(MODELS / "effb0_multigen_noise.pt")]

    val_sg = [(p, 0) for p in pick("valid", "real", 500, 3)] + [(p, 1) for p in pick("valid", "fake", 500, 4)]
    val_sd = [(p, 0) for p in pick("valid", "real", 100, 5)] + [(p, 1) for p in sd_va]
    test_sets = {
        "StyleGAN test": [(p, 0) for p in pick("test", "real", 1000, 6)] + [(p, 1) for p in pick("test", "fake", 1000, 7)],
        "SD held-out test": [(p, 0) for p in pick("test", "real", len(sd_te), 8)] + [(p, 1) for p in sd_te],
    }

    parts = []
    for q in [None, 70]:
        for name, items in [("val_sg", val_sg), ("val_sd", val_sd)]:
            parts.append(collect(items, ms, q, f"{name} q={q}"))
    Xfit = np.vstack([p[0] for p in parts])
    yfit = np.concatenate([p[1] for p in parts])

    tests = {}
    for tname, items in test_sets.items():
        for q in [None, 70]:
            tests[(tname, "clean" if q is None else "q70")] = collect(items, ms, q, f"{tname} q={q}")

    combos = {"RGB only": [0], "RGB + noise": [0, 2], "RGB + frequency + noise": [0, 1, 2],
              "Frequency only": [1], "Noise only": [2]}
    lines, final = [], None
    for (tname, cond), (Xt, yt) in tests.items():
        lines.append(f"\n{tname}, {cond} (fusion fit on validation, clean + q70):")
        for name, cols in combos.items():
            clf = LogisticRegression(max_iter=1000).fit(Xfit[:, cols], yfit)
            p = clf.predict_proba(Xt[:, cols])[:, 1]
            lines.append(f"  {name:26s} AUC={roc_auc_score(yt, p):.5f}  acc={accuracy_score(yt, p > 0.5):.4f}")
            if name == "RGB + frequency + noise":
                final = clf
    lines.append(f"\nFusion weights [rgb, freq, noise]: {final.coef_[0]} bias: {final.intercept_}")

    pickle.dump(final, open(MODELS / "fusion_model_multigen.pkl", "wb"))
    (METRICS / "fusion_ablation_multigen.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\nSaved fusion_model_multigen.pkl")