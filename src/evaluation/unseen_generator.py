import json
import random
import sys
from pathlib import Path

import numpy as np
import pickle
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from tqdm import tqdm

sys.path.insert(0, r"S:\DeepShield\src\forensics")
sys.path.insert(0, r"S:\DeepShield\src\training")
from fusion_learned import load_eff, branch_logits, jpeg   # noqa: E402

SEED = 42
FAKE_DIR = Path(r"S:\sfhq_sample")
REAL_DIR = Path(r"S:\DeepShield\data\processed\test\real")   # FFHQ test faces, never used in training
MODELS = Path(r"S:\DeepShield\models")
OUT = Path(r"S:\DeepShield\results\metrics\unseen_sfhq4.json")
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def load256(p):
    return Image.open(p).convert("RGB").resize((256, 256), Image.BICUBIC)


def collect(items, ms, q=None):
    X, y = [], []
    for p, label in tqdm(items, desc=f"q={q}"):
        img = load256(p)
        if q:
            img = jpeg(img, q)
        X.append(branch_logits(ms, img))
        y.append(label)
    return np.array(X), np.array(y)


def report(name, y, p):
    pred = (p > 0.5).astype(int)
    cm = confusion_matrix(y, pred)
    return {"branch": name, "auc": float(roc_auc_score(y, p)),
            "accuracy": float(accuracy_score(y, pred)),
            "fake_detection_rate": float(pred[y == 1].mean()),
            "real_correct_rate": float(1 - pred[y == 0].mean()),
            "confusion [[TN,FP],[FN,TP]]": cm.tolist()}


def main():
    fakes = sorted(p for p in FAKE_DIR.rglob("*") if p.suffix.lower() in EXTS)
    reals = sorted(REAL_DIR.glob("*.jpg"))
    n = len(fakes)
    print("fake images found:", n)
    reals = random.Random(SEED).sample(reals, n)
    items = [(p, 0) for p in reals] + [(p, 1) for p in fakes]

    ms = [load_eff(MODELS / "effb0_jpegaug.pt"), load_eff(MODELS / "effb0_freq_long.pt"),
          load_eff(MODELS / "effb0_noise.pt")]
    fusion = pickle.load(open(MODELS / "fusion_model.pkl", "rb"))

    results = {}
    for q in [None, 70]:
        X, y = collect(items, ms, q)
        sig = lambda z: 1 / (1 + np.exp(-z))
        rows = [report("RGB CNN", y, sig(X[:, 0])),
                report("Frequency CNN", y, sig(X[:, 1])),
                report("Noise-residual CNN", y, sig(X[:, 2])),
                report("Fused (all three)", y, fusion.predict_proba(X)[:, 1])]
        key = "clean" if q is None else f"jpeg_q{q}"
        results[key] = rows
        np.savez(OUT.with_name(f"unseen_logits_{key}.npz"), X=X, y=y)
        print(f"\n=== Unseen generator (Stable Diffusion v2.1), {key}, {n} real + {n} fake ===")
        for r in rows:
            print(f"{r['branch']:20s} AUC={r['auc']:.4f} acc={r['accuracy']:.4f} "
                  f"fake_detected={r['fake_detection_rate']:.3f} real_correct={r['real_correct_rate']:.3f} "
                  f"cm={r['confusion [[TN,FP],[FN,TP]]']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(OUT, "w"), indent=1)
    print("\nSaved", OUT)


if __name__ == "__main__":
    main()