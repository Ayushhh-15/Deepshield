from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from frequency import _radial_profile, freq_features, FEATS

ROOT = Path(r"S:\DeepShield\data\processed")


def profile(img):
    g = np.asarray(img.convert("L").resize((224, 224), Image.BICUBIC), dtype=np.float64)
    g = g - g.mean()
    win = np.outer(np.hanning(224), np.hanning(224))
    p = np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2
    return np.log(_radial_profile(p)[:112] + 1e-12)


def load(split, n):
    X, y, F = [], [], []
    for label, cls in enumerate(["real", "fake"]):
        for p in tqdm(sorted((ROOT / split / cls).glob("*.jpg"))[:n], desc=f"{split}/{cls}"):
            img = Image.open(p)
            X.append(profile(img))
            f = freq_features(img)
            F.append([f[k] for k in FEATS])
            y.append(label)
    return np.array(X), np.array(F), np.array(y)


if __name__ == "__main__":
    Xtr, Ftr, ytr = load("train", 1500)
    Xte, Fte, yte = load("test", 1000)

    print("\nSigned single-feature AUC (test):")
    for i, k in enumerate(FEATS):
        print(f"  {k:15s} {roc_auc_score(yte, Fte[:, i]):.4f}")

    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(Xtr), ytr)
    auc = roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1])
    print(f"\nLogistic regression on full radial spectrum: test AUC = {auc:.4f}")