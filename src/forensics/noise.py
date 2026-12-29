import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import pickle

ROOT = Path(r"S:\DeepShield\data\processed")
OUT = Path(r"S:\DeepShield\models\noise_model.pkl")
NAMES = ["face_std", "bg_std", "std_ratio", "face_kurtosis", "bg_kurtosis",
         "face_hf_corr", "local_std_cv", "face_bg_diff"]


def noise_features(img_pil):
    img = img_pil.convert("RGB")
    if img.size != (256, 256):
        img = img.resize((256, 256), Image.BICUBIC)
    g = np.asarray(img.convert("L"), dtype=np.float32)
    res = g - cv2.GaussianBlur(g, (0, 0), 1.5)          # high-pass noise residual
    face = res[64:192, 64:192]                           # central region
    mask = np.ones_like(res, bool)
    mask[48:208, 48:208] = False
    bg = res[mask]                                       # outer border

    def kurt(a):
        a = a.ravel() - a.mean()
        return float((a ** 4).mean() / ((a ** 2).mean() ** 2 + 1e-9))

    fs, bs = float(face.std()), float(bg.std())
    # local std variation across 16x16 blocks of the whole residual
    blocks = res.reshape(16, 16, 16, 16).std(axis=(1, 3))
    cv = float(blocks.std() / (blocks.mean() + 1e-9))
    # correlation between neighbouring residual pixels in the face
    corr = float(np.corrcoef(face[:, :-1].ravel(), face[:, 1:].ravel())[0, 1])
    return [fs, bs, fs / (bs + 1e-9), kurt(face), kurt(bg), corr, cv, fs - bs]


def jpeg(img, q):
    b = io.BytesIO()
    img.convert("RGB").save(b, format="JPEG", quality=q)
    b.seek(0)
    return Image.open(b)


def load(split, n, q=None, tag=""):
    X, y = [], []
    for label, cls in enumerate(["real", "fake"]):
        for p in tqdm(sorted((ROOT / split / cls).glob("*.jpg"))[:n], desc=f"{tag}/{cls}"):
            img = Image.open(p)
            if q:
                img = jpeg(img, q)
            X.append(noise_features(img))
            y.append(label)
    return np.array(X), np.array(y)


if __name__ == "__main__":
    Xtr, ytr = load("train", 3000, tag="train")
    Xte, yte = load("test", 2000, tag="test")
    Xq, yq = load("test", 1000, q=70, tag="test-q70")

    print("\nSigned single-feature AUC on clean test:")
    for i, k in enumerate(NAMES):
        print(f"  {k:14s} {roc_auc_score(yte, Xte[:, i]):.4f}")

    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(Xtr), ytr)
    for name, X, y in [("test clean", Xte, yte), ("test JPEG q70", Xq, yq)]:
        print(f"Combined noise model, {name}: AUC = "
              f"{roc_auc_score(y, clf.predict_proba(sc.transform(X))[:, 1]):.4f}")
    pickle.dump((sc, clf), open(OUT, "wb"))
    print("Saved", OUT)