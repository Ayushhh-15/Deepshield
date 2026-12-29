import io
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ROOT = Path(r"S:\DeepShield\data\processed")
OUT = Path(r"S:\DeepShield\models\freq2d_model.pkl")
PLOT = Path(r"S:\DeepShield\results\plots\freq2d_mean_diff.png")
WIN = np.outer(np.hanning(224), np.hanning(224))


def spectrum2d(img):
    """Center-crop 224 (NO resizing), 2D log-spectrum, block-averaged to 56x56."""
    img = img.convert("L")
    if img.size != (256, 256):
        img = img.resize((256, 256), Image.BICUBIC)
    g = np.asarray(img.crop((16, 16, 240, 240)), dtype=np.float64)
    g = (g - g.mean()) * WIN
    s = np.log(np.abs(np.fft.fftshift(np.fft.fft2(g))) + 1e-6)
    return s.reshape(56, 4, 56, 4).mean(axis=(1, 3))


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
            X.append(spectrum2d(img).ravel())
            y.append(label)
    return np.array(X), np.array(y)


if __name__ == "__main__":
    Xtr, ytr = load("train", 3000, tag="train")
    Xva, yva = load("valid", 1000, tag="valid")
    Xte, yte = load("test", 2000, tag="test")
    Xq, yq = load("test", 1000, q=70, tag="test-q70")

    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=0.01).fit(sc.transform(Xtr), ytr)
    for name, X, y in [("valid", Xva, yva), ("test", Xte, yte), ("test JPEG q70", Xq, yq)]:
        print(f"{name:15s} AUC = {roc_auc_score(y, clf.predict_proba(sc.transform(X))[:, 1]):.4f}")

    # mean spectrum difference (fake - real), to see WHERE the difference is
    d = Xtr[ytr == 1].mean(0) - Xtr[ytr == 0].mean(0)
    plt.figure(figsize=(5, 4.5))
    plt.imshow(d.reshape(56, 56), cmap="coolwarm")
    plt.colorbar(label="mean log-spectrum: fake - real")
    plt.title("Where fake and real spectra differ")
    plt.tight_layout()
    PLOT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(PLOT, dpi=120)

    pickle.dump((sc, clf), open(OUT, "wb"))
    print("Saved", OUT, "and", PLOT)