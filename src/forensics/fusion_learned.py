import io
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from torchvision import models, transforms
from tqdm import tqdm

sys.path.insert(0, r"S:\DeepShield\src\training")
_argv = sys.argv
sys.argv = [sys.argv[0]]  # train_branch reads argv at import
from train_branch import represent  # noqa: E402
sys.argv = _argv

ROOT = Path(r"S:\DeepShield\data\processed")
MODELS = Path(r"S:\DeepShield\models")
OUT_TXT = Path(r"S:\DeepShield\results\metrics\fusion_ablation_long.txt")
N = 2000
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
rgb_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def load_eff(path, device="cuda"):
    m = models.efficientnet_b0()
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()


def jpeg(img, q):
    b = io.BytesIO()
    img.save(b, format="JPEG", quality=q)
    b.seek(0)
    return Image.open(b).convert("RGB")


def branch_logits(models_, img, device="cuda"):
    """img: RGB PIL 256x256. Returns [rgb_logit, freq_logit, noise_logit]."""
    c = img.crop((16, 16, 240, 240))
    xs = [rgb_tf(c), represent(c, "freq"), represent(c, "noise")]
    out = []
    with torch.no_grad():
        for m, x in zip(models_, xs):
            out.append(float(m(x.unsqueeze(0).to(device)).squeeze().cpu()))
    return out


def collect(split, models_, q=None):
    X, y = [], []
    for label, cls in enumerate(["real", "fake"]):
        for p in tqdm(sorted((ROOT / split / cls).glob("*.jpg"))[:N], desc=f"{split}/{cls}/q={q}"):
            img = Image.open(p).convert("RGB")
            if q:
                img = jpeg(img, q)
            X.append(branch_logits(models_, img))
            y.append(label)
    return np.array(X), np.array(y)


if __name__ == "__main__":
    # keep a copy of the previous fusion model
    old = MODELS / "fusion_model.pkl"
    bak = MODELS / "fusion_model_v1.pkl"
    if old.exists() and not bak.exists():
        shutil.copy(old, bak)
        print("Backed up old fusion model to", bak)

    ms = [load_eff(MODELS / "effb0_jpegaug.pt"),
          load_eff(MODELS / "effb0_freq_long.pt"),
          load_eff(MODELS / "effb0_noise.pt")]

    Xv, yv = collect("valid", ms)
    Xvq, yvq = collect("valid", ms, 70)
    Xfit, yfit = np.vstack([Xv, Xvq]), np.concatenate([yv, yvq])   # fit on clean + q70 validation
    tests = {"clean": collect("test", ms), "q70": collect("test", ms, 70)}

    combos = {"RGB CNN only": [0], "RGB + frequency": [0, 1], "RGB + noise": [0, 2],
              "RGB + frequency + noise": [0, 1, 2], "Frequency only": [1], "Noise only": [2]}
    lines, final = [], None
    for tname, (Xt, yt) in tests.items():
        lines.append(f"\nFusion ablation, test {tname} (fit on valid clean+q70, frequency = 14-epoch model):")
        for name, cols in combos.items():
            clf = LogisticRegression(max_iter=1000).fit(Xfit[:, cols], yfit)
            p = clf.predict_proba(Xt[:, cols])[:, 1]
            lines.append(f"  {name:26s} AUC={roc_auc_score(yt, p):.5f}  acc={accuracy_score(yt, p > 0.5):.4f}")
            if name == "RGB + frequency + noise":
                final = clf
    lines.append(f"\nFusion weights [rgb, freq, noise]: {final.coef_[0]} bias: {final.intercept_}")

    pickle.dump(final, open(MODELS / "fusion_model.pkl", "wb"))
    np.savez(r"S:\DeepShield\results\metrics\fusion_val_logits_long.npz", X=Xfit, y=yfit)
    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    OUT_TXT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("\nSaved fusion_model.pkl and", OUT_TXT)