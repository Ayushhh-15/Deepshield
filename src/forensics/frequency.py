import json
from pathlib import Path

import numpy as np
from PIL import Image

CALIB = Path(r"S:\DeepShield\models\freq_calibration.json")
FEATS = ["hf_ratio", "spectral_slope", "peak_score"]


def _radial_profile(p):
    h, w = p.shape
    y, x = np.indices((h, w))
    r = np.hypot(x - w // 2, y - h // 2).astype(int)
    sums = np.bincount(r.ravel(), p.ravel())
    cnt = np.bincount(r.ravel())
    return sums / np.maximum(cnt, 1)


def freq_features(img_pil):
    g = np.asarray(img_pil.convert("L").resize((224, 224), Image.BICUBIC), dtype=np.float64)
    g = g - g.mean()
    win = np.outer(np.hanning(224), np.hanning(224))     # reduce edge leakage
    f = np.fft.fftshift(np.fft.fft2(g * win))
    p = np.abs(f) ** 2
    prof = _radial_profile(p)[:112]                       # radius 0..111

    total = prof.sum() + 1e-12
    hf_ratio = float(prof[56:].sum() / total)             # outer half of frequencies

    rr = np.arange(4, 112)
    slope = float(np.polyfit(np.log(rr), np.log(prof[4:112] + 1e-12), 1)[0])

    logp = np.log(prof[4:112] + 1e-12)
    trend = np.polyval(np.polyfit(rr, logp, 3), rr)
    peak = float((logp - trend).max())                    # largest positive spike above smooth trend

    return {"hf_ratio": hf_ratio, "spectral_slope": slope, "peak_score": peak}


def calibrate(real_dir, n=1500, seed=42):
    """Learn the distribution of each feature on REAL training faces only."""
    rng = np.random.default_rng(seed)
    files = sorted(Path(real_dir).glob("*.jpg"))
    files = [files[i] for i in rng.choice(len(files), n, replace=False)]
    vals = {k: [] for k in FEATS}
    for p in files:
        f = freq_features(Image.open(p))
        for k in FEATS:
            vals[k].append(f[k])
    calib = {k: sorted(v) for k, v in vals.items()}
    CALIB.parent.mkdir(exist_ok=True)
    json.dump(calib, open(CALIB, "w"))
    return calib


def percentile_vs_real(feats, calib=None):
    """Two-sided extremeness in [0,1]: 0 = typical real face, 1 = more extreme than all real faces."""
    if calib is None:
        calib = json.load(open(CALIB))
    out = {}
    for k in FEATS:
        arr = np.asarray(calib[k])
        pct = float((arr < feats[k]).mean())
        out[k] = abs(pct - 0.5) * 2
    return out


if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score
    root = Path(r"S:\DeepShield\data\processed")
    print("Calibrating on 1500 REAL training faces...")
    calibrate(root / "train" / "real")

    calib = json.load(open(CALIB))
    labels, scores = [], {k: [] for k in FEATS}
    for label, cls in enumerate(["real", "fake"]):
        for p in sorted((root / "test" / cls).glob("*.jpg"))[:1000]:
            e = percentile_vs_real(freq_features(Image.open(p)), calib)
            labels.append(label)
            for k in FEATS:
                scores[k].append(e[k])
    print("\nStandalone ROC-AUC on test (1000 real + 1000 fake):")
    for k in FEATS:
        print(f"  {k:15s} AUC = {roc_auc_score(labels, scores[k]):.4f}")
    print("Calibration saved to", CALIB)