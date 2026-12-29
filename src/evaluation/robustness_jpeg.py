import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

ROOT = Path(r"S:\DeepShield\data\processed")
CKPT = Path(r"S:\DeepShield\models\effb0_jpegaug.pt")
METRICS = Path(r"S:\DeepShield\results\metrics")
PLOTS = Path(r"S:\DeepShield\results\plots")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
QUALITIES = [None, 90, 70, 50]   # None = original files, untouched

tf = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize(MEAN, STD)])


class JpegSet(Dataset):
    def __init__(self, quality):
        self.q = quality
        self.items = [(p, l) for l, c in enumerate(["real", "fake"])
                      for p in sorted((ROOT / "test" / c).glob("*.jpg"))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = Image.open(p).convert("RGB")
        if self.q is not None:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=self.q)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        return tf(img), y


def main():
    device = torch.device("cuda")
    model = models.efficientnet_b0()
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.to(device).eval()

    results = []
    for q in QUALITIES:
        dl = DataLoader(JpegSet(q), 64, shuffle=False, num_workers=0)
        probs, labels = [], []
        with torch.no_grad():
            for x, y in tqdm(dl, desc=f"JPEG q={q}"):
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(x.to(device)).squeeze(1)
                probs.extend(torch.sigmoid(out.float()).cpu().tolist())
                labels.extend(y.tolist())
        probs, labels = np.array(probs), np.array(labels)
        pred = (probs > 0.5).astype(int)
        row = {"quality": "original" if q is None else q,
               "accuracy": accuracy_score(labels, pred),
               "recall_fake": recall_score(labels, pred),
               "f1": f1_score(labels, pred),
               "roc_auc": roc_auc_score(labels, probs),
               "mean_fake_prob_on_fakes": float(probs[labels == 1].mean()),
               "mean_fake_prob_on_reals": float(probs[labels == 0].mean())}
        results.append(row)
        print(row)

    METRICS.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(METRICS / "jpeg_robustness_jpegaug.json", "w"), indent=1)

    names = [str(r["quality"]) for r in results]
    plt.figure(figsize=(5.5, 4))
    plt.plot(names, [r["accuracy"] for r in results], "o-", label="Accuracy")
    plt.plot(names, [r["roc_auc"] for r in results], "s-", label="ROC-AUC")
    plt.xlabel("JPEG quality")
    plt.ylabel("Score")
    plt.title("Robustness to JPEG recompression")
    plt.ylim(0.4, 1.02)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS / "jpeg_robustness_jpegaug.png", dpi=120)
    print("Saved results and plot.")


if __name__ == "__main__":
    main()