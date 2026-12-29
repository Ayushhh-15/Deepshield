import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

ROOT = Path(r"S:\DeepShield\data\processed")
CKPT = Path(r"S:\DeepShield\models\effb0_best.pt")
METRICS = Path(r"S:\DeepShield\results\metrics")
PLOTS = Path(r"S:\DeepShield\results\plots")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

tf = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize(MEAN, STD)])


class FaceSet(Dataset):
    def __init__(self, split):
        self.items = [(p, l) for l, c in enumerate(["real", "fake"])
                      for p in sorted((ROOT / split / c).glob("*.jpg"))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return tf(Image.open(p).convert("RGB")), y


def main():
    device = torch.device("cuda")
    model = models.efficientnet_b0()
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.to(device).eval()

    dl = DataLoader(FaceSet("test"), 64, shuffle=False, num_workers=0)
    probs, labels = [], []
    with torch.no_grad():
        for x, y in tqdm(dl, desc="test"):
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x.to(device)).squeeze(1)
            probs.extend(torch.sigmoid(out.float()).cpu().tolist())
            labels.extend(y.tolist())
    probs, labels = np.array(probs), np.array(labels)
    pred = (probs > 0.5).astype(int)

    m = {"n_test": int(len(labels)),
         "accuracy": accuracy_score(labels, pred),
         "precision": precision_score(labels, pred),
         "recall": recall_score(labels, pred),
         "f1": f1_score(labels, pred),
         "roc_auc": roc_auc_score(labels, probs)}
    cm = confusion_matrix(labels, pred)
    m["confusion_matrix [[TN,FP],[FN,TP]]"] = cm.tolist()
    METRICS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    json.dump(m, open(METRICS / "test_metrics.json", "w"), indent=1)
    np.savez(METRICS / "test_probs.npz", probs=probs, labels=labels)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["Real", "Fake"])
    ax.set_yticks([0, 1], ["Real", "Fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test)")
    plt.tight_layout()
    plt.savefig(PLOTS / "confusion_matrix.png", dpi=120)
    plt.close()

    fpr, tpr, _ = roc_curve(labels, probs)
    plt.figure(figsize=(4.5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {m['roc_auc']:.4f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curve (test)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS / "roc_curve.png", dpi=120)
    plt.close()

    for k, v in m.items():
        print(k, ":", v)


if __name__ == "__main__":
    main()