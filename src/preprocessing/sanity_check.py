import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(r"S:\DeepShield\data\processed")
OUT = Path(r"S:\DeepShield\results\plots\sample_grid.png")
random.seed(0)

fig, axes = plt.subplots(2, 6, figsize=(15, 5.5))
sizes = set()
for r, cls in enumerate(["real", "fake"]):
    files = list((ROOT / "train" / cls).glob("*.jpg"))
    for c, p in enumerate(random.sample(files, 6)):
        img = Image.open(p).convert("RGB")
        sizes.add(img.size)
        axes[r, c].imshow(img)
        axes[r, c].set_title(cls.upper(), fontsize=10)
        axes[r, c].axis("off")

plt.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT, dpi=100)
print("Image sizes seen in sample:", sizes)
print("Saved:", OUT)