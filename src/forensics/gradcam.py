from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CKPT = Path(r"S:\DeepShield\models\effb0_jpegaug.pt")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def load_model(device="cuda"):
    m = models.efficientnet_b0()
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    m.load_state_dict(torch.load(CKPT, map_location=device))
    return m.to(device).eval()


def gradcam(model, img_pil, device="cuda"):
    """img_pil: RGB PIL image. Returns (fake_prob, heatmap in [0,1] of size 224x224, 224x224 RGB uint8)."""
    img = img_pil.convert("RGB").resize((224, 224), Image.BICUBIC)
    x = _tf(img).unsqueeze(0).to(device)

    feats, grads = {}, {}
    layer = model.features[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: feats.update(a=o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.update(a=go[0]))

    model.zero_grad()
    logit = model(x).squeeze()          # float32, no autocast, for clean gradients
    logit.backward()
    h1.remove(); h2.remove()

    w = grads["a"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * feats["a"]).sum(dim=1)).squeeze().detach().cpu().numpy()
    cam = cv2.resize(cam, (224, 224))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return float(torch.sigmoid(logit.detach())), cam, np.array(img)


def overlay(img_rgb, cam, alpha=0.45):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (img_rgb * (1 - alpha) + heat * alpha).astype(np.uint8)


if __name__ == "__main__":
    import random
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    random.seed(1)
    root = Path(r"S:\DeepShield\data\processed\test")
    model = load_model()
    fig, axes = plt.subplots(2, 6, figsize=(16, 6))
    for r, cls in enumerate(["real", "fake"]):
        for c, p in enumerate(random.sample(sorted((root / cls).glob("*.jpg")), 6)):
            prob, cam, img = gradcam(model, Image.open(p))
            axes[r, c].imshow(overlay(img, cam))
            axes[r, c].set_title(f"true={cls}  P(fake)={prob:.2f}", fontsize=9)
            axes[r, c].axis("off")
    plt.tight_layout()
    out = Path(r"S:\DeepShield\results\heatmaps\gradcam_samples.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=110)
    print("Saved", out)