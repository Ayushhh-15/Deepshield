import base64
import io
import pickle
import sys
import threading
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

# paths are relative to the project folder, so the same code runs on a VM
ROOT = Path(__file__).resolve().parents[1]
for sub in ("src/forensics", "src/identity", "src/training"):
    sys.path.insert(0, str(ROOT / sub))
_argv = sys.argv
sys.argv = [sys.argv[0]]           # train_branch reads argv at import
from train_branch import represent                      # noqa: E402
sys.argv = _argv
from train_npr import npr                               # noqa: E402
from gradcam import gradcam, overlay, _tf               # noqa: E402
from fusion_learned import load_eff                     # noqa: E402
from verify import verify, _mtcnn                       # noqa: E402

MODELS = ROOT / "models"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FUSED_COLS = [0, 2, 3]                  # rgb, noise, npr (frequency is shown but not fused)
UNCERTAIN_LOW, UNCERTAIN_HIGH = 0.2, 0.8   # hand-chosen, NOT calibrated
LIMITS = ("Trained on StyleGAN and Stable Diffusion faces only. A StyleGAN-only model caught about 24% of "
          "unseen Stable Diffusion faces. Other generators are untested. Scores are classifier outputs, not proof.")

app = FastAPI(title="DeepShield API", version="1.1")
_lock = threading.Lock()                # one request at a time (Grad-CAM uses hooks)
_state = {}


@app.get("/")
def root():
    return {"service": "DeepShield API", "docs": "/docs", "health": "/health"}


def models():
    if not _state:
        _state["ms"] = [load_eff(MODELS / "effb0_multigen_rgb.pt", DEV),
                        load_eff(MODELS / "effb0_freq_long.pt", DEV),
                        load_eff(MODELS / "effb0_multigen_noise.pt", DEV),
                        load_eff(MODELS / "effb0_multigen_npr.pt", DEV)]
        _state["fusion"] = pickle.load(open(MODELS / "fusion_model_rgb_noise_npr.pkl", "rb"))
    return _state["ms"], _state["fusion"]


def read_image(upload):
    try:
        return Image.open(io.BytesIO(upload.file.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail=f"Could not read image: {upload.filename}")


def face_crop(img):
    w, h = img.size
    if abs(w - h) <= 8 and max(w, h) <= 320:
        return img.resize((256, 256), Image.BICUBIC)
    boxes, probs = _mtcnn.detect(img)
    if boxes is None:
        return None
    x1, y1, x2, y2 = boxes[int(np.argmax(probs))]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = min(max(x2 - x1, y2 - y1) * 1.9, w, h)
    left = min(max(cx - s / 2, 0), w - s)
    top = min(max(cy - s / 2, 0), h - s)
    return img.crop((int(left), int(top), int(left + s), int(top + s))).resize((256, 256), Image.BICUBIC)


def sig(x):
    return float(1 / (1 + np.exp(-x)))


@app.get("/health")
def health():
    return {"status": "ok", "gpu": torch.cuda.is_available(), "device": DEV}


@app.post("/analyze")
def analyze(file: UploadFile = File(...)):
    img = read_image(file)
    with _lock:
        ms, fusion = models()
        face = face_crop(img)
        if face is None:
            raise HTTPException(status_code=422, detail="No face detected in the image.")
        c = face.crop((16, 16, 240, 240))
        with torch.no_grad():
            xs = [_tf(c), represent(c, "freq"), represent(c, "noise"), npr(c)]
            lg = [float(m(x.unsqueeze(0).to(DEV)).squeeze().cpu()) for m, x in zip(ms, xs)]
        _, cam, base = gradcam(ms[0], c, DEV)
    p = dict(zip(["rgb", "frequency", "noise_residual", "npr"], [sig(v) for v in lg]))
    p_fused = float(fusion.predict_proba(np.array([[lg[i] for i in FUSED_COLS]]))[0, 1])

    fused_branches = [p["rgb"], p["noise_residual"], p["npr"]]
    disagree = max(fused_branches) >= 0.5 > min(fused_branches)
    if UNCERTAIN_LOW <= p_fused <= UNCERTAIN_HIGH or disagree:
        verdict = "UNCERTAIN"
    elif p_fused > UNCERTAIN_HIGH:
        verdict = "MANIPULATION_INDICATORS_DETECTED"
    else:
        verdict = "NO_STYLEGAN_OR_SD_INDICATORS_FOUND"

    buf = io.BytesIO()
    Image.fromarray(overlay(base, cam)).save(buf, format="PNG")
    return {"verdict": verdict, "fused_probability": p_fused, "branches_p_fake": p,
            "branches_in_fusion": ["rgb", "noise_residual", "npr"], "branches_disagree": bool(disagree),
            "gradcam_png_base64": base64.b64encode(buf.getvalue()).decode(),
            "gradcam_note": "Where the RGB classifier focused. Model attention, not proof of an artifact.",
            "limits": LIMITS, "device": DEV}


@app.post("/verify")
def verify_identity(image_a: UploadFile = File(...), image_b: UploadFile = File(...)):
    a, b = read_image(image_a), read_image(image_b)
    with _lock:
        r = verify(a, b)
    if r["status"] != "ok":
        raise HTTPException(status_code=422, detail=r["detail"])
    r["note"] = ("Independent of deepfake detection. Threshold 0.5 is an uncalibrated default "
                 "checked on a small informal test.")
    return r