import pickle
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

sys.path.insert(0, r"S:\DeepShield\src\forensics")
sys.path.insert(0, r"S:\DeepShield\src\identity")
sys.path.insert(0, r"S:\DeepShield\src\training")
_argv = sys.argv
sys.argv = [sys.argv[0]]
from train_branch import represent                      # noqa: E402
sys.argv = _argv
from train_npr import npr                               # noqa: E402
from gradcam import gradcam, overlay, _tf               # noqa: E402
from fusion_learned import load_eff                     # noqa: E402
from verify import verify, _mtcnn                       # noqa: E402
from evidence_ui import render_overview, render_checks  # noqa: E402
from identity_ui import render_identity                 # noqa: E402

MODELS = Path(r"S:\DeepShield\models")
# logits order from the models: [rgb, freq, noise, npr]; the fusion uses rgb, noise, npr
FUSED_COLS = [0, 2, 3]
# rule-based uncertainty band (chosen by hand, NOT calibrated)
UNCERTAIN_LOW, UNCERTAIN_HIGH = 0.2, 0.8

st.set_page_config(page_title="DeepShield", layout="wide")


@st.cache_resource
def load_all():
    ms = [load_eff(MODELS / "effb0_multigen_rgb.pt"),
          load_eff(MODELS / "effb0_freq_long.pt"),
          load_eff(MODELS / "effb0_multigen_noise.pt"),
          load_eff(MODELS / "effb0_multigen_npr.pt")]
    fusion = pickle.load(open(MODELS / "fusion_model_rgb_noise_npr.pkl", "rb"))
    return ms, fusion


def face_crop(img):
    """Square face crop that never leaves the image (no black padding)."""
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


st.title("DeepShield: Multi-Cue Forensic Image Analysis")
st.caption("Facial image manipulation detection with separate identity verification. "
           "Scores are classifier outputs, not proof. Trained on StyleGAN and Stable Diffusion faces only.")

tab_det, tab_id = st.tabs(["Deepfake Detection", "Identity Verification"])

# ---------------------------------------------------------------- detection
with tab_det:
    sus = st.file_uploader("Upload suspect image", type=["jpg", "jpeg", "png"], key="sus")

    if sus and st.button("Analyze", type="primary", key="analyze"):
        ms, fusion = load_all()
        rgb = ms[0]
        img = face_crop(Image.open(sus).convert("RGB"))
        if img is None:
            st.error("No face detected. Please upload a clearer, front-facing photo.")
            st.stop()
        c = img.crop((16, 16, 240, 240))

        with torch.no_grad():
            xs = [_tf(c), represent(c, "freq"), represent(c, "noise"), npr(c)]
            lg = [float(m(x.unsqueeze(0).cuda()).squeeze().cpu()) for m, x in zip(ms, xs)]
        p_rgb, p_freq, p_noise, p_npr = [sig(v) for v in lg]
        p_fused = float(fusion.predict_proba(np.array([[lg[i] for i in FUSED_COLS]]))[0, 1])
        _, cam, base = gradcam(rgb, c)

        fused_p = [p_rgb, p_noise, p_npr]
        disagree = (max(fused_p) >= 0.5) and (min(fused_p) < 0.5)
        in_band = UNCERTAIN_LOW <= p_fused <= UNCERTAIN_HIGH

        st.header("DeepShield Forensic Report")
        if in_band or disagree:
            why = []
            if in_band:
                why.append("the fused probability is in the middle range")
            if disagree:
                why.append("the branches disagree")
            st.warning(f"UNCERTAIN: fused probability {p_fused:.1%} ({' and '.join(why)}). "
                       "Treat this result with caution.")
        elif p_fused > UNCERTAIN_HIGH:
            st.error(f"MANIPULATION INDICATORS DETECTED: fused probability {p_fused:.1%}")
        else:
            st.info(f"NO STYLEGAN / STABLE-DIFFUSION-TYPE INDICATORS FOUND: fused probability {p_fused:.1%}. "
                    "This does not rule out manipulation by other generators or editing methods.")

        a, b, d = st.columns(3)
        a.image(img, caption="Analysed face crop", use_container_width=True)
        b.image(overlay(base, cam),
                caption="Grad-CAM: where the RGB classifier focused (model attention, not proof of an artifact)",
                use_container_width=True)
        with d:
            render_overview(p_fused, p_rgb, p_noise, p_npr)
        render_checks(p_rgb, p_noise, p_npr, p_freq)

        st.subheader("Summary")
        names = [("colour and texture check", p_rgb), ("pixel-noise check", p_noise),
                 ("neighbouring-pixel check", p_npr)]
        leaning = [n for n, p in names if p >= 0.5]
        lines = []
        if p_fused >= 0.5:
            lines.append(f"Checks leaning fake: {', '.join(leaning) if leaning else 'none individually; the combined score crossed 0.5'}.")
        else:
            lines.append("No check gave strong manipulation evidence." if not leaning else
                         f"The combined score is below 0.5, though these checks leaned fake: {', '.join(leaning)}.")
        if disagree:
            lines.append("The checks do not agree with each other.")
        lines.append(f"The UNCERTAIN flag is a simple rule (combined score between {UNCERTAIN_LOW:.0%} and "
                     f"{UNCERTAIN_HIGH:.0%}, or checks disagreeing). Its cut-offs were chosen by hand and are not calibrated.")
        lines.append("Limits: trained on StyleGAN and Stable Diffusion faces. A StyleGAN-only model caught about 24% "
                     "of unseen Stable Diffusion faces (62% accuracy), so other generators are untested and likely "
                     "weak. The Stable Diffusion images were downscaled from 1024 px, which may act as a shortcut. "
                     "The neighbouring-pixel check lost much of its unseen-generator advantage under JPEG q70. "
                     "Detection is sensitive to face framing.")
        for l in lines:
            st.write("- " + l)

# ----------------------------------------------------------------- identity
with tab_id:
    st.subheader("Identity Verification")
    st.caption("Compares two face images using face embeddings (FaceNet, VGGFace2). "
               "This is independent of deepfake detection.")
    i1, i2 = st.columns(2)
    imgA = i1.file_uploader("Image A (e.g. suspect image)", type=["jpg", "jpeg", "png"], key="idA")
    imgB = i2.file_uploader("Image B (trusted reference)", type=["jpg", "jpeg", "png"], key="idB")

    if imgA and imgB and st.button("Verify identity", type="primary", key="verify"):
        A, B = Image.open(imgA).convert("RGB"), Image.open(imgB).convert("RGB")
        r = verify(A, B)
        if r["status"] != "ok":
            st.warning(r["detail"])
        else:
            render_identity(r["cosine_similarity"], r["threshold"], r["same_person"], A, B)