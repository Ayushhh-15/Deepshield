import base64
import io
import os
import sys
from pathlib import Path

import requests
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_ui import render_overview, render_checks   # noqa: E402
from identity_ui import render_identity                  # noqa: E402

st.set_page_config(page_title="DeepShield (API client)", layout="wide")

st.sidebar.header("Backend")
API = st.sidebar.text_input("API address", os.environ.get("DEEPSHIELD_API", "http://127.0.0.1:8000")).rstrip("/")
try:
    h = requests.get(f"{API}/health", timeout=5).json()
    st.sidebar.success(f"API online. GPU: {h.get('gpu')}")
except Exception:
    st.sidebar.error("API not reachable. Start it first.")

st.title("DeepShield: Multi-Cue Forensic Image Analysis")
st.caption("Client application. All analysis runs on the DeepShield API service. "
           "Scores are classifier outputs, not proof. Trained on StyleGAN and Stable Diffusion faces only.")

tab_det, tab_id = st.tabs(["Deepfake Detection", "Identity Verification"])

with tab_det:
    f = st.file_uploader("Upload suspect image", type=["jpg", "jpeg", "png"], key="sus")
    if f and st.button("Analyze", type="primary"):
        with st.spinner("Analysing on the API server..."):
            try:
                r = requests.post(f"{API}/analyze", files={"file": (f.name, f.getvalue(), f.type)}, timeout=120)
            except requests.exceptions.RequestException:
                st.error("Could not reach the API. Check that it is running and the address in the sidebar is correct.")
                st.stop()
        if r.status_code != 200:
            st.error(f"API error {r.status_code}: {r.json().get('detail', r.text)}")
        else:
            d = r.json()
            v, p = d["verdict"], d["fused_probability"]
            st.header("DeepShield Forensic Report")
            if v == "UNCERTAIN":
                st.warning(f"UNCERTAIN: fused probability {p:.1%}"
                           + (" and the branches disagree." if d["branches_disagree"] else ".")
                           + " Treat this result with caution.")
            elif v == "MANIPULATION_INDICATORS_DETECTED":
                st.error(f"MANIPULATION INDICATORS DETECTED: fused probability {p:.1%}")
            else:
                st.info(f"NO STYLEGAN / STABLE-DIFFUSION-TYPE INDICATORS FOUND: fused probability {p:.1%}. "
                        "This does not rule out manipulation by other generators or editing methods.")

            a, b, c = st.columns(3)
            a.image(Image.open(f), caption="Uploaded image", use_container_width=True)
            heat = Image.open(io.BytesIO(base64.b64decode(d["gradcam_png_base64"])))
            b.image(heat, caption="Grad-CAM: " + d["gradcam_note"], use_container_width=True)
            pb = d["branches_p_fake"]
            with c:
                render_overview(p, pb["rgb"], pb["noise_residual"], pb["npr"])
            render_checks(pb["rgb"], pb["noise_residual"], pb["npr"], pb["frequency"])

            st.subheader("Limits")
            st.write(d["limits"])

with tab_id:
    st.subheader("Identity Verification")
    st.caption("Independent of deepfake detection.")
    c1, c2 = st.columns(2)
    A = c1.file_uploader("Image A", type=["jpg", "jpeg", "png"], key="a")
    B = c2.file_uploader("Image B (trusted reference)", type=["jpg", "jpeg", "png"], key="b")
    if A and B and st.button("Verify identity", type="primary"):
        try:
            r = requests.post(f"{API}/verify", timeout=60, files={
                "image_a": (A.name, A.getvalue(), A.type), "image_b": (B.name, B.getvalue(), B.type)})
        except requests.exceptions.RequestException:
            st.error("Could not reach the API. Check that it is running and the address in the sidebar is correct.")
            st.stop()
        if r.status_code != 200:
            st.error(f"API error {r.status_code}: {r.json().get('detail', r.text)}")
        else:
            d = r.json()
            render_identity(d["cosine_similarity"], d["threshold"], d["same_person"],
                            Image.open(A), Image.open(B))