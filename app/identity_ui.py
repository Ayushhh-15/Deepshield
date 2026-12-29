import streamlit as st

SIM_HELP = ("Cosine similarity between the two faces' embeddings, roughly from 0 (very different) to 1 "
            "(very similar). It is a similarity score, not the probability that they are the same person.")
THR_HELP = ("If the score is at or above this cut-off, the faces are called the same person. "
            "0.50 is a default checked on only a few photo pairs. It is not calibrated, so no error rate is claimed.")
BORDER = 0.10   # hand-chosen "close to the cut-off" margin, not calibrated


def _bar(sim, thr, color):
    s = min(max(float(sim), 0.0), 1.0) * 100
    t = min(max(float(thr), 0.0), 1.0) * 100
    st.markdown(
        f"""<div style="position:relative;height:16px;border-radius:8px;background:rgba(128,128,128,0.25);margin:8px 0 22px 0;">
        <div style="width:{s}%;height:100%;border-radius:8px;background:{color};"></div>
        <div style="position:absolute;left:{t}%;top:-4px;height:24px;border-left:2px solid #888;"></div>
        <div style="position:absolute;left:{t}%;top:22px;font-size:11px;color:#888;transform:translateX(-50%);">cut-off {thr:.2f}</div>
        <div style="position:absolute;left:0;top:22px;font-size:11px;color:#888;">0</div>
        <div style="position:absolute;right:0;top:22px;font-size:11px;color:#888;">1</div>
        </div>""",
        unsafe_allow_html=True)


def render_identity(sim, threshold, same_person, img_a, img_b):
    sim, threshold = float(sim), float(threshold)
    near = abs(sim - threshold) < BORDER

    if same_person:
        st.success("SAME PERSON: the two faces look like the same individual.")
        color = "#2e9e5b"
    else:
        st.error("DIFFERENT PERSON: the two faces do not look like the same individual.")
        color = "#d6455d"
    if near:
        st.warning("The score is close to the cut-off, so treat this answer with extra caution "
                   "(a lighting or angle change could flip it).")
        color = "#e0a030"

    c1, c2 = st.columns(2)
    c1.image(img_a, caption="Image A", use_container_width=True)
    c2.image(img_b, caption="Image B", use_container_width=True)

    m1, m2 = st.columns(2)
    m1.markdown(f"Similarity score: **{sim:.2f}**", help=SIM_HELP)
    m2.markdown(f"Cut-off for 'same person': **{threshold:.2f}**", help=THR_HELP)
    _bar(sim, threshold, color)

    with st.expander("How to read this result"):
        st.write(
            "- **Similarity score:** how alike the two faces are according to a face-recognition model "
            "(FaceNet, trained on VGGFace2). Higher means more alike.\n"
            "- **Cut-off:** scores at or above it are called 'same person'. It was checked on only a few "
            "photo pairs and is not calibrated.\n"
            "- **Close to the cut-off:** within 0.10 of it, the answer is less reliable. This margin was chosen by hand.\n"
            "- **This is separate from deepfake detection.** A match does not prove an image is real, and a "
            "mismatch does not prove it is fake."
        )