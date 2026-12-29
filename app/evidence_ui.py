import streamlit as st

FAKE_HELP = ("The model's score from 0% to 100%. Higher means this check sees more of the signs it learned "
             "from fake faces. It is a model score, not a proven probability.")
SG_HELP = ("Accuracy of this check alone on 2000 held-out StyleGAN test images (1000 real, 1000 fake).")
SD_HELP = ("Accuracy of this check alone on 400 held-out Stable Diffusion images (200 real, 200 fake). "
           "Stable Diffusion faces were part of this model's training, so this is not a test on an unseen generator.")
AUC_HELP = ("AUC measures how well the check ranks fakes above real faces. 1.0 is perfect and 0.5 is no "
            "better than guessing. Measured on StyleGAN test images.")
FINAL_HELP = ("The 3 main checks combined into one score. Above 50% leans fake. Scores between 20% and 80%, "
              "or checks that disagree, are marked UNCERTAIN. These cut-offs were chosen by hand and are "
              "not calibrated.")


def _label(p):
    if p >= 0.8:
        return "🔴", "Strong signs of a fake"
    if p >= 0.5:
        return "🟠", "Some signs of a fake"
    if p >= 0.2:
        return "🟡", "Slightly leans real"
    return "🟢", "No signs of a fake"


def render_overview(p_fused, p_rgb, p_noise, p_npr):
    """Compact block for the column next to the images."""
    st.markdown(f"#### Final combined score: **{float(p_fused):.1%}**", help=FINAL_HELP)
    n_fake = sum(p >= 0.5 for p in [p_rgb, p_noise, p_npr])
    if n_fake == 3:
        st.error("All 3 main checks point to a fake.")
    elif n_fake == 0:
        st.success("None of the 3 main checks found signs of a fake.")
    else:
        st.warning(f"The checks disagree: {n_fake} of 3 point to a fake. Treat the result with caution.")
    st.caption("Hover over the ? icons for an explanation of each number. "
               "Scores are model outputs, not proof.")


def _check(col, title, what, p, lines):
    p = min(max(float(p), 0.0), 1.0)
    icon, text = _label(p)
    with col:
        st.markdown(f"**{title}**")
        st.markdown(f"{icon} {text}")
        st.progress(p)
        st.markdown(f"Fake score: **{p:.1%}**", help=FAKE_HELP)
        for label, value, help_text in lines:
            st.markdown(f"<span style='font-size:0.9rem'>{label}: <b>{value}</b></span>",
                        unsafe_allow_html=True, help=help_text)
        st.caption(what)


def render_checks(p_rgb, p_noise, p_npr, p_freq):
    """Full-width evidence, shown below the images."""
    st.subheader("Evidence from each check")
    st.caption("These 3 checks are combined into the final verdict.")
    c1, c2, c3 = st.columns(3)
    _check(c1, "1. Colour and texture check", "Looks at the face like a normal photo.", p_rgb,
           [("StyleGAN test accuracy", "99.5%", SG_HELP), ("Stable Diffusion test accuracy", "99.5%", SD_HELP)])
    _check(c2, "2. Pixel-noise check", "Looks at the tiny noise left in the pixels after smoothing the image.",
           p_noise, [("StyleGAN test accuracy", "99.0%", SG_HELP),
                     ("Stable Diffusion test accuracy", "99.3%", SD_HELP)])
    _check(c3, "3. Neighbouring-pixel check", "Looks at how each pixel relates to the pixels next to it.",
           p_npr, [("StyleGAN test accuracy", "97.5%", SG_HELP),
                   ("Stable Diffusion test accuracy", "98.3%", SD_HELP)])

    with st.expander("Frequency check (weaker, shown for information, not used in the verdict)"):
        f1, f2 = st.columns([1, 2])
        _check(f1, "Frequency check", "Looks at the patterns in the image's frequency spectrum. "
               "It did not improve the combined result.", p_freq, [("Test AUC", "0.929", AUC_HELP)])
        f2.write("")

    with st.expander("How to read these numbers"):
        st.write(
            "- **Fake score:** this check's own estimate, from 0% to 100%, that the face is fake. "
            "The checks look at different things, so they can disagree.\n"
            "- **StyleGAN / Stable Diffusion test accuracy:** how often that check was correct on held-out "
            "images from those two generators.\n"
            "- **Final combined score:** the 3 main checks merged into one number.\n"
            "- All scores come from models trained only on StyleGAN and Stable Diffusion faces. "
            "Other generators and edited photos are untested, and the numbers are not proof."
        )