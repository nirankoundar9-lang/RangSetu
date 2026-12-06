import io
import numpy as np
import streamlit as st
from PIL import Image
from rangsetu_score import rangsetu_score, simulate
from rangsetu_fix import new_palette, recolour, gentle_palette, recolour_soft
from rangsetu_score import key_colours

st.set_page_config(page_title="RangSetu", layout="wide")
st.title("RangSetu")
st.caption("Checks whether a textbook figure still works for colour-blind readers, and fixes it if not.")

with st.sidebar:
    st.header("Settings")
    tau = st.slider("Pass threshold τ (CIEDE2000)", 3, 25, 10,
                    help="A colour pair fails if its gap drops below this in the protan or deutan view.")
    distinct = st.slider("Colours count as different above", 5, 30, 15)
    pass_mark = st.slider("Figure passes if score ≥", 50, 100, 90)
    mode = st.radio("Fix style", ["Gentle: keep the original look", "Strong: colour-blind-safe palette"],
                    help="Gentle changes only the clashing colours, mostly by making one lighter or darker. "
                         "Strong replaces every colour with the Okabe-Ito palette.")

up = st.file_uploader("Upload a figure (PNG or JPG)", type=["png", "jpg", "jpeg"])
if not up:
    st.info("Upload a map, chart or diagram from a textbook to start.")
    st.stop()

img = Image.open(up).convert("RGB")
img.thumbnail((1400, 1400))                      # keep it fast
arr = np.array(img)


def view(a, kind):
    return (simulate(a.astype(float) / 255.0, kind) * 255).round().astype(np.uint8)


with st.spinner("Scoring…"):
    score, cols, failing = rangsetu_score(arr, tau=tau, distinct=distinct)

ok = score >= pass_mark and not failing   # any collapsing pair = fail, even if small
st.subheader(f"Score: {score:.1f} / 100  {'✅ Passes' if ok else '❌ Fails'}")

c1, c2, c3 = st.columns(3)
c1.image(arr, caption="As printed", use_container_width=True)
c2.image(view(arr, "protanomaly"), caption="Protan view (red-blind)", use_container_width=True)
c3.image(view(arr, "deuteranomaly"), caption="Deutan view (green-blind)", use_container_width=True)
st.caption("The protan and deutan views always look brownish: that is how colour-blind readers see colour. Judge the fix by the Fixed image (does it still look good?) and by whether the colours stay apart in the colour-blind views.")

if len(cols):
    st.markdown("**Key colours found**")
    st.image(np.repeat(np.repeat((cols[None] * 255).astype(np.uint8), 40, 0), 60, 1))
if failing:
    st.markdown("**Colour pairs that collapse for colour-blind readers**")
    for i, j, d in failing:
        a, b = (cols[i] * 255).astype(int), (cols[j] * 255).astype(int)
        st.markdown(f"- rgb{tuple(a)} vs rgb{tuple(b)} → gap only {d}")

if not ok:
    st.divider()
    st.subheader("Fixed version")
    if mode.startswith("Gentle"):
        _, shares = key_colours(arr)
        newc = gentle_palette(cols, shares, tau=tau + 6, distinct=distinct)
        if newc is None:
            st.info("Gentle fix couldn't separate the colours; using the safe palette instead.")
            newc = new_palette(cols, tau=tau)
            painter = recolour
        else:
            painter = recolour_soft
            changed = sum(1 for a, b in zip(cols, newc) if np.abs(a - b).max() > 1e-3)
            st.caption(f"Changed {changed} of {len(cols)} colours; the rest are untouched.")
    else:
        newc = new_palette(cols, tau=tau)
        painter = recolour
    if newc is None:
        st.warning("No safe palette found for this figure. Flag it: it needs text labels or patterns.")
    else:
        fixed = painter(arr, cols, newc)
        s2, _, _ = rangsetu_score(fixed, tau=tau, distinct=distinct)
        st.markdown(f"**Score after fix: {s2:.1f} / 100** (was {score:.1f})")
        f1, f2, f3 = st.columns(3)
        f1.image(fixed, caption="Fixed", use_container_width=True)
        f2.image(view(fixed, "protanomaly"), caption="Fixed, protan view", use_container_width=True)
        f3.image(view(fixed, "deuteranomaly"), caption="Fixed, deutan view", use_container_width=True)
        buf = io.BytesIO()
        Image.fromarray(fixed).save(buf, format="PNG")
        st.download_button("Download fixed figure", buf.getvalue(), "rangsetu_fixed.png", "image/png")
