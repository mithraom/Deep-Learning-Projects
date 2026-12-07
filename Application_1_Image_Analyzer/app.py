"""Digital Image Processing Simulator
Run with:  streamlit run app.py
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Digital Image Processing Simulator", layout="wide")

st.title("Digital Image Processing Simulator")
st.caption("Image viewing, bits & bytes analysis, sampling and quantization")


# ---------------------------------------------------------------- helpers
def load_image(file) -> np.ndarray:
    """Load an uploaded file as an RGB uint8 NumPy array."""
    return np.array(Image.open(file).convert("RGB"))


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def sample_image(img: np.ndarray, factor: int) -> np.ndarray:
    """Reduce resolution by keeping every `factor`-th pixel."""
    return img[::factor, ::factor]


def quantize(gray: np.ndarray, levels: int) -> np.ndarray:
    """Reduce a grayscale image to `levels` intensity levels (0-255 range)."""
    step = 256 / levels
    q = np.floor(gray / step)                       # level index 0..levels-1
    return (q * (255 / (levels - 1))).astype(np.uint8)


def show(img, title, cmap=None):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=255 if cmap else None)
    ax.set_title(title)
    ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------- step 1
st.header("Step 1: Upload Image")
uploaded = st.file_uploader("Upload a JPG or PNG image", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("Upload an image to begin exploring the four modules.")
    st.stop()

rgb = load_image(uploaded)
gray = to_gray(rgb)
h, w = gray.shape
st.success(f"Image loaded: {uploaded.name}")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Image Viewer", "Bits & Bytes", "Sampling", "Quantization"]
)

# ---------------------------------------------------------------- module 1
with tab1:
    st.subheader("Module 1: Digital Image Viewer")
    c1, c2 = st.columns(2)
    with c1:
        show(rgb, "Original RGB image")
    with c2:
        show(gray, "Grayscale image", cmap="gray")

    st.write(f"**Dimensions:** {w} x {h} pixels (width x height)")
    st.write(f"**RGB array shape:** {rgb.shape}   |   **Grayscale array shape:** {gray.shape}")

    st.markdown("**Inspect pixel values (top-left 8x8 block of the grayscale image)**")
    st.dataframe(gray[:8, :8])

# ---------------------------------------------------------------- module 2
with tab2:
    st.subheader("Module 2: Bits and Bytes Analyzer")

    total_pixels = w * h
    bpp_gray = 8
    bpp_rgb = 24
    bytes_gray = total_pixels * bpp_gray // 8
    bytes_rgb = total_pixels * bpp_rgb // 8

    m1, m2, m3 = st.columns(3)
    m1.metric("Width", f"{w} px")
    m2.metric("Height", f"{h} px")
    m3.metric("Total pixels", f"{total_pixels:,}")

    st.table(
        {
            "Image type": ["Grayscale", "RGB colour"],
            "Bits per pixel": [bpp_gray, bpp_rgb],
            "Memory (bytes)": [f"{bytes_gray:,}", f"{bytes_rgb:,}"],
            "Memory (KB)": [f"{bytes_gray / 1024:.2f}", f"{bytes_rgb / 1024:.2f}"],
        }
    )
    st.caption("Memory = width x height x bits per pixel / 8")

    st.markdown("**Individual pixel value**")
    pc1, pc2 = st.columns(2)
    x = pc1.number_input("Column (x)", 0, w - 1, 0)
    y = pc2.number_input("Row (y)", 0, h - 1, 0)
    r, g, b = rgb[int(y), int(x)]
    gv = gray[int(y), int(x)]
    st.write(
        f"Pixel ({int(x)}, {int(y)}) -> R={r}, G={g}, B={b} | Grayscale={gv} "
        f"(binary {gv:08b})"
    )

# ---------------------------------------------------------------- module 3
with tab3:
    st.subheader("Module 3: Image Sampling")
    factor = st.selectbox("Sampling factor", [2, 4, 8])
    sampled = sample_image(gray, factor)
    sh, sw = sampled.shape

    c1, c2 = st.columns(2)
    with c1:
        show(gray, f"Original ({w} x {h})", cmap="gray")
    with c2:
        show(sampled, f"Sampled by {factor} ({sw} x {sh})", cmap="gray")

    st.table(
        {
            "": ["Original", "Sampled"],
            "Dimensions": [f"{w} x {h}", f"{sw} x {sh}"],
            "Total pixels": [f"{w * h:,}", f"{sw * sh:,}"],
            "Memory (KB)": [f"{w * h / 1024:.2f}", f"{sw * sh / 1024:.2f}"],
        }
    )
    st.write(f"Pixel count reduced by a factor of **{(w * h) / (sw * sh):.1f}**.")

# ---------------------------------------------------------------- module 4
with tab4:
    st.subheader("Module 4: Image Quantization")
    levels = st.selectbox("Intensity levels", [2, 4, 8, 16])
    q = quantize(gray, levels)

    c1, c2 = st.columns(2)
    with c1:
        show(gray, "Original grayscale (256 levels)", cmap="gray")
    with c2:
        show(q, f"Quantized to {levels} levels", cmap="gray")

    bits = int(np.log2(levels))
    mse = float(np.mean((gray.astype(float) - q.astype(float)) ** 2))
    st.write(
        f"**Bits per pixel:** 8 -> {bits}  |  "
        f"**Unique levels present:** {len(np.unique(q))}  |  "
        f"**MSE vs original:** {mse:.2f}"
    )

    st.markdown("**Histogram comparison**")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].hist(gray.ravel(), bins=256, range=(0, 255))
    axes[0].set_title("Original histogram")
    axes[1].hist(q.ravel(), bins=256, range=(0, 255))
    axes[1].set_title(f"Quantized histogram ({levels} levels)")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**Side-by-side comparison of all levels**")
    cols = st.columns(4)
    for col, lv in zip(cols, [2, 4, 8, 16]):
        col.image(quantize(gray, lv), caption=f"{lv} levels", use_container_width=True)