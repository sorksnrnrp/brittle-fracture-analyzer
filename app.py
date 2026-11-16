
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

st.set_page_config(
    page_title="Brittle Fracture Analyzer",
    layout="wide"
)

st.title("Brittle Fracture Area Analyzer")
st.write("Automatic brittle fracture area fraction analysis")

uploaded_file = st.file_uploader(
    "Upload fracture surface image",
    type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    img = np.array(image)

    h, w = img.shape[:2]

    st.subheader("Original Image")
    st.image(img, use_container_width=True)

    st.subheader("Analysis ROI")

    c1, c2 = st.columns(2)

    with c1:
        top = st.slider("Top margin (%)", 0, 40, 0)
        bottom = st.slider("Bottom margin (%)", 0, 40, 0)

    with c2:
        left = st.slider("Left margin (%)", 0, 40, 0)
        right = st.slider("Right margin (%)", 0, 40, 0)

    y1 = int(h * top / 100)
    y2 = int(h * (100 - bottom) / 100)
    x1 = int(w * left / 100)
    x2 = int(w * (100 - right) / 100)

    if x2 <= x1 or y2 <= y1:
        st.error("Invalid ROI settings.")
        st.stop()

    roi = img[y1:y2, x1:x2]

    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)

    otsu_value, _ = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    st.subheader("Threshold Settings")

    st.write(f"Automatic Otsu threshold: {otsu_value:.0f}")

    threshold = st.slider(
        "Manual threshold",
        0, 255, int(otsu_value)
    )

    _, mask = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY_INV
    )

    total_pixels = mask.size
    brittle_pixels = np.count_nonzero(mask)

    fraction = brittle_pixels / total_pixels * 100

    overlay = roi.copy()
    overlay[mask > 0] = (
        0.5 * overlay[mask > 0] +
        0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    st.subheader("Analysis Results")

    col1, col2 = st.columns(2)

    with col1:
        st.image(mask, caption="Brittle Area Mask")

    with col2:
        st.image(overlay, caption="Detected Brittle Area")

    st.metric(
        "Brittle Area Fraction",
        f"{fraction:.2f}%"
    )

    st.metric(
        "Applied Threshold",
        str(threshold)
    )
    
    buffer = io.BytesIO()
    Image.fromarray(overlay).save(buffer, format="PNG")
    
    st.download_button(
    "Download Result Image",
    data=buffer.getvalue(),
    file_name="brittle_result.png",
    mime="image/png"
    )