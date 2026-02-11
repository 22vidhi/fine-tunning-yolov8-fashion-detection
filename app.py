import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np


model = YOLO("best (2).pt")

st.title("👗 Fashion Object Detection")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image")

    img_array = np.array(image)

    results = model(img_array)

   
    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        st.error("❌ this is out of my name of classes .")
    else:
        result_img = results[0].plot()
        st.image(result_img, caption="Detection Result")

        st.success("✅ Fashion item detected!")
