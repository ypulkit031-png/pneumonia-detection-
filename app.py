import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model

# SETTINGS
IMG_SIZE = 224
MODEL_PATH = "efficientnet_pneumonia.keras"

# LOAD MODEL
@st.cache_resource
def load_my_model():
    return load_model(MODEL_PATH)

model = load_my_model()

# EfficientNet preprocessing
preprocess = tf.keras.applications.efficientnet.preprocess_input

# PAGE
st.set_page_config(page_title="AI Pneumonia Detector", layout="centered")

st.title("Pneumonia Detector")
st.write("Lowk slide them lungs in here as an X-ray image to predict NORMAL or PNEUMONIA.")

uploaded_file = st.file_uploader("Choose X-ray image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded X-ray", use_container_width=True)

    # preprocess
    img = image.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img).astype("float32")
    img = np.expand_dims(img, axis=0)
    img = preprocess(img)

    # predict
    pred = model.predict(img)[0][0]
    confidence = float(pred)

    st.write(f"Raw Score: {pred:.6f}")

    if pred >= 0.5:
        st.error(f"Prediction: PNEUMONIA | Confidence: {confidence:.2f}")
    else:
        st.success(f"Prediction: NORMAL | Confidence: {1-confidence:.2f}")
