"""
GET 324 — Mini-Project: Tomato Leaf Classifier
Healthy Tomato vs. Tomato Bacterial Spot

Streamlit web application that loads the trained CNN (transfer-learning
MobileNetV2) and classifies an uploaded tomato leaf photo as either
'healthy' or 'bacterial_spot'.

Run locally:
    streamlit run app.py

Deploy:
    Push this repo to GitHub, then deploy on https://share.streamlit.io
    pointing at app.py as the entry point.
"""

import json
import os

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
MODEL_PATH = "artifacts/tomato_bacterial_spot_classifier.keras"
CLASS_NAMES_PATH = "artifacts/class_names.json"
IMG_SIZE = (224, 224)

st.set_page_config(
    page_title="Tomato Leaf Health Classifier",
    page_icon="🍅",
    layout="centered",
)


# --------------------------------------------------------------------------
# Model loading (cached so it only loads once per session)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_model_and_classes():
    if not os.path.exists(MODEL_PATH):
        return None, None
    model = tf.keras.models.load_model(MODEL_PATH)
    if os.path.exists(CLASS_NAMES_PATH):
        with open(CLASS_NAMES_PATH, "r") as f:
            class_names = json.load(f)
    else:
        class_names = ["healthy", "bacterial_spot"]
    return model, class_names


def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    """Resize, convert to array, and apply MobileNetV2 preprocessing."""
    img = pil_image.convert("RGB").resize(IMG_SIZE)
    arr = tf.keras.utils.img_to_array(img)
    arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


def predict(model, class_names, pil_image: Image.Image):
    x = preprocess_image(pil_image)
    prob = float(model.predict(x, verbose=0).ravel()[0])
    # class index 1 -> class_names[1] (bacterial_spot), index 0 -> healthy
    predicted_idx = int(prob >= 0.5)
    predicted_label = class_names[predicted_idx]
    confidence = prob if predicted_idx == 1 else (1 - prob)
    return predicted_label, confidence, prob


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.title("🍅 Tomato Leaf Health Classifier")
st.markdown(
    "Upload a photo of a tomato leaf. The model predicts whether it is "
    "**healthy** or shows signs of **bacterial spot** "
    "(*Xanthomonas* spp.), using a MobileNetV2-based CNN trained on the "
    "PlantVillage dataset."
)

model, class_names = load_model_and_classes()

if model is None:
    st.error(
        f"Model file not found at `{MODEL_PATH}`. Make sure "
        "`artifacts/tomato_bacterial_spot_classifier.keras` and "
        "`artifacts/class_names.json` are included in the repository "
        "(see the training notebook)."
    )
    st.stop()

with st.sidebar:
    st.header("About")
    st.write(
        "**Course:** GET 324 — Cloud Computing and AI Model Deployment\n\n"
        "**Task:** Binary image classification\n\n"
        "**Classes:** healthy, bacterial_spot\n\n"
        "**Model:** MobileNetV2 (transfer learning, fine-tuned)\n\n"
        "**Dataset:** PlantVillage (real photographs)"
    )
    st.divider()
    threshold = st.slider(
        "Decision threshold (probability of 'bacterial_spot')",
        min_value=0.0, max_value=1.0, value=0.5, step=0.01,
        help="Raise this to reduce false positives for disease detection; "
             "lower it to catch more suspected cases.",
    )

uploaded_file = st.file_uploader(
    "Upload a tomato leaf image", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    pil_image = Image.open(uploaded_file)
    st.image(pil_image, caption="Uploaded image", use_container_width=True)

    with st.spinner("Analyzing leaf..."):
        x = preprocess_image(pil_image)
        prob = float(model.predict(x, verbose=0).ravel()[0])

    predicted_idx = int(prob >= threshold)
    predicted_label = class_names[predicted_idx]
    confidence = prob if predicted_idx == 1 else (1 - prob)

    st.subheader("Result")
    if predicted_label == "bacterial_spot":
        st.error(f"⚠️ Predicted: **Bacterial Spot** (confidence: {confidence:.1%})")
        st.markdown(
            "- Isolate affected plants to limit spread.\n"
            "- Avoid overhead watering; water at the base.\n"
            "- Consider copper-based bactericide treatment.\n"
            "- Consult a plant pathologist / agricultural extension officer "
            "for confirmation and treatment plan."
        )
    else:
        st.success(f"✅ Predicted: **Healthy** (confidence: {confidence:.1%})")
        st.markdown("No signs of bacterial spot detected in this image.")

    st.progress(prob)
    st.caption(
        f"Raw model output (probability of bacterial_spot class): {prob:.4f}"
    )

    with st.expander("Prediction details"):
        st.json(
            {
                "predicted_class": predicted_label,
                "confidence": round(confidence, 4),
                "raw_probability_bacterial_spot": round(prob, 4),
                "threshold_used": threshold,
                "class_index_mapping": {
                    str(i): name for i, name in enumerate(class_names)
                },
            }
        )
else:
    st.info("Upload a JPG or PNG image of a tomato leaf to get a prediction.")

st.divider()
st.caption(
    "GET 324 Mini-Project — Lab Exercise 10. Model trained on the public "
    "PlantVillage dataset (Hughes & Salathé, 2015). This tool is for "
    "educational demonstration and is not a substitute for professional "
    "agronomic diagnosis."
)
