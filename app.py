import cv2
import numpy as np
import streamlit as st
import torch

from src.utils.inference import build_inference_transform, load_checkpoint

CHECKPOINT = "checkpoints/best.pt"  # written by train.py

st.set_page_config(page_title="Wildlife Species Classifier", page_icon="🦜")
st.title("🦜 Wildlife Species Classifier")


@st.cache_resource
def load():
    model, cfg = load_checkpoint(CHECKPOINT, torch.device("cpu"))
    # Class names and image size come from the checkpoint, so they always
    # match the trained model (they were hard-coded before).
    classes = sorted(cfg["data"]["species_classes"])
    transform = build_inference_transform(cfg["data"]["image_size"])
    return model, classes, transform


try:
    model, classes, transform = load()
except FileNotFoundError:
    st.error(f"No model found at `{CHECKPOINT}`. Run `python train.py` first.")
    st.stop()

st.caption("Recognises: " + ", ".join(c.title() for c in classes))

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
    image = cv2.cvtColor(cv2.imdecode(file_bytes, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    st.image(image, caption="Uploaded image", use_container_width=True)

    # Same preprocessing as evaluation (resize + ImageNet normalisation).
    tensor = transform(image=image)["image"].unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]

    top = probs.topk(min(3, len(classes)))
    best_p, best_i = top.values[0].item(), top.indices[0].item()
    if best_p < 0.5:
        st.warning(f"Not sure. Best guess: {classes[best_i].title()} ({best_p:.0%}). "
                   "The image may show a species the model wasn't trained on.")
    else:
        st.success(f"Prediction: {classes[best_i].title()} ({best_p:.0%})")
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        st.progress(p, text=f"{classes[i].title()}: {p:.1%}")
