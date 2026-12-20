
import os
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from model import load_model, CLASSES, IMAGE_SIZE

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    APP_DIR, "resnet18_finetuned_best.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

st.set_page_config(
    page_title="Pneumonia Detection",
    page_icon="🩻",
    layout="centered"
)

st.title("🩻 Pneumonia Detection")
st.write(
    "Upload a chest X-ray image to obtain an experimental "
    "NORMAL/PNEUMONIA classification."
)

st.warning(
    "Research prototype only. This tool is not a medical "
    "diagnostic device. Do not use its output to make "
    "medical decisions or delay professional care."
)

@st.cache_resource
def get_model():
    return load_model(MODEL_PATH, DEVICE)

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

uploaded_file = st.file_uploader(
    "Choose a chest X-ray image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded chest X-ray",
            use_container_width=True
        )

        if st.button("Analyze X-ray", type="primary"):
            with st.spinner("Analyzing image..."):
                model = get_model()
                input_tensor = transform(image).unsqueeze(0)
                input_tensor = input_tensor.to(DEVICE)

                with torch.inference_mode():
                    outputs = model(input_tensor)
                    probabilities = F.softmax(
                        outputs.float(), dim=1
                    )[0]

                predicted_index = int(
                    probabilities.argmax().item()
                )
                predicted_class = CLASSES[predicted_index]

            st.subheader("Model output")

            if predicted_class == "PNEUMONIA":
                st.error("Predicted class: PNEUMONIA")
            else:
                st.success("Predicted class: NORMAL")

            col1, col2 = st.columns(2)

            col1.metric(
                "NORMAL score",
                f"{probabilities[0].item() * 100:.2f}%"
            )

            col2.metric(
                "PNEUMONIA score",
                f"{probabilities[1].item() * 100:.2f}%"
            )

            st.caption(
                "Scores are model outputs, not calibrated "
                "clinical probabilities. Predictions may be wrong."
            )

    except Exception as exc:
        st.error(
            "Could not process this image. "
            "Please try another PNG or JPEG image."
        )
        st.exception(exc)

st.divider()
st.caption(
    "Educational project — ResNet18 fine-tuned on a chest "
    "X-ray dataset. Not validated for clinical use."
)
