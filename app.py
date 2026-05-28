import streamlit as st
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image
import torch.nn.functional as F
import numpy as np

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


# =====================================================
# Configuration Streamlit
# =====================================================

st.set_page_config(
    page_title="AI Image Detector",
    page_icon="🧠",
    layout="wide"
)


# =====================================================
# CSS
# =====================================================

st.markdown("""
<style>
.main-title {
    font-size: 44px;
    font-weight: 800;
    color: #1f2937;
    text-align: center;
}
.subtitle {
    font-size: 18px;
    color: #4b5563;
    text-align: center;
    margin-bottom: 30px;
}
.card {
    padding: 24px;
    border-radius: 16px;
    background-color: #f9fafb;
    border: 1px solid #e5e7eb;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.05);
}
.fake-result {
    font-size: 30px;
    font-weight: 800;
    color: #dc2626;
}
.real-result {
    font-size: 30px;
    font-weight: 800;
    color: #16a34a;
}
.metric-title {
    font-size: 18px;
    font-weight: 700;
    color: #374151;
}
.note {
    font-size: 15px;
    color: #6b7280;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# Header
# =====================================================

st.markdown(
    '<div class="main-title">🧠 Détection d’images générées par IA</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Prototype basé sur ResNet50 pour classifier une image comme réelle ou générée par intelligence artificielle.</div>',
    unsafe_allow_html=True
)


# =====================================================
# Sidebar
# =====================================================

st.sidebar.title("📌 À propos du projet")

st.sidebar.info(
    "Ce prototype utilise un modèle CNN pré-entraîné ResNet50 avec transfer learning "
    "pour détecter si une image est réelle ou générée par IA."
)

st.sidebar.markdown("### 🛠️ Technologies")
st.sidebar.write("- Python")
st.sidebar.write("- PyTorch")
st.sidebar.write("- Streamlit")
st.sidebar.write("- ResNet50")
st.sidebar.write("- Grad-CAM")

st.sidebar.markdown("### 🎯 Classes")
st.sidebar.write("- **fake** : image générée par IA")
st.sidebar.write("- **real** : image réelle")

st.sidebar.warning(
    "Le résultat est une prédiction probabiliste. "
    "Le modèle peut se tromper, surtout sur des images très différentes du dataset d’entraînement."
)


# =====================================================
# Device
# =====================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================
# Transformations
# =====================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =====================================================
# Load model
# =====================================================

@st.cache_resource
def load_model():
    checkpoint = torch.load(
        "resnet50_ai_real_checkpoint.pth",
        map_location=device
    )

    class_names = checkpoint["class_names"]

    model = models.resnet50(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, len(class_names))

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, class_names


model, class_names = load_model()


# =====================================================
# Prediction function
# =====================================================

def predict_image(model, image):
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    predicted_index = predicted.item()
    predicted_class = class_names[predicted_index]
    confidence_score = confidence.item() * 100

    prob_dict = {
        class_names[i]: probabilities[0][i].item() * 100
        for i in range(len(class_names))
    }

    return predicted_index, predicted_class, confidence_score, prob_dict


# =====================================================
# Grad-CAM function
# =====================================================

def generate_gradcam(model, image, predicted_class_index):
    rgb_img = np.array(image.resize((224, 224))) / 255.0
    rgb_img = rgb_img.astype(np.float32)

    input_tensor = transform(image).unsqueeze(0).to(device)

    target_layers = [model.layer4[-1]]

    cam = GradCAM(
        model=model,
        target_layers=target_layers
    )

    targets = [ClassifierOutputTarget(predicted_class_index)]

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=targets
    )[0, :]

    visualization = show_cam_on_image(
        rgb_img,
        grayscale_cam,
        use_rgb=True
    )

    return visualization


# =====================================================
# Upload section
# =====================================================

st.markdown("---")

uploaded_file = st.file_uploader(
    "📤 Importer une image à analyser",
    type=["jpg", "jpeg", "png", "webp", "jfif"]
)

if uploaded_file is None:
    st.info("Importez une image pour commencer l’analyse.")
    st.stop()


image = Image.open(uploaded_file).convert("RGB")

with st.spinner("Analyse de l’image en cours..."):
    predicted_index, predicted_class, confidence_score, prob_dict = predict_image(
        model,
        image
    )

    gradcam_image = generate_gradcam(
        model,
        image,
        predicted_index
    )


# =====================================================
# Main result
# =====================================================

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🖼️ Image importée")
    st.image(image, use_column_width=True)

with col2:
    st.subheader("📊 Résultat de classification")

    st.markdown('<div class="card">', unsafe_allow_html=True)

    if predicted_class.lower() == "fake":
        st.markdown(
            '<div class="fake-result">FAKE / Image générée par IA</div>',
            unsafe_allow_html=True
        )
        st.error("Le modèle pense que cette image est probablement générée par IA.")
    else:
        st.markdown(
            '<div class="real-result">REAL / Image réelle</div>',
            unsafe_allow_html=True
        )
        st.success("Le modèle pense que cette image est probablement réelle.")

    st.markdown("### Score de confiance")
    st.write(f"**{confidence_score:.2f}%**")
    st.progress(int(confidence_score))

    st.markdown("### Probabilités par classe")

    for cls, prob in prob_dict.items():
        st.write(f"**{cls.upper()}** : {prob:.2f}%")
        st.progress(int(prob))

    st.markdown('</div>', unsafe_allow_html=True)


# =====================================================
# Grad-CAM section
# =====================================================

st.markdown("---")
st.subheader("🔥 Explication avec Grad-CAM")

st.write(
    "Grad-CAM permet de visualiser les zones de l’image qui ont le plus influencé "
    "la décision du modèle CNN."
)

col3, col4 = st.columns([1, 1])

with col3:
    st.image(image, caption="Image originale", use_column_width=True)

with col4:
    st.image(
        gradcam_image,
        caption="Carte Grad-CAM",
        use_column_width=True
    )

st.markdown("### 🧭 Comment lire la carte Grad-CAM ?")

st.markdown("""
- 🔴 **Rouge / Jaune** : zones qui ont fortement influencé la décision du modèle.
- 🟢 **Vert** : zones avec influence moyenne.
- 🔵 **Bleu / Violet** : zones avec faible influence.
""")

st.warning(
    "Important : Grad-CAM ne prouve pas qu’une zone est fausse. "
    "Il montre seulement les régions utilisées par le CNN pour produire sa prédiction."
)


# =====================================================
# Limitations section
# =====================================================

st.markdown("---")
st.subheader("⚠️ Limites du prototype")

st.write(
    "Ce prototype est une première version. Les performances peuvent varier selon la qualité, "
    "la résolution et le type d’image importée. Pour une meilleure robustesse, le modèle doit être "
    "testé sur plusieurs datasets et différents générateurs d’images IA."
)
