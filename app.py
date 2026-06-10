import streamlit as st
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image
import torch.nn.functional as F
import numpy as np

import io
import matplotlib.pyplot as plt

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

import shap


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
st.sidebar.write("- Python (Programmation)")
st.sidebar.write("- PyTorch (Deep Learning)")
st.sidebar.write("- Streamlit (Interface web interactive)")
st.sidebar.write("- ResNet50 (CNN pré-entraîné)")
st.sidebar.write("- Grad-CAM (Visualisation de l’attention du modèle)")
st.sidebar.write("- FFT (Transformée de Fourier)")
st.sidebar.write("- SHAP (SHapley Additive exPlanations)")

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
# FFT Analysis function
# =====================================================


def generate_fft(image):
    """
    Analyse fréquentielle FFT de l'image.
    Les images générées par IA présentent souvent des artefacts
    périodiques visibles dans le spectre de Fourier.
    """
    img_gray = np.array(image.resize(
        (224, 224)).convert("L")).astype(np.float32)

    # Calcul FFT 2D
    f = np.fft.fft2(img_gray)
    fshift = np.fft.fftshift(f)
    magnitude = 20 * np.log(np.abs(fshift) + 1e-8)

    # Normalisation pour affichage
    magnitude_norm = (magnitude - magnitude.min()) / \
        (magnitude.max() - magnitude.min())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.patch.set_facecolor('#f9fafb')

    axes[0].imshow(img_gray, cmap='gray')
    axes[0].set_title("Image (Niveaux de gris)",
                      fontsize=11, fontweight='bold')
    axes[0].axis('off')

    im = axes[1].imshow(magnitude_norm, cmap='hot', vmin=0, vmax=1)
    axes[1].set_title("Spectre FFT (Magnitude)",
                      fontsize=11, fontweight='bold')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120,
                bbox_inches='tight', facecolor='#f9fafb')
    buf.seek(0)
    plt.close()

    return buf, magnitude_norm


def compute_fft_stats(magnitude_norm):
    """Calcule des statistiques sur le spectre FFT."""
    center = magnitude_norm.shape[0] // 2
    r = 10

    # Énergie centrale (basses fréquences)
    low_freq_energy = magnitude_norm[
        center - r:center + r,
        center - r:center + r
    ].mean()

    # Énergie périphérique (hautes fréquences)
    high_freq_energy = magnitude_norm.mean() - low_freq_energy * \
        (r * 2) ** 2 / magnitude_norm.size

    return {
        "Énergie basses fréquences": float(low_freq_energy),
        "Énergie haute fréquence (moy.)": float(magnitude_norm.mean()),
        "Énergie max": float(magnitude_norm.max()),
        "Écart-type spectre": float(magnitude_norm.std()),
    }

# =====================================================
# SHAP function
# =====================================================


def generate_shap(model, image, predicted_class_index):
    try:
        import shap

        input_tensor = transform(image).unsqueeze(0).to(device)
        background = torch.zeros_like(input_tensor).to(device)

        explainer = shap.GradientExplainer(model, background)
        shap_values = explainer.shap_values(input_tensor)

        sv = np.array(shap_values)

        # Supprimer toutes les dimensions inutiles
        sv = np.squeeze(sv)

        # Si SHAP contient les 2 classes, prendre seulement la classe prédite
        if sv.ndim == 4:
            # cas possible : (2, 3, 224, 224)
            if sv.shape[0] == len(class_names):
                sv = sv[predicted_class_index]

            # cas possible : (3, 224, 224, 2)
            elif sv.shape[-1] == len(class_names):
                sv = sv[..., predicted_class_index]

        if sv.ndim == 3:
            # cas : (3, 224, 224)
            if sv.shape[0] == 3:
                sv_agg = sv.mean(axis=0)

            # cas : (224, 224, 3)
            elif sv.shape[-1] == 3:
                sv_agg = sv.mean(axis=-1)

            # cas : (224, 224, 2)
            elif sv.shape[-1] == len(class_names):
                sv_agg = sv[:, :, predicted_class_index]

            else:
                sv_agg = sv.mean(axis=0)

        elif sv.ndim == 2:
            sv_agg = sv

        else:
            return None, f"Shape SHAP non supportée : {sv.shape}"

        img_np = np.array(image.resize((224, 224))) / 255.0

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        fig.patch.set_facecolor("#f9fafb")

        axes[0].imshow(img_np)
        axes[0].set_title("Image originale")
        axes[0].axis("off")

        vmax = np.abs(sv_agg).max()
        if vmax == 0:
            vmax = 1e-8

        axes[1].imshow(sv_agg, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[1].set_title("Carte SHAP")
        axes[1].axis("off")

        sv_norm = (sv_agg - sv_agg.min()) / \
            (sv_agg.max() - sv_agg.min() + 1e-8)

        axes[2].imshow(img_np)
        axes[2].imshow(sv_norm, cmap="jet", alpha=0.45)
        axes[2].set_title("Superposition SHAP")
        axes[2].axis("off")

        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        buf.seek(0)
        plt.close(fig)

        return buf, True

    except ImportError:
        return None, False

    except Exception as e:
        return None, str(e)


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
    fft_buf, magnitude_norm = generate_fft(image)
    fft_stats = compute_fft_stats(magnitude_norm)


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
# FFT Section
# =====================================================
st.markdown("---")
st.subheader("📡 Analyse Fréquentielle — FFT (Transformée de Fourier)")

st.write(
    "La FFT 2D révèle la distribution fréquentielle de l'image. "
    "Les images générées par IA (GAN, Diffusion) présentent souvent des artefacts "
    "périodiques ou des pics anormaux dans le spectre de Fourier, "
    "invisibles à l'œil nu mais détectables fréquentiellement."
)

st.image(fft_buf, caption="Analyse FFT — Spectre de magnitude (échelle log)",
         use_column_width=True)

st.markdown("### 📈 Statistiques du spectre FFT")

fft_col1, fft_col2, fft_col3, fft_col4 = st.columns(4)
stats_items = list(fft_stats.items())

fft_col1.metric(stats_items[0][0], f"{stats_items[0][1]:.4f}")
fft_col2.metric(stats_items[1][0], f"{stats_items[1][1]:.4f}")
fft_col3.metric(stats_items[2][0], f"{stats_items[2][1]:.4f}")
fft_col4.metric(stats_items[3][0], f"{stats_items[3][1]:.4f}")

st.markdown("### 🧭 Comment lire le spectre FFT ?")
st.markdown("""
- **Centre (basses fréquences)** : correspond aux structures globales (formes, contours larges).
- **Périphérie (hautes fréquences)** : correspond aux détails fins, textures et artefacts.
- 🔴 **Pics lumineux périphériques** : caractéristiques des images GAN (artefacts de convolution transposée).
- Une image réelle tend à avoir un spectre en décroissance régulière depuis le centre.
""")

st.info(
    "💡 Les modèles de détection fréquentielle exploitent ces artefacts spectraux "
    "pour identifier les images synthétiques même lorsque la qualité visuelle est très élevée."
)

# =====================================================
# SHAP Section
# =====================================================

st.markdown("---")
st.subheader("🧩 Explicabilité SHAP (SHapley Additive exPlanations)")

st.write(
    "SHAP attribue à chaque pixel une valeur de contribution à la décision finale. "
    "Les valeurs positives (rouges) indiquent les zones qui poussent vers la classe prédite, "
    "les valeurs négatives (bleues) vers la classe opposée."
)

with st.spinner("Calcul des valeurs SHAP en cours (peut prendre quelques secondes)..."):
    shap_buf, shap_status = generate_shap(model, image, predicted_index)

if shap_buf is not None:
    st.image(shap_buf, caption="Analyse SHAP — Carte de contribution par pixel",
             use_column_width=True)

    st.markdown("### 🧭 Comment lire la carte SHAP ?")
    st.markdown("""
- 🔴 **Rouge** : pixels contribuant fortement à la classe prédite.
- 🔵 **Bleu** : pixels qui s'opposent à la classe prédite.
- ⚪ **Neutre** : pixels sans influence significative.
- La superposition (droite) permet de localiser visuellement les zones décisives sur l'image.
""")

    st.success("✅ Analyse SHAP complétée avec succès.")

elif shap_status is False:
    st.warning(
        "⚠️ La librairie `shap` n'est pas installée. "
        "Pour activer cette fonctionnalité, exécutez : `pip install shap`"
    )
else:
    st.warning(f"⚠️ Erreur lors du calcul SHAP : {shap_status}")


# =====================================================
# Comparison Summary
# =====================================================

st.markdown("---")
st.subheader("📋 Synthèse des méthodes d'explicabilité")

summary_col1, summary_col2, summary_col3 = st.columns(3)

with summary_col1:
    st.markdown("#### 🔥 Grad-CAM")
    st.markdown("""
**Type** : Activation spatiale  
**Approche** : Gradients des activations de la dernière couche convolutive  
**Avantage** : Rapide, précis localement  
**Limite** : Résolution limitée à la couche cible
""")

with summary_col2:
    st.markdown("#### 📡 FFT")
    st.markdown("""
**Type** : Analyse fréquentielle  
**Approche** : Transformée de Fourier 2D sur l'image en niveaux de gris  
**Avantage** : Détecte les artefacts périodiques invisibles à l'œil nu  
**Limite** : Pas directement lié à la décision du modèle
""")

with summary_col3:
    st.markdown("#### 🧩 SHAP")
    st.markdown("""
**Type** : Attribution par pixel  
**Approche** : GradientExplainer basé sur la théorie des jeux (Shapley)  
**Avantage** : Explication fidèle et théoriquement fondée  
**Limite** : Coût de calcul plus élevé
""")


# =====================================================
# Limitations section
# =====================================================

st.markdown("---")
st.subheader("⚠️ Limites du prototype")

st.write(
    "Ce prototype est une première version. Les performances peuvent varier selon la qualité, "
    "la résolution et le type d'image importée. Pour une meilleure robustesse, le modèle doit être "
    "testé sur plusieurs datasets et différents générateurs d'images IA."
)
