# 🧠 AI Image Detection Project

Projet de détection d’images générées par intelligence artificielle à l’aide de Deep Learning (ResNet50 + Grad-CAM).

---

# 📁 Structure du projet

```text
deepfake-detection-app/
│
├── app.py
├── requirements.txt
├── README.md
├── resnet50_ai_real_checkpoint.pth
└── venv/
```

---

# ⚙️ Installation

## 1. Installer Python

Installer Python 3.11 ou 3.12 :

https://www.python.org/downloads/

⚠️ Pendant l’installation, cocher :

```text
Add Python to PATH
```

---

# 🚀 Lancer le projet

## 1. Ouvrir CMD dans le dossier du projet

Exemple :

```bash
cd chemin\vers\deepfake-detection-app
```

---

## 2. Créer un environnement virtuel

```bash
python -m venv venv
```

---

## 3. Activer l’environnement

### Windows

```bash
venv\Scripts\activate
```

### Linux / Mac

```bash
source venv/bin/activate
```

---

## 4. Installer les dépendances

```bash
pip install -r requirements.txt
```

---

# ▶️ Exécuter l’application

```bash
streamlit run app.py
```

Puis ouvrir automatiquement le lien :

```text
http://localhost:8501
```

---

# 🧠 Fonctionnalités

* Upload image
* Classification REAL / FAKE
* Score de confiance
* Explication avec Grad-CAM
* Interface Streamlit

---

# 🛠️ Technologies utilisées

* Python
* PyTorch
* Streamlit
* ResNet50
* Grad-CAM
* OpenCV

---

# 📌 Notes

* Le modèle a été entraîné sur un dataset d’images réelles et générées par IA.
* Les résultats sont probabilistes.
* Certaines images peuvent être mal classifiées selon leur qualité ou leur style.

---

# 👥 Équipe

* Chaimaa MATRAG * Hafsa JALAL * Hafssa BENADDI
