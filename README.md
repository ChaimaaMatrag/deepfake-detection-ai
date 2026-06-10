# 🧠 Deepfake Detection using Deep Learning

## 📌 Overview

This project aims to detect whether an image is **REAL** or **AI-generated (FAKE)** using Deep Learning techniques.

The system is based on **ResNet50 Transfer Learning** and provides multiple explainability methods to help understand the model's decisions:

* 🔥 Grad-CAM
* 📡 FFT (Fast Fourier Transform)
* 🧩 SHAP (experimental)

A user-friendly interface was developed using **Streamlit** to allow image upload and real-time analysis.

---

## 🎯 Project Objectives

* Detect AI-generated images.
* Classify images into:

  * REAL
  * FAKE
* Explain model decisions visually.
* Study both spatial and frequency-domain artifacts.
* Build an interactive web application.

---

## 🏗️ Project Architecture

```text
Input Image
     │
     ▼
Preprocessing
     │
     ▼
ResNet50
     │
     ├── Prediction (REAL / FAKE)
     │
     ├── Confidence Score
     │
     ├── Grad-CAM
     │
     ├── FFT Analysis
     │
     └── SHAP Explanation
```

---

## 🧠 Deep Learning Model

### Model

* ResNet50
* Pretrained on ImageNet
* Transfer Learning

### Classification

Binary classification:

| Class | Meaning            |
| ----- | ------------------ |
| REAL  | Authentic image    |
| FAKE  | AI-generated image |

---

## 📂 Dataset

Dataset used:

**AI Generated Images vs Real Images**

Structure:

```text
train/
├── fake/
└── real/

test/
├── fake/
└── real/
```

---

## 📊 Performance

Current model performance:

| Metric    | Score   |
| --------- | ------- |
| Accuracy  | ~89-90% |
| Precision | High    |
| Recall    | High    |
| F1-score  | High    |

The model was evaluated on a separate test set.

---

# 🔥 Grad-CAM

Grad-CAM visualizes which regions of the image influenced the CNN decision.

### Color Interpretation

| Color            | Meaning           |
| ---------------- | ----------------- |
| 🔴 Red / Yellow  | High importance   |
| 🟢 Green         | Medium importance |
| 🔵 Blue / Purple | Low importance    |

Grad-CAM does not prove that a region is fake; it only highlights regions used by the model.

---

# 📡 FFT Analysis

Fast Fourier Transform (FFT) is used to analyze frequency-domain patterns.

Many AI-generated images contain:

* periodic artifacts
* abnormal frequency peaks
* synthetic texture patterns

These artifacts are often invisible to the human eye but visible in the Fourier spectrum.

FFT provides:

* Magnitude Spectrum
* Frequency Statistics
* Frequency Distribution Analysis

---

# 🧩 SHAP (Experimental)

SHAP provides pixel-level contribution analysis.

It identifies:

* Positive contributions
* Negative contributions
* Neutral regions

This helps understand why the model predicts REAL or FAKE.

Note:
SHAP is computationally expensive and remains experimental in this project.

---

## 💻 Streamlit Application

Features:

* Upload image
* REAL / FAKE prediction
* Confidence score
* Probability distribution
* Grad-CAM visualization
* FFT visualization
* SHAP explanation
* Modern interface

Supported formats:

* JPG
* JPEG
* PNG
* WEBP
* JFIF

---

## 🛠️ Technologies

### Programming

* Python

### Deep Learning

* PyTorch
* TorchVision

### Explainability

* Grad-CAM
* SHAP

### Image Processing

* OpenCV
* NumPy
* Matplotlib

### Interface

* Streamlit

---

## 📁 Project Structure

```text
deepfake-detection-ai/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── Dockerfile
├── resnet50_ai_real_checkpoint.pth
│
└── assets/
```

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/ChaimaaMatrag/deepfake-detection-ai.git
```

### Enter Project

```bash
cd deepfake-detection-ai
```

### Create Virtual Environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Linux / Mac:

```bash
python3 -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
streamlit run app.py
```

---

## 🚀 Future Improvements

* Vision Transformer (ViT)
* Multi-dataset evaluation
* Better SHAP optimization
* Docker containerization
* Cloud deployment
* Real-time webcam detection
* Ensemble models

---

## ⚠️ Limitations

* Results depend on the training dataset.
* New image generators may reduce performance.
* Some highly realistic images may be misclassified.
* Explainability methods remain approximations.

---

## 👥 Team

* Chaimaa MATRAG
* Hafsa JALAL
* Hafssa BENADDI

---

## 👨‍🏫 Supervisor

Pr. Youness Abouqora

---

## 📜 License

Academic project for educational and research purposes.
