# DermaScan AI

**AI-Powered Skin Lesion Classification System**

An educational deep learning project that classifies dermoscopic skin images into 7 categories using a custom CNN trained on the DermaMNIST / HAM10000 dataset.

---

## 🩺 Detectable Conditions

| Code | Full Name | Risk |
|---|---|---|
| akiec | Actinic Keratoses | Moderate |
| bcc | Basal Cell Carcinoma | High |
| bkl | Benign Keratosis | Low |
| df | Dermatofibroma | Low |
| mel | Melanoma | High |
| nv | Melanocytic Nevi | Low |
| vasc | Vascular Lesions | Low |

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
cd DermaScan-AI
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train.py
```
Training takes ~5–15 minutes depending on your hardware. The model will be saved to `models/dermascan_model.keras`.

### 3. Launch the Web App
```bash
streamlit run app.py
```
Open your browser at **http://localhost:8501**

### 4. (Optional) Run CLI Prediction
```bash
python predict.py path/to/skin_image.jpg
```

---

## 📁 Project Structure

```
DermaScan-AI/
│
├── app.py                  ← Streamlit web application
├── train.py                ← Model training pipeline
├── predict.py              ← CLI inference module
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
├── .gitignore
│
├── dataset/
│   ├── DermaMNIST-C.csv    ← Metadata (lesion ID, age, sex, localization)
│   └── dermamnist_corrected_28.npz ← Pre-split 28×28 images + labels
│
├── models/
│   └── dermascan_model.keras ← Saved trained model (after training)
│
├── src/
│   ├── preprocessing.py    ← Dataset loading & image preprocessing
│   ├── evaluation.py       ← Metrics, confusion matrix, training curves
│   └── utils.py            ← Shared paths, helpers, risk levels
│
├── reports/
│   ├── model_evaluation.png       ← Training accuracy/loss curves
│   ├── confusion_matrix.png       ← Confusion matrix heatmap
│   └── classification_report.txt  ← Per-class precision/recall/F1
│
├── screenshots/            ← App screenshots
└── docs/
    └── PROJECT_DOCUMENTATION.md
```

---

## 🏗️ Model Architecture

Custom CNN (`DermaScanCNN`):
- **Input:** 64×64×3 (images are upscaled from 28×28)
- **3 Conv blocks** (32 → 64 → 128 filters) with BatchNorm + MaxPool + Dropout
- **GlobalAveragePooling2D**
- **Dense(256)** + BatchNorm + Dropout(0.4)
- **Output:** Dense(7, softmax)

Training details:
- **Optimizer:** Adam (lr=0.001) with ReduceLROnPlateau
- **Loss:** Sparse Categorical Cross-Entropy
- **Class weights:** Balanced to handle the skewed distribution
- **Augmentation:** Random flip, brightness, contrast, saturation

---

## 📊 Dataset

- **Source:** HAM10000 / DermaMNIST
- **Total images:** 10,015
- **Split:** Train 8,215 | Val 573 | Test 1,227
- **Resolution:** 28×28 RGB (resized to 64×64 for training)

---

## ⚠️ Disclaimer

> DermaScan AI is an **educational project** built for demonstration purposes only.  
> Predictions are **not medical diagnoses**. Always consult a qualified dermatologist.

---

## 🛠️ Tech Stack

- Python 3.10+
- TensorFlow / Keras
- NumPy, scikit-learn, Pandas
- Pillow, Matplotlib, Seaborn
- Streamlit
