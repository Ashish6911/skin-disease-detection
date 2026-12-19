# DermaScan AI – Complete Project Documentation

---

## Cover Page

| Field | Details |
|---|---|
| **Project Title** | DermaScan AI – Skin Disease Classification System |
| **Subject** | Artificial Intelligence & Machine Learning |
| **Technology Stack** | Python, TensorFlow/Keras, Streamlit |
| **Dataset** | HAM10000 / DermaMNIST |
| **Project Type** | Educational AI/ML Web Application |

---

## Abstract

DermaScan AI is an educational artificial intelligence project that demonstrates the application of Convolutional Neural Networks (CNNs) to dermoscopic image classification. The system accepts a skin lesion image as input and predicts one of seven possible disease categories with associated confidence scores.

The project is built on the HAM10000 dataset (Human Against Machine with 10,000 training images), distributed as the DermaMNIST benchmark. A custom lightweight CNN is trained using TensorFlow/Keras, with class-balanced weighting to handle the inherent skew in the dataset. The trained model is deployed as a local interactive web application built with Streamlit.

This project is strictly educational and is not intended for clinical use.

---

## 1. Introduction

Skin cancer is among the most common forms of cancer worldwide. Early and accurate detection significantly improves treatment outcomes. Traditional diagnosis relies on trained dermatologists visually examining skin lesions, a process that is time-consuming and subject to human variability.

Machine learning, particularly deep learning with Convolutional Neural Networks, has demonstrated remarkable capability in image classification tasks—including medical imaging. Models trained on large dermatological datasets can learn visual patterns associated with specific lesion types that may not be immediately obvious to the human eye.

DermaScan AI applies these techniques to the DermaMNIST dataset, creating an end-to-end pipeline from raw image loading to a web-based prediction interface.

---

## 2. Problem Statement

The manual identification of skin lesion types from dermoscopic images is:
- **Time-intensive** – requires expert examination
- **Inconsistent** – subject to inter-observer variability
- **Limited in scalability** – cannot serve large populations simultaneously

An AI-based system that can automatically classify lesion images with reasonable accuracy could serve as a valuable screening and educational tool, helping prioritize cases for expert review.

---

## 3. Project Objectives

1. Load and understand the DermaMNIST / HAM10000 dataset.
2. Preprocess dermoscopic images for CNN input.
3. Build a lightweight CNN architecture suitable for 64×64 images.
4. Train the model with class-balanced weights to handle skewed distribution.
5. Evaluate the model using accuracy, precision, recall, F1-score, and confusion matrix.
6. Deploy the trained model as a Streamlit web application.
7. Provide interpretable predictions with confidence scores.
8. Document the complete pipeline in code and report form.

---

## 4. Existing Systems vs Proposed System

### Existing Systems
- **HAM10000 Benchmark Models:** ResNet, EfficientNet, DenseNet variants achieving 85–92% accuracy on this dataset, but typically large and computationally expensive.
- **Commercial Tools:** DermEngine, SkinVision – proprietary, subscription-based, not transparent.
- **Academic Prototypes:** Various Jupyter notebooks exist but lack a production-ready user interface.

### Proposed System (DermaScan AI)
- Lightweight custom CNN trained from scratch—fully transparent.
- No external API dependencies—runs entirely locally.
- Beginner-friendly codebase with clear separation of concerns.
- Interactive Streamlit UI with probability visualization.
- Balanced training to handle class imbalance.
- Complete evaluation pipeline with charts and reports.

---

## 5. Technology Stack

| Component | Technology | Version |
|---|---|---|
| Programming Language | Python | ≥ 3.10 |
| Deep Learning | TensorFlow / Keras | ≥ 2.13 |
| Data Processing | NumPy | ≥ 1.24 |
| ML Utilities | scikit-learn | ≥ 1.3 |
| Data Analysis | Pandas | ≥ 2.0 |
| Image Processing | Pillow (PIL) | ≥ 10.0 |
| Visualization | Matplotlib, Seaborn | ≥ 3.7 / 0.12 |
| Web Application | Streamlit | ≥ 1.28 |

---

## 6. Dataset Description

### Source
- **Dataset Name:** HAM10000 (Human Against Machine with 10000 training images)
- **MedMNIST Distribution:** DermaMNIST (28×28 RGB benchmark)
- **Reference:** Tschandl, P., et al. (2018). Scientific Data.

### Files Used
| File | Description |
|---|---|
| `dermamnist_corrected_28.npz` | Pre-split 28×28 RGB images + integer labels |
| `DermaMNIST-C.csv` | Metadata: lesion ID, image ID, diagnosis code, age, sex, body location, split |

### Split
| Split | Samples |
|---|---|
| Training | 8,215 |
| Validation | 573 |
| Test | 1,227 |
| **Total** | **10,015** |

### Classes
| Label | Code | Full Name | Sample Count |
|---|---|---|---|
| 0 | akiec | Actinic Keratoses | 327 |
| 1 | bcc | Basal Cell Carcinoma | 514 |
| 2 | bkl | Benign Keratosis | 1,099 |
| 3 | df | Dermatofibroma | 115 |
| 4 | mel | Melanoma | 1,113 |
| 5 | nv | Melanocytic Nevi | 6,705 |
| 6 | vasc | Vascular Lesions | 142 |

> **Note:** The dataset is highly imbalanced — `nv` (moles) account for ~67% of all samples.

---

## 7. Dataset Preprocessing

### Steps Applied

1. **Load from NPZ:** Images loaded as uint8 (0–255). Labels loaded as integer arrays.
2. **Normalize:** Pixel values divided by 255.0 → float32 in [0, 1].
3. **Resize:** 28×28 → 64×64 using bilinear interpolation (Pillow) for better CNN feature extraction.
4. **Class Weights:** Computed using `sklearn.utils.class_weight.compute_class_weight("balanced")` to penalize the model for ignoring rare classes.
5. **Data Augmentation (training only):** Applied online via `tf.data`:
   - Random horizontal and vertical flips
   - Random brightness (±15%)
   - Random contrast (±15%)
   - Random saturation (±15%)

No preprocessing is applied to validation or test images except normalization and resizing.

---

## 8. Model Architecture

### DermaScanCNN

```
Input: (64, 64, 3)

── Conv Block 1 ──────────────────────────────────
Conv2D(32, 3×3, same, relu, L2=1e-4)
BatchNormalization
Conv2D(32, 3×3, same, relu)
BatchNormalization
MaxPooling2D(2×2)
Dropout(0.25)

── Conv Block 2 ──────────────────────────────────
Conv2D(64, 3×3, same, relu, L2=1e-4)
BatchNormalization
Conv2D(64, 3×3, same, relu)
BatchNormalization
MaxPooling2D(2×2)
Dropout(0.25)

── Conv Block 3 ──────────────────────────────────
Conv2D(128, 3×3, same, relu, L2=1e-4)
BatchNormalization
Conv2D(128, 3×3, same, relu)
BatchNormalization
MaxPooling2D(2×2)
Dropout(0.30)

── Classifier Head ───────────────────────────────
GlobalAveragePooling2D
Dense(256, relu, L2=1e-4)
BatchNormalization
Dropout(0.40)
Dense(7, softmax)
```

### Design Rationale
- **Batch Normalization:** Stabilizes training and reduces internal covariate shift.
- **Dropout:** Prevents overfitting on the small dataset.
- **L2 Regularization:** Further penalizes large weights.
- **Global Average Pooling:** Reduces parameters vs. Flatten, less prone to overfitting.
- **Class Weights:** Prevents the model from always predicting the majority class `nv`.

---

## 9. Training Methodology

### Configuration
| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Sparse Categorical Cross-Entropy |
| Batch Size | 64 |
| Max Epochs | 40 |

### Callbacks
| Callback | Purpose |
|---|---|
| EarlyStopping (patience=8) | Stop training when val_loss stops improving |
| ReduceLROnPlateau (factor=0.5, patience=4) | Halve learning rate on plateau |
| ModelCheckpoint | Save best model by val_accuracy |

### Avoiding Data Leakage
- The dataset is pre-split in the NPZ file. Train, val, and test sets are strictly separate.
- Augmentation is applied **only** to the training pipeline.
- The test set is **never** used during training or hyperparameter tuning.

---

## 10. System Architecture

```
User Browser
    │
    ▼
Streamlit Web App (app.py)
    │
    ├── Upload Image
    │       │
    │       ▼
    │   src/utils.py → load_image_from_upload()
    │       │
    │       ▼
    │   src/preprocessing.py → preprocess_single_image()
    │       │
    │       ▼
    │   predict.py → predict_image()
    │       │
    │       ▼
    │   models/dermascan_model.keras
    │       │
    │       ▼
    │   Result: class, confidence, all_probabilities
    │
    └── Display: prediction badge, risk level, probability bars
```

---

## 11. Evaluation Metrics

After training, the model is evaluated on the held-out test set (1,227 images).

Reported metrics:
- **Accuracy** – overall fraction of correct predictions
- **Precision** – of all images predicted as class X, how many actually are X
- **Recall** – of all images that are class X, how many were predicted as X
- **F1-Score** – harmonic mean of precision and recall
- **Confusion Matrix** – visualizes per-class correct vs. incorrect predictions

---

## 12. Web Application Features

| Page | Features |
|---|---|
| **Home** | Project overview, stats, class list, disclaimer |
| **Analyze Image** | File upload, image preview, Analyze button, prediction result, confidence bars, risk badge |
| **Model Info** | Architecture table, training config, dataset distribution chart, evaluation reports |
| **About** | Project background, disease descriptions, references |

### UI Design Principles
- Clean white and blue color palette
- Professional medical/AI dashboard aesthetic
- Color-coded risk levels (Low=green, Moderate=orange, High=red)
- Responsive Streamlit layout with columns and cards
- Inline HTML/CSS for polished component styling

---

## 13. How to Run

```bash
# Step 1: Navigate to project root
cd DermaScan-AI

# Step 2: Install dependencies
pip install -r requirements.txt

# Step 3: Train the model (~5–15 min)
python train.py

# Step 4: Launch the web app
streamlit run app.py
# → Open: http://localhost:8501

# Step 5 (optional): CLI prediction
python predict.py path/to/image.jpg
```

---

## 14. References

1. Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data, 5, 180161.

2. Yang, J., Shi, R., Wei, D., et al. (2023). *MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data, 10(1), 1-10.

3. LeCun, Y., Bengio, Y., & Hinton, G. (2015). *Deep learning.* Nature, 521(7553), 436–444.

4. Esteva, A., Kuprel, B., Novoa, R.A., et al. (2017). *Dermatologist-level classification of skin cancer with deep neural networks.* Nature, 542(7639), 115–118.

5. TensorFlow Documentation – https://www.tensorflow.org/

6. Streamlit Documentation – https://docs.streamlit.io/

7. MedMNIST Official Website – https://medmnist.com

---

## 15. Disclaimer

> **DermaScan AI is an educational project created for academic and learning purposes only.**
>
> The predictions generated by this system have **not** been clinically validated and **must not** be used as a substitute for professional medical advice, diagnosis, or treatment. If you have any concerns about skin conditions, please consult a qualified dermatologist or healthcare professional.
