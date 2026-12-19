"""
preprocessing.py
----------------
Loads the DermaMNIST dataset from the .npz file and returns
ready-to-use train / val / test splits as NumPy arrays.
"""

import numpy as np
import os

# ── Label mapping ──────────────────────────────────────────────────────────────
# DermaMNIST integer label → (short code, full name, description)
LABEL_INFO = {
    0: ("akiec", "Actinic Keratoses",
        "Pre-cancerous skin patches caused by sun damage. Can develop into squamous cell carcinoma."),
    1: ("bcc",   "Basal Cell Carcinoma",
        "The most common form of skin cancer. Grows slowly and rarely spreads."),
    2: ("bkl",   "Benign Keratosis",
        "Non-cancerous skin growth including seborrheic keratoses and solar lentigines."),
    3: ("df",    "Dermatofibroma",
        "Common benign fibrous skin nodule, usually on the legs. Rarely requires treatment."),
    4: ("mel",   "Melanoma",
        "The most dangerous skin cancer. Originates from pigment-producing cells (melanocytes)."),
    5: ("nv",    "Melanocytic Nevi",
        "Common moles – benign clusters of pigmented cells. Usually harmless."),
    6: ("vasc",  "Vascular Lesions",
        "Includes angiomas and hemorrhages. Usually benign vascular skin abnormalities."),
}

CLASS_NAMES   = [LABEL_INFO[i][0] for i in range(7)]
CLASS_LABELS  = [LABEL_INFO[i][1] for i in range(7)]
NUM_CLASSES   = 7
IMAGE_SIZE    = 28   # native resolution in the dataset
TARGET_SIZE   = 64   # resize target for the CNN (improves accuracy)


def load_dataset(npz_path: str):
    """
    Load the pre-split dataset from the .npz file.

    Returns
    -------
    (X_train, y_train), (X_val, y_val), (X_test, y_test)
        Images as float32 in [0, 1], labels as int32 1-D arrays.
    """
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Dataset file not found: {npz_path}")

    data = np.load(npz_path)

    X_train = data["train_images"].astype(np.float32) / 255.0
    y_train = data["train_labels"].flatten().astype(np.int32)

    X_val   = data["val_images"].astype(np.float32) / 255.0
    y_val   = data["val_labels"].flatten().astype(np.int32)

    X_test  = data["test_images"].astype(np.float32) / 255.0
    y_test  = data["test_labels"].flatten().astype(np.int32)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def resize_images(images: np.ndarray, size: int = TARGET_SIZE) -> np.ndarray:
    """
    Resize a batch of images to (size × size) using bilinear interpolation.
    Uses only NumPy / PIL to avoid heavy dependencies at import time.
    """
    from PIL import Image

    resized = np.zeros((len(images), size, size, 3), dtype=np.float32)
    for i, img in enumerate(images):
        pil_img = Image.fromarray((img * 255).astype(np.uint8))
        pil_img = pil_img.resize((size, size), Image.BILINEAR)
        resized[i] = np.array(pil_img, dtype=np.float32) / 255.0
    return resized


def preprocess_single_image(image_array: np.ndarray, size: int = TARGET_SIZE) -> np.ndarray:
    """
    Preprocess a single image (H×W×3, uint8 or float) for inference.
    Returns shape (1, size, size, 3) float32 in [0, 1].
    """
    from PIL import Image

    if image_array.dtype != np.uint8:
        image_array = (image_array * 255).astype(np.uint8)

    pil_img = Image.fromarray(image_array).convert("RGB")
    pil_img = pil_img.resize((size, size), Image.BILINEAR)
    arr = np.array(pil_img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)
