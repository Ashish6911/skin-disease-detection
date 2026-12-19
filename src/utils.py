"""
utils.py
--------
Shared helper utilities for DermaScan AI.
"""

import os
import numpy as np


# ── Paths (relative to DermaScan-AI/ root) ────────────────────────────────────
ROOT_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(ROOT_DIR, "dataset")
MODEL_DIR   = os.path.join(ROOT_DIR, "models")
REPORTS_DIR = os.path.join(ROOT_DIR, "reports")

NPZ_PATH    = os.path.join(DATASET_DIR, "dermamnist_corrected_28.npz")
CSV_PATH    = os.path.join(DATASET_DIR, "DermaMNIST-C.csv")
MODEL_PATH  = os.path.join(MODEL_DIR,   "dermascan_model.keras")


def ensure_dirs():
    """Create all required output directories if they don't exist."""
    for d in [MODEL_DIR, REPORTS_DIR,
              os.path.join(ROOT_DIR, "screenshots"),
              os.path.join(ROOT_DIR, "docs")]:
        os.makedirs(d, exist_ok=True)


def get_class_color(class_idx: int) -> str:
    """Return a hex color associated with each class for UI display."""
    colors = {
        0: "#f97316",   # akiec – orange
        1: "#ef4444",   # bcc   – red
        2: "#22c55e",   # bkl   – green
        3: "#3b82f6",   # df    – blue
        4: "#dc2626",   # mel   – deep red
        5: "#10b981",   # nv    – emerald
        6: "#8b5cf6",   # vasc  – purple
    }
    return colors.get(class_idx, "#6b7280")


def get_risk_level(class_idx: int) -> tuple:
    """
    Return (risk_label, risk_color) for a predicted class.
    Used to display a risk badge in the UI.
    """
    risk = {
        0: ("Moderate Risk",  "#f97316"),
        1: ("High Risk",      "#ef4444"),
        2: ("Low Risk",       "#22c55e"),
        3: ("Low Risk",       "#22c55e"),
        4: ("High Risk",      "#ef4444"),
        5: ("Low Risk",       "#22c55e"),
        6: ("Low Risk",       "#22c55e"),
    }
    return risk.get(class_idx, ("Unknown", "#6b7280"))


def load_image_from_upload(uploaded_file) -> np.ndarray:
    """
    Convert a Streamlit UploadedFile to a uint8 NumPy array (H×W×3).
    """
    from PIL import Image
    import io

    img = Image.open(io.BytesIO(uploaded_file.read())).convert("RGB")
    return np.array(img, dtype=np.uint8)


def model_exists() -> bool:
    """Return True if a trained model file already exists."""
    return os.path.exists(MODEL_PATH)
