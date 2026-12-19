"""
predict.py
----------
DermaScan AI – Inference Module
================================
Stand-alone usage:

    python predict.py path/to/skin_image.jpg

Returns the top-3 predicted classes with confidence scores.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing import preprocess_single_image, LABEL_INFO, CLASS_LABELS
from src.utils import MODEL_PATH


def load_model():
    """Load the saved Keras model from disk."""
    import tensorflow as tf

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at: {MODEL_PATH}\n"
            "Please run  python train.py  first."
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    return model


def predict_image(image_array: np.ndarray, model=None):
    """
    Predict the skin lesion class for a given image.

    Parameters
    ----------
    image_array : np.ndarray
        Raw image as uint8 (H×W×3) or float32 (H×W×3).
    model : Keras model, optional
        If None, loads the model from disk.

    Returns
    -------
    dict with keys:
        predicted_class  : int
        predicted_label  : str  (e.g. "Melanoma")
        predicted_code   : str  (e.g. "mel")
        confidence       : float  (0–100 %)
        all_probabilities: list[dict]  sorted by probability desc
        description      : str
    """
    if model is None:
        model = load_model()

    # Preprocess → (1, 64, 64, 3) float32
    x = preprocess_single_image(image_array)

    # Inference
    probs = model.predict(x, verbose=0)[0]   # shape (7,)

    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx]) * 100.0

    # Build ranked probability list
    all_probs = [
        {
            "class_idx": i,
            "code":      LABEL_INFO[i][0],
            "label":     LABEL_INFO[i][1],
            "prob":      float(probs[i]) * 100.0,
        }
        for i in range(len(probs))
    ]
    all_probs.sort(key=lambda x: x["prob"], reverse=True)

    return {
        "predicted_class":   pred_idx,
        "predicted_label":   LABEL_INFO[pred_idx][1],
        "predicted_code":    LABEL_INFO[pred_idx][0],
        "confidence":        confidence,
        "all_probabilities": all_probs,
        "description":       LABEL_INFO[pred_idx][2],
    }


# ── CLI entry-point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    img_path = sys.argv[1]

    from PIL import Image
    img = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)

    result = predict_image(img)

    print("\n" + "=" * 50)
    print("  DermaScan AI – Prediction Result")
    print("=" * 50)
    print(f"  Predicted Class : {result['predicted_label']} ({result['predicted_code']})")
    print(f"  Confidence      : {result['confidence']:.2f}%")
    print(f"  Description     : {result['description']}")
    print("\n  Top-3 Probabilities:")
    for entry in result["all_probabilities"][:3]:
        bar = "█" * int(entry["prob"] / 5)
        print(f"    {entry['label']:30s} {entry['prob']:6.2f}%  {bar}")
    print("=" * 50)
