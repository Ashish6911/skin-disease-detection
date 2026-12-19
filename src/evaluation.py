"""
evaluation.py
-------------
Utilities for evaluating a trained model and saving reports / plots.
"""

import numpy as np
import os


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray,
                   reports_dir: str = "reports"):
    """
    Run full evaluation: accuracy, classification report, confusion matrix.
    Saves plots and text report to `reports_dir`.
    """
    import matplotlib
    matplotlib.use("Agg")          # non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import (classification_report,
                                 confusion_matrix, accuracy_score)
    from src.preprocessing import CLASS_LABELS, CLASS_NAMES

    os.makedirs(reports_dir, exist_ok=True)

    # ── Predictions ───────────────────────────────────────────────────────────
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ Test Accuracy: {acc * 100:.2f}%")

    # ── Classification report ─────────────────────────────────────────────────
    report_txt = classification_report(
        y_test, y_pred,
        target_names=CLASS_LABELS,
        digits=4
    )
    print("\n📊 Classification Report:\n", report_txt)

    report_path = os.path.join(reports_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Test Accuracy: {acc * 100:.2f}%\n\n")
        f.write(report_txt)
    print(f"Saved → {report_path}")

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("DermaScan AI – Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    cm_path = os.path.join(reports_dir, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"Saved → {cm_path}")

    return acc, report_txt, cm


def plot_training_history(history, reports_dir: str = "reports"):
    """
    Plot and save training accuracy / loss curves.
    `history` is the object returned by model.fit().
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(reports_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy
    axes[0].plot(history.history["accuracy"],    label="Train", color="#3b82d4")
    axes[0].plot(history.history["val_accuracy"], label="Val",   color="#f97316")
    axes[0].set_title("Model Accuracy", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"],    label="Train", color="#3b82d4")
    axes[1].plot(history.history["val_loss"], label="Val",   color="#f97316")
    axes[1].set_title("Model Loss", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("DermaScan AI – Training History", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(reports_dir, "model_evaluation.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved → {out_path}")
