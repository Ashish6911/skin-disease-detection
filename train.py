"""
train.py
--------
DermaScan AI – Model Training Pipeline
=======================================
Run from the DermaScan-AI/ directory:

    python train.py

What this script does:
  1. Loads the DermaMNIST dataset from dataset/dermamnist_corrected_28.npz
  2. Resizes images from 28×28 → 64×64 (better feature extraction)
  3. Applies data augmentation to handle class imbalance
  4. Builds a lightweight custom CNN
  5. Trains with class-weighted loss to handle the skewed class distribution
  6. Evaluates on the held-out test set
  7. Saves the trained model to models/dermascan_model.keras
  8. Saves training curves and confusion matrix to reports/
"""

import os
import sys
import numpy as np

# ── Ensure imports work from project root ─────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing import (load_dataset, resize_images,
                                NUM_CLASSES, TARGET_SIZE, CLASS_LABELS)
from src.evaluation import evaluate_model, plot_training_history
from src.utils import NPZ_PATH, MODEL_PATH, REPORTS_DIR, ensure_dirs


# ── Hyper-parameters ──────────────────────────────────────────────────────────
BATCH_SIZE   = 64
EPOCHS       = 40
LEARNING_RATE = 1e-3
IMG_SIZE     = TARGET_SIZE   # 64


def build_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    """
    Lightweight custom CNN optimised for 64×64 skin lesion images.

    Architecture:
        Input → Conv2D block × 3 (with BatchNorm + MaxPool + Dropout)
        → GlobalAveragePooling2D
        → Dense(256) → Dropout → Dense(num_classes, softmax)
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models, regularizers

    model = models.Sequential([
        # ── Block 1 ──────────────────────────────────────────────────────────
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # ── Block 2 ──────────────────────────────────────────────────────────
        layers.Conv2D(64, (3, 3), padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # ── Block 3 ──────────────────────────────────────────────────────────
        layers.Conv2D(128, (3, 3), padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.30),

        # ── Classifier head ──────────────────────────────────────────────────
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Dropout(0.40),
        layers.Dense(num_classes, activation="softmax"),
    ], name="DermaScanCNN")

    return model


def compute_class_weights(y_train: np.ndarray) -> dict:
    """
    Compute balanced class weights to handle the skewed label distribution
    (e.g., 'nv' has 6705 samples vs 'df' with only 115).
    """
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.arange(NUM_CLASSES)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    return dict(enumerate(weights))


def main():
    ensure_dirs()

    print("=" * 60)
    print("  DermaScan AI – Training Pipeline")
    print("=" * 60)

    # ── 1. Load dataset ───────────────────────────────────────────────────────
    print("\n📂 Loading dataset …")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_dataset(NPZ_PATH)
    print(f"   Train : {X_train.shape[0]} samples")
    print(f"   Val   : {X_val.shape[0]} samples")
    print(f"   Test  : {X_test.shape[0]} samples")

    # ── 2. Resize 28×28 → 64×64 ──────────────────────────────────────────────
    print(f"\n🔄 Resizing images to {IMG_SIZE}×{IMG_SIZE} …")
    X_train = resize_images(X_train, IMG_SIZE)
    X_val   = resize_images(X_val,   IMG_SIZE)
    X_test  = resize_images(X_test,  IMG_SIZE)
    print("   Done.")

    # ── 3. Build model ────────────────────────────────────────────────────────
    import tensorflow as tf

    print("\n🏗️  Building model …")
    model = build_model()
    model.summary()

    # ── 4. Compile ────────────────────────────────────────────────────────────
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # ── 5. Class weights ──────────────────────────────────────────────────────
    class_weights = compute_class_weights(y_train)
    print("\n⚖️  Class weights:", {CLASS_LABELS[k]: f"{v:.2f}"
                                   for k, v in class_weights.items()})

    # ── 6. Callbacks ──────────────────────────────────────────────────────────
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8,
            restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4,
            min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_PATH, monitor="val_accuracy",
            save_best_only=True, verbose=1
        ),
    ]

    # ── 7. Data augmentation (via tf.data) ────────────────────────────────────
    AUTOTUNE = tf.data.AUTOTUNE

    def augment(image, label):
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_flip_up_down(image)
        image = tf.image.random_brightness(image, 0.15)
        image = tf.image.random_contrast(image, 0.85, 1.15)
        image = tf.image.random_saturation(image, 0.85, 1.15)
        image = tf.clip_by_value(image, 0.0, 1.0)
        return image, label

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(len(X_train), seed=42)
        .map(augment, num_parallel_calls=AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_val, y_val))
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )

    # ── 8. Train ──────────────────────────────────────────────────────────────
    print(f"\n🚀 Training for up to {EPOCHS} epochs …\n")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # ── 9. Save final model ───────────────────────────────────────────────────
    model.save(MODEL_PATH)
    print(f"\n💾 Model saved → {MODEL_PATH}")

    # ── 10. Evaluate on test set ──────────────────────────────────────────────
    print("\n📊 Evaluating on test set …")
    evaluate_model(model, X_test, y_test, reports_dir=REPORTS_DIR)
    plot_training_history(history, reports_dir=REPORTS_DIR)

    print("\n✅ Training complete!")
    print(f"   Model   → {MODEL_PATH}")
    print(f"   Reports → {REPORTS_DIR}/")


if __name__ == "__main__":
    main()
