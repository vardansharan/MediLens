"""
src/model.py
CNN architecture, training pipeline, evaluation, and image preprocessing
for the CIFAR-10 classifier.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CLASS_NAMES = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck",
]
IMAGE_SIZE = (32, 32)

PROJECT_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "cifar10_cnn.keras"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"


# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------

def build_model() -> keras.Sequential:
    """
    Compact CNN suitable for CPU training on CIFAR-10.

    The Rescaling layer inside the model normalises raw uint8 pixel values
    (0–255) to [0, 1] at training time.  The same layer runs at inference
    time, so prepare_image() must NOT normalise the array itself.

    RandomFlip is wrapped in a training-only block so it is a no-op during
    inference without needing a separate inference model.
    """
    model = keras.Sequential(
        [
            layers.Input(shape=(32, 32, 3)),
            # Normalise inside the model so the saved model is self-contained.
            layers.Rescaling(1.0 / 255),
            # Data augmentation — active only during model.fit(), skipped at predict().
            layers.RandomFlip("horizontal"),
            layers.RandomTranslation(height_factor=0.1, width_factor=0.1),
            # Block 1
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),
            layers.Dropout(0.2),
            # Block 2
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),
            layers.Dropout(0.3),
            # Block 3
            layers.Conv2D(128, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.4),
            # Classifier head
            layers.Dense(10, activation="softmax"),
        ],
        name="cifar10_cnn",
    )
    return model


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(epochs: int = 8, on_epoch=None):
    """
    Load CIFAR-10, train the compact CNN, evaluate it, and persist the
    model + metrics to the artifacts directory.

    Parameters
    ----------
    epochs:   Maximum number of training epochs (early stopping may end sooner).
    on_epoch: Optional callable(epoch, total_epochs, train_accuracy) called
              at the end of every epoch so a Streamlit progress bar can update.

    Returns
    -------
    (model, metrics_dict)
    """
    # --- data -----------------------------------------------------------------
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    y_train_flat = y_train.reshape(-1)
    y_test_flat = y_test.reshape(-1)
    y_train_enc = keras.utils.to_categorical(y_train_flat, len(CLASS_NAMES))
    y_test_enc = keras.utils.to_categorical(y_test_flat, len(CLASS_NAMES))

    # --- model ----------------------------------------------------------------
    model = build_model()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # --- callbacks ------------------------------------------------------------
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
            verbose=0,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            verbose=0,
        ),
    ]

    if on_epoch is not None:

        class _StreamlitProgress(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                on_epoch(epoch + 1, epochs, float(logs.get("accuracy", 0.0)))

        callbacks.append(_StreamlitProgress())

    # --- training -------------------------------------------------------------
    history = model.fit(
        x_train,
        y_train_enc,
        validation_split=0.1,
        epochs=epochs,
        batch_size=128,
        callbacks=callbacks,
        verbose=0,
    )

    # --- evaluation -----------------------------------------------------------
    test_loss, test_accuracy = model.evaluate(x_test, y_test_enc, verbose=0)

    probabilities = model.predict(x_test, batch_size=256, verbose=0)
    predicted = np.argmax(probabilities, axis=1)

    # Per-class accuracy
    class_accuracy = [
        float(np.mean(predicted[y_test_flat == cls_id] == cls_id))
        for cls_id in range(len(CLASS_NAMES))
    ]

    # Confusion matrix (10×10, counts)
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for true_label, pred_label in zip(y_test_flat, predicted):
        confusion[true_label][pred_label] += 1
    confusion_list = confusion.tolist()

    # Train / validation loss history
    train_loss_hist = [float(v) for v in history.history.get("loss", [])]
    val_loss_hist = [float(v) for v in history.history.get("val_loss", [])]

    metrics = {
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "train_accuracy": [float(v) for v in history.history["accuracy"]],
        "val_accuracy": [float(v) for v in history.history["val_accuracy"]],
        "train_loss": train_loss_hist,
        "val_loss": val_loss_hist,
        "class_accuracy": class_accuracy,
        "confusion_matrix": confusion_list,
        "epochs_completed": len(history.history["accuracy"]),
        "test_images": int(len(x_test)),
    }

    # --- persist --------------------------------------------------------------
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return model, metrics


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def load_model():
    """Return the saved Keras model, or None if it has not been trained yet."""
    if MODEL_PATH.exists():
        try:
            return keras.models.load_model(MODEL_PATH)
        except Exception:
            return None
    return None


def prepare_image(image: Image.Image) -> np.ndarray:
    """
    Convert a PIL image to the batch array expected by the model.

    Steps
    -----
    1. Convert to RGB (handles greyscale, RGBA, palette images).
    2. Resize to 32 × 32 using high-quality Lanczos resampling.
    3. Cast to float32 — values remain in [0, 255].
       The model's own Rescaling(1/255) layer handles normalisation, so
       dividing here would double-normalise and break predictions.
    4. Add a batch dimension → shape (1, 32, 32, 3).
    """
    image = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32)  # shape (32, 32, 3), range 0–255
    return np.expand_dims(array, axis=0)          # shape (1, 32, 32, 3)


def read_metrics() -> dict | None:
    """Load and return the saved metrics JSON, or None if not available."""
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
