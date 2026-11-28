"""
Train and evaluate handwritten digit classifiers on MNIST.

Two models are trained on the same data so their results can be compared:
  1. Baseline: a fully connected neural network (MLP)
  2. Main model: a convolutional neural network (CNN) with data augmentation

Outputs (relative to the project root):
  models/mnist_cnn.keras        trained CNN, used by the demo app
  assets/*.png                  training curves, confusion matrix, error analysis
  assets/metrics.json           final test metrics for both models

Usage:
  python src/train.py
  python src/train.py --epochs 20 --batch-size 128
"""

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
NUM_CLASSES = 10


def set_seed(seed: int) -> None:
    """Make results as reproducible as possible."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_data():
    """Load MNIST and scale pixels to [0, 1]. Shape: (N, 28, 28, 1)."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = (x_train.astype("float32") / 255.0)[..., np.newaxis]
    x_test = (x_test.astype("float32") / 255.0)[..., np.newaxis]
    return x_train, y_train, x_test, y_test


def build_mlp() -> keras.Model:
    """Baseline: fully connected network that sees each image as 784 numbers."""
    return keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(128, activation="relu"),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="mlp_baseline",
    )


def build_cnn() -> keras.Model:
    """
    Main model: CNN that learns spatial features (edges, curves, loops).

    The augmentation layers only run during training. They randomly rotate,
    shift and zoom the digits so the model also handles digits that are
    drawn off-centre or tilted, as happens in the live demo.
    """
    augmentation = keras.Sequential(
        [
            layers.RandomRotation(0.08),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )

    return keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            augmentation,
            # Block 1: low-level features
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),
            # Block 2: higher-level features
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),
            # Classifier
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="cnn",
    )


def train(model, x_train, y_train, epochs, batch_size):
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
        ),
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    return history


def evaluate(model, x_test, y_test):
    probs = model.predict(x_test, verbose=0)
    y_pred = probs.argmax(axis=1)
    accuracy = float((y_pred == y_test).mean())
    return accuracy, y_pred, probs


# ---------------------------------------------------------------- plots ---


def plot_samples(x, y, path):
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(x[i].squeeze(), cmap="gray")
        ax.set_title(str(y[i]))
        ax.axis("off")
    fig.suptitle("MNIST samples (label above each image)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_history(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, h in histories.items():
        axes[0].plot(h.history["accuracy"], label=f"{name} train")
        axes[0].plot(h.history["val_accuracy"], "--", label=f"{name} validation")
        axes[1].plot(h.history["loss"], label=f"{name} train")
        axes[1].plot(h.history["val_loss"], "--", label=f"{name} validation")
    axes[0].set_title("Accuracy")
    axes[1].set_title("Loss")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("CNN confusion matrix (MNIST test set)")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(
                j, i, cm[i, j], ha="center", va="center", fontsize=8,
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_misclassified(x, y_true, y_pred, probs, path, n=16):
    """Error analysis: the test images the CNN got wrong."""
    wrong = np.where(y_true != y_pred)[0][:n]
    cols = 8
    rows = int(np.ceil(len(wrong) / cols)) or 1
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2.6 * rows))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, idx in zip(np.atleast_1d(axes).flat, wrong):
        ax.imshow(x[idx].squeeze(), cmap="gray")
        ax.set_title(
            f"true {y_true[idx]} / pred {y_pred[idx]}\n({probs[idx].max():.0%})",
            fontsize=9, color="crimson",
        )
    fig.suptitle("Examples the CNN misclassified")
    fig.tight_layout(h_pad=1.5)
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------- main ---


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    MODELS_DIR.mkdir(exist_ok=True)
    ASSETS_DIR.mkdir(exist_ok=True)

    print("Loading MNIST ...")
    x_train, y_train, x_test, y_test = load_data()
    print(f"Train: {x_train.shape[0]} images | Test: {x_test.shape[0]} images")
    plot_samples(x_train, y_train, ASSETS_DIR / "sample_digits.png")

    results, histories = {}, {}
    for name, builder in [("MLP", build_mlp), ("CNN", build_cnn)]:
        print(f"\n=== Training {name} ===")
        model = builder()
        histories[name] = train(model, x_train, y_train, args.epochs, args.batch_size)
        acc, y_pred, probs = evaluate(model, x_test, y_test)
        results[name] = {
            "test_accuracy": round(acc, 4),
            "test_errors": int((y_pred != y_test).sum()),
            "parameters": int(model.count_params()),
            "epochs_trained": len(histories[name].history["loss"]),
        }
        print(f"{name} test accuracy: {acc:.2%}")
        if name == "CNN":
            cnn, cnn_pred, cnn_probs = model, y_pred, probs

    print("\nCNN classification report:")
    print(classification_report(y_test, cnn_pred, digits=4))

    cnn.save(MODELS_DIR / "mnist_cnn.keras")
    plot_history(histories, ASSETS_DIR / "training_curves.png")
    plot_confusion_matrix(y_test, cnn_pred, ASSETS_DIR / "confusion_matrix.png")
    plot_misclassified(x_test, y_test, cnn_pred, cnn_probs, ASSETS_DIR / "misclassified.png")

    with open(ASSETS_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nSummary:")
    print(json.dumps(results, indent=2))
    print(f"\nModel saved to {MODELS_DIR / 'mnist_cnn.keras'}")


if __name__ == "__main__":
    main()
