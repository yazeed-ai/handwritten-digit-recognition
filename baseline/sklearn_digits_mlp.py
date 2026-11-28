"""
Original version of this project (CYSTECH Practical AI Training, Sep 2026).

A scikit-learn MLP and an SVM trained on the small built-in `digits` dataset
(1,797 images, 8x8 pixels). Kept here for reference and comparison with the
improved CNN on MNIST in `src/train.py`.

Usage:
  python baseline/sklearn_digits_mlp.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    digits = load_digits()
    X, y = digits.data, digits.target
    print(f"Images: {X.shape[0]} | Features per image: {X.shape[1]} (8x8)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, early_stopping=True
    )
    mlp.fit(X_train, y_train)
    y_pred = mlp.predict(X_test)
    print(f"MLP accuracy: {accuracy_score(y_test, y_pred):.2%}")
    print(classification_report(y_test, y_pred))

    svm = SVC(kernel="rbf", gamma=0.001)
    svm.fit(X_train, y_train)
    print(f"SVM accuracy: {accuracy_score(y_test, svm.predict(X_test)):.2%}")

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("MLP confusion matrix (sklearn digits)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=120)
    print(f"Saved {OUTPUT_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
