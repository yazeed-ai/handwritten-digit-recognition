# ✍️ Handwritten Digit Recognition — CNN + Live Demo

A convolutional neural network that recognises handwritten digits (0–9) with **99.23% accuracy** on the MNIST test set, plus an interactive web demo where you draw a digit and the model predicts it in real time — **running entirely in the browser**.

**▶ Live demo:** [huggingface.co/spaces/yazeed-abdelhafez/handwritten-digit-recognition](https://huggingface.co/spaces/yazeed-abdelhafez/handwritten-digit-recognition)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![ONNX](https://img.shields.io/badge/ONNX-Runtime%20Web-005ced)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Results

Both models were trained and evaluated on the same data (60,000 training / 10,000 test images).

| Model | Test accuracy | Test errors (of 10,000) | Parameters |
|---|---|---|---|
| MLP baseline (fully connected) | 98.42% | 158 | 235K |
| **CNN + data augmentation** | **99.23%** | **77** | 468K |

The CNN halves the error count of the MLP, because convolutions learn local shapes (strokes, loops, corners) instead of treating the image as a flat list of pixels.

<p align="center">
  <img src="assets/training_curves.png" width="90%"><br>
  <em>Training curves. The CNN's training accuracy sits below its validation accuracy because dropout and augmentation are only active during training.</em>
</p>

<p align="center">
  <img src="assets/confusion_matrix.png" width="55%">
</p>

### Error analysis

<p align="center">
  <img src="assets/misclassified.png" width="95%">
</p>

Most remaining errors are digits that are genuinely ambiguous even for a person (a 4-like 9, a 3-like 5) or written in an unusual style. Several are predicted with low confidence (~50%), which the demo surfaces by showing the top-3 predictions.

---

## How it works

**1. Model** (`src/train.py`)
- Two convolutional blocks (32 → 64 filters) with batch normalisation, max pooling and dropout, followed by a dense classifier.
- **Data augmentation** (random rotation, shift and zoom) during training, so the model copes with digits that are tilted or off-centre — exactly what happens when people draw in the browser.
- Early stopping and learning-rate reduction on plateau.

**2. Preprocessing for real drawings** (`src/preprocess.py`)

A digit drawn on a canvas looks very different from an MNIST image, so the demo converts it first:
1. Detect the ink (works for white, transparent or coloured backgrounds)
2. Crop to the strokes
3. Resize to fit a 20×20 box, keeping the aspect ratio
4. Place it in a 28×28 frame and centre it by centre of mass, as in MNIST

Tested on 400 MNIST test digits placed at random sizes and positions on a 320×320 canvas: **98.75%** accuracy after preprocessing.

**3. In-browser demo** (`web/`)
- The trained Keras model is exported to **ONNX** (`src/export_onnx.py`) and runs in the visitor's browser with **ONNX Runtime Web** — no server, instant predictions, and no data leaves the device.
- The preprocessing above is ported to JavaScript (`web/preprocess.js`). Verified in Node with ONNX Runtime Web on 300 simulated drawings: **99.0%** accuracy, matching the Python pipeline.
- Shows the prediction, the probability for every digit, and the 28×28 image the model actually receives.

A Python/Gradio version of the demo (`app.py`) is also included for running locally.

---

## Project structure

```
handwritten-digit-recognition/
├── web/                        # in-browser demo (HTML + JS + model.onnx)
├── app.py                      # Gradio demo for running locally
├── src/
│   ├── train.py                # training, evaluation, figures
│   ├── preprocess.py           # canvas drawing → MNIST-style input
│   └── export_onnx.py          # Keras → ONNX for the browser demo
├── models/mnist_cnn.keras      # trained CNN
├── assets/                     # figures and metrics.json
├── notebooks/train_colab.ipynb # run training in Google Colab
├── baseline/                   # original version of the project (see below)
└── requirements.txt
```

## Run it

```bash
git clone https://github.com/yazeed-ai/handwritten-digit-recognition.git
cd handwritten-digit-recognition
pip install -r requirements.txt

python app.py            # local Gradio demo using the included model
python src/train.py      # (optional) retrain from scratch, ~15 epochs

# browser demo: serve the web/ folder and open http://localhost:8000
python -m http.server 8000 --directory web
```

Or open `notebooks/train_colab.ipynb` in Google Colab to train on a free GPU.

---

## Project history

This started as my final project for the **Practical AI Training** program at CYSTECH (Sep 2026): a scikit-learn MLP and SVM on the small built-in `digits` dataset (8×8 images), reaching **96.11%** accuracy. That version is kept in [`baseline/`](baseline/).

I then extended it with the improvements listed in that presentation's "next steps": moving to full MNIST (28×28), replacing the MLP with a CNN, and building the interactive drawing demo, deployed so it runs in the browser.

| Version | Data | Model | Accuracy |
|---|---|---|---|
| v1 — training project | sklearn digits, 8×8, 1,797 images | MLP (scikit-learn) | 96.11% |
| v2 — this repository | MNIST, 28×28, 70,000 images | CNN (TensorFlow/Keras) | 99.23% |

> The two accuracies are on different datasets, so they are not a direct comparison; the fair comparison is the MLP vs CNN table above, which uses the same data.

## Author

**Yazeed Abdel-Hafez** — AI graduate, Al-Zaytoonah University of Jordan
[LinkedIn](https://www.linkedin.com/in/yazeed-ai) · [GitHub](https://github.com/yazeed-ai)
