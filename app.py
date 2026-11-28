"""
Live demo: draw a digit and the CNN recognises it.

Run locally:   python app.py
On Hugging Face Spaces this file is started automatically.
"""

from pathlib import Path

import gradio as gr
import numpy as np
from tensorflow import keras

from src.preprocess import preprocess

MODEL_PATH = Path(__file__).parent / "models" / "mnist_cnn.keras"
model = keras.models.load_model(MODEL_PATH)


def predict(drawing):
    if drawing is None:
        return None, None

    # Gradio's Sketchpad returns {"background", "layers", "composite"}.
    image = drawing["composite"] if isinstance(drawing, dict) else drawing
    if image is None:
        return None, None

    digit = preprocess(image)
    if digit is None:  # empty canvas
        return None, None

    probs = model.predict(digit[np.newaxis, ..., np.newaxis], verbose=0)[0]
    scores = {str(i): float(p) for i, p in enumerate(probs)}

    # Show the 28x28 image the model actually received, enlarged for viewing.
    model_view = (np.kron(digit, np.ones((8, 8))) * 255).astype(np.uint8)
    return scores, model_view


with gr.Blocks(title="Handwritten Digit Recognition") as demo:
    gr.Markdown(
        "# ✍️ Handwritten Digit Recognition\n"
        "Draw a single digit (0–9) and the CNN predicts it in real time. "
        "Trained on MNIST — 99.2% test accuracy."
    )
    with gr.Row():
        with gr.Column():
            canvas = gr.Sketchpad(
                label="Draw a digit here",
                type="numpy",
                canvas_size=(320, 320),
                brush=gr.Brush(default_size=18, colors=["#000000"], color_mode="fixed"),
            )
            gr.Markdown("Tip: draw large and centred; use the trash icon to clear.")
        with gr.Column():
            label = gr.Label(num_top_classes=3, label="Prediction")
            seen = gr.Image(label="What the model sees (28×28)", height=224)

    canvas.change(predict, inputs=canvas, outputs=[label, seen])

if __name__ == "__main__":
    demo.launch()
