"""
Export the trained CNN to ONNX for the in-browser demo (web/).

The augmentation layers are only used during training and are not supported
by the ONNX converter, so an inference copy of the model is built without
them. It shares the same trained weights.

Usage:
  pip install onnx tf2onnx onnxruntime
  python src/export_onnx.py
"""

from pathlib import Path

import numpy as np
from tensorflow import keras

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "models" / "mnist_cnn.keras"
DST = ROOT / "web" / "model.onnx"


def main():
    model = keras.models.load_model(SRC)
    inference = keras.Sequential(
        [keras.Input((28, 28, 1))] + [l for l in model.layers if l.name != "augmentation"],
        name="cnn_inference",
    )
    inference(np.zeros((1, 28, 28, 1), "float32"))  # build the graph
    inference.export(str(DST), format="onnx")

    # Sanity check: ONNX output must match Keras.
    import onnxruntime as ort

    x = np.random.rand(8, 28, 28, 1).astype("float32")
    session = ort.InferenceSession(str(DST))
    onnx_out = session.run(None, {session.get_inputs()[0].name: x})[0]
    diff = np.abs(onnx_out - model.predict(x, verbose=0)).max()
    print(f"Saved {DST} | max difference vs Keras: {diff:.2e}")


if __name__ == "__main__":
    main()
