"""
Turn a free-hand drawing into an MNIST-style 28x28 image.

MNIST digits are white on black, about 20x20 pixels inside a 28x28 frame,
and centred by their centre of mass. A digit drawn in the browser is
usually dark on a light (or transparent) canvas, any size, anywhere on the
canvas. Without the steps below the model sees something very different
from what it was trained on, and accuracy drops sharply.
"""

import numpy as np
from PIL import Image
from scipy import ndimage

INK_THRESHOLD = 30  # pixel value (0-255) above which a pixel counts as ink


def to_ink(image: np.ndarray) -> np.ndarray:
    """Return a 2-D uint8 array where ink is bright and background is 0."""
    image = np.asarray(image)

    if image.ndim == 3 and image.shape[2] == 4:
        alpha = image[..., 3]
        if alpha.min() < 255:  # transparent background: alpha marks the strokes
            return alpha.astype(np.uint8)
        image = image[..., :3]

    if image.ndim == 3:
        gray = np.asarray(Image.fromarray(image.astype(np.uint8)).convert("L"))
    else:
        gray = image.astype(np.uint8)

    # Dark ink on a light background -> invert so ink becomes bright.
    if gray.mean() > 127:
        gray = 255 - gray
    return gray


def preprocess(image: np.ndarray) -> np.ndarray | None:
    """
    Convert a drawing to a (28, 28) float32 array in [0, 1].
    Returns None if the canvas is empty.
    """
    ink = to_ink(image)
    mask = ink > INK_THRESHOLD
    if not mask.any():
        return None

    # 1) Crop to the bounding box of the strokes.
    rows, cols = np.where(mask)
    ink = ink[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]

    # 2) Resize so the longer side is 20 px, keeping the aspect ratio.
    h, w = ink.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    ink = np.asarray(
        Image.fromarray(ink).resize((new_w, new_h), Image.Resampling.LANCZOS)
    )

    # 3) Paste into the middle of a 28x28 black canvas.
    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = ink

    # 4) Shift so the centre of mass sits at the image centre, like MNIST.
    cy, cx = ndimage.center_of_mass(canvas)
    canvas = ndimage.shift(canvas, (14 - cy, 14 - cx), mode="constant")

    canvas = np.clip(canvas, 0, 255) / 255.0
    return canvas.astype(np.float32)
