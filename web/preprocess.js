/*
 * Turn a free-hand drawing into an MNIST-style 28x28 input.
 * JavaScript port of src/preprocess.py, used by the browser demo.
 *
 * Steps (same as the Python version):
 *   1. ink map: ink is bright, background is 0
 *   2. crop to the bounding box of the strokes
 *   3. resize so the longer side is 20 px, keeping the aspect ratio
 *   4. paste into the centre of a 28x28 frame
 *   5. shift so the centre of mass is at the image centre
 *
 * Works in the browser (global `preprocessDrawing`) and in Node (for tests).
 */
(function (root) {
  const INK_THRESHOLD = 30;

  // RGBA pixels (e.g. canvas ImageData.data) -> ink values 0..255.
  // Uses alpha when the background is transparent, otherwise inverted grey.
  function toInk(rgba, width, height) {
    const n = width * height;
    const ink = new Float32Array(n);
    let transparent = false;
    for (let i = 0; i < n; i++) if (rgba[i * 4 + 3] < 255) { transparent = true; break; }

    let sum = 0;
    for (let i = 0; i < n; i++) {
      const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2], a = rgba[i * 4 + 3];
      ink[i] = transparent ? a : 0.299 * r + 0.587 * g + 0.114 * b;
      sum += ink[i];
    }
    // Dark ink on a light background -> invert.
    if (!transparent && sum / n > 127) for (let i = 0; i < n; i++) ink[i] = 255 - ink[i];
    return ink;
  }

  // Area-average resize (good quality when shrinking a large drawing).
  function resize(src, sw, sh, dw, dh) {
    const out = new Float32Array(dw * dh);
    const sx = sw / dw, sy = sh / dh;
    for (let y = 0; y < dh; y++) {
      const y0 = y * sy, y1 = (y + 1) * sy;
      for (let x = 0; x < dw; x++) {
        const x0 = x * sx, x1 = (x + 1) * sx;
        let acc = 0, area = 0;
        for (let yy = Math.floor(y0); yy < Math.min(Math.ceil(y1), sh); yy++) {
          const wy = Math.min(y1, yy + 1) - Math.max(y0, yy);
          for (let xx = Math.floor(x0); xx < Math.min(Math.ceil(x1), sw); xx++) {
            const w = wy * (Math.min(x1, xx + 1) - Math.max(x0, xx));
            acc += src[yy * sw + xx] * w;
            area += w;
          }
        }
        out[y * dw + x] = area > 0 ? acc / area : 0;
      }
    }
    return out;
  }

  // Shift a 28x28 image by (dy, dx) with bilinear interpolation.
  function shift(img, dy, dx) {
    const out = new Float32Array(28 * 28);
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const sy = y - dy, sx = x - dx;
        const y0 = Math.floor(sy), x0 = Math.floor(sx);
        const fy = sy - y0, fx = sx - x0;
        let v = 0;
        for (const [yy, wy] of [[y0, 1 - fy], [y0 + 1, fy]]) {
          for (const [xx, wx] of [[x0, 1 - fx], [x0 + 1, fx]]) {
            if (yy >= 0 && yy < 28 && xx >= 0 && xx < 28) v += img[yy * 28 + xx] * wy * wx;
          }
        }
        out[y * 28 + x] = v;
      }
    }
    return out;
  }

  // Returns Float32Array(784) with values in [0, 1], or null for an empty canvas.
  function preprocessDrawing(rgba, width, height) {
    const ink = toInk(rgba, width, height);

    let top = height, bottom = -1, left = width, right = -1;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (ink[y * width + x] > INK_THRESHOLD) {
          if (y < top) top = y;
          if (y > bottom) bottom = y;
          if (x < left) left = x;
          if (x > right) right = x;
        }
      }
    }
    if (bottom < 0) return null;

    const cw = right - left + 1, ch = bottom - top + 1;
    const crop = new Float32Array(cw * ch);
    for (let y = 0; y < ch; y++)
      for (let x = 0; x < cw; x++) crop[y * cw + x] = ink[(top + y) * width + left + x];

    const scale = 20 / Math.max(cw, ch);
    const nw = Math.max(1, Math.round(cw * scale)), nh = Math.max(1, Math.round(ch * scale));
    const small = resize(crop, cw, ch, nw, nh);

    let canvas = new Float32Array(28 * 28);
    const oy = Math.floor((28 - nh) / 2), ox = Math.floor((28 - nw) / 2);
    for (let y = 0; y < nh; y++)
      for (let x = 0; x < nw; x++) canvas[(oy + y) * 28 + ox + x] = small[y * nw + x];

    let mass = 0, my = 0, mx = 0;
    for (let y = 0; y < 28; y++)
      for (let x = 0; x < 28; x++) {
        const v = canvas[y * 28 + x];
        mass += v; my += v * y; mx += v * x;
      }
    canvas = shift(canvas, 14 - my / mass, 14 - mx / mass);

    for (let i = 0; i < 784; i++) canvas[i] = Math.min(255, Math.max(0, canvas[i])) / 255;
    return canvas;
  }

  if (typeof module !== "undefined" && module.exports) module.exports = { preprocessDrawing };
  else root.preprocessDrawing = preprocessDrawing;
})(this);
