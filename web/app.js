// Browser demo: draw on a canvas, run the CNN (ONNX) locally, show the prediction.

const pad = document.getElementById("pad");
const ctx = pad.getContext("2d", { willReadFrequently: true });
const seen = document.getElementById("seen").getContext("2d");
const digitEl = document.getElementById("digit");
const confEl = document.getElementById("confidence");
const barsEl = document.getElementById("bars");
const statusEl = document.getElementById("status");

let session = null;
let drawing = false;
let last = null;
let pending = false;

// ---- canvas setup -------------------------------------------------------
function clearPad() {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, pad.width, pad.height);
  seen.fillStyle = "#000";
  seen.fillRect(0, 0, 28, 28);
  digitEl.textContent = "–";
  confEl.textContent = "Waiting for a drawing…";
  renderBars(null);
}

ctx.lineWidth = 18;
ctx.lineCap = "round";
ctx.lineJoin = "round";
ctx.strokeStyle = "#000000";

function point(e) {
  const r = pad.getBoundingClientRect();
  return { x: ((e.clientX - r.left) / r.width) * pad.width, y: ((e.clientY - r.top) / r.height) * pad.height };
}

pad.addEventListener("pointerdown", (e) => {
  drawing = true;
  pad.setPointerCapture(e.pointerId);
  last = point(e);
  ctx.beginPath();
  ctx.arc(last.x, last.y, ctx.lineWidth / 2, 0, Math.PI * 2);
  ctx.fillStyle = "#000";
  ctx.fill();
  schedulePredict();
});

pad.addEventListener("pointermove", (e) => {
  if (!drawing) return;
  const p = point(e);
  ctx.beginPath();
  ctx.moveTo(last.x, last.y);
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
  last = p;
  schedulePredict();
});

["pointerup", "pointercancel", "pointerleave"].forEach((t) =>
  pad.addEventListener(t, () => { if (drawing) { drawing = false; schedulePredict(); } })
);

document.getElementById("clear").addEventListener("click", clearPad);

// ---- prediction ---------------------------------------------------------
function schedulePredict() {
  if (pending || !session) return;
  pending = true;
  requestAnimationFrame(async () => {
    try { await predict(); } finally { pending = false; }
  });
}

async function predict() {
  const { data } = ctx.getImageData(0, 0, pad.width, pad.height);
  const input = preprocessDrawing(data, pad.width, pad.height);
  if (!input) return;

  showModelView(input);
  const tensor = new ort.Tensor("float32", input, [1, 28, 28, 1]);
  const output = await session.run({ [session.inputNames[0]]: tensor });
  const probs = Array.from(output[session.outputNames[0]].data);

  const best = probs.indexOf(Math.max(...probs));
  digitEl.textContent = best;
  confEl.textContent = `${(probs[best] * 100).toFixed(1)}% confident`;
  renderBars(probs);
}

function showModelView(input) {
  const img = seen.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = Math.round(input[i] * 255);
    img.data.set([v, v, v, 255], i * 4);
  }
  seen.putImageData(img, 0, 0);
}

function renderBars(probs) {
  const best = probs ? probs.indexOf(Math.max(...probs)) : -1;
  barsEl.innerHTML = "";
  for (let d = 0; d < 10; d++) {
    const p = probs ? probs[d] : 0;
    const li = document.createElement("li");
    if (d === best) li.className = "top";
    li.innerHTML =
      `<span>${d}</span><div class="bar"><span style="width:${(p * 100).toFixed(1)}%"></span></div>` +
      `<span class="pct">${(p * 100).toFixed(1)}%</span>`;
    barsEl.appendChild(li);
  }
}

// ---- load model ---------------------------------------------------------
async function init() {
  clearPad();
  try {
    session = await ort.InferenceSession.create("model.onnx", { executionProviders: ["wasm"] });
    statusEl.textContent = "Model loaded — start drawing.";
  } catch (err) {
    console.error(err);
    statusEl.textContent = "Could not load the model. Please refresh the page.";
  }
}

init();
