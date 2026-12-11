import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.mjs";

const classes = ["Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise", "Neutral"];
const size = 128;
const mean = [0.485, 0.456, 0.406];
const deviation = [0.229, 0.224, 0.225];
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

const input = document.querySelector("#image");
const status = document.querySelector("#status");
const preview = document.querySelector("#preview");
const predictions = document.querySelector("#predictions");
const context = preview.getContext("2d", { willReadFrequently: true });
const crop = document.createElement("canvas");
crop.width = crop.height = size;
const cropContext = crop.getContext("2d", { willReadFrequently: true });
let resources;

async function loadDetector() {
  await new Promise((resolve, reject) => {
    if (globalThis.cv) {
      resolve();
      return;
    }
    const script = document.createElement("script");
    script.src = "https://docs.opencv.org/4.10.0/opencv.js";
    script.onload = resolve;
    script.onerror = () => { script.remove(); reject(new Error("Could not load OpenCV")); };
    document.head.append(script);
  });
  let cv = globalThis.cv;
  if (!cv.Mat && typeof cv.then === "function") {
    await new Promise((resolve, reject) => {
      cv.then(runtime => { cv = runtime ?? cv; resolve(); }, reject);
    });
  } else if (!cv.Mat) {
    await new Promise(resolve => { cv.onRuntimeInitialized = resolve; });
  }
  const response = await fetch(new URL("./frontal-face.xml", import.meta.url));
  if (!response.ok) throw new Error("Could not load the face detector");
  const data = new Uint8Array(await response.arrayBuffer());
  if (cv.FS) {
    cv.FS.writeFile("/frontal-face.xml", data);
  } else {
    cv.FS_createDataFile("/", "frontal-face.xml", data, true, false, false);
  }
  const detector = new cv.CascadeClassifier();
  if (!detector.load("/frontal-face.xml")) {
    detector.delete();
    throw new Error("Could not initialize the face detector");
  }
  return {cv, detector};
}

function findFaces({cv, detector}) {
  const source = cv.imread(preview);
  const gray = new cv.Mat();
  const faces = new cv.RectVector();
  try {
    cv.cvtColor(source, gray, cv.COLOR_RGBA2GRAY);
    detector.detectMultiScale(gray, faces, 1.1, 5, 0, new cv.Size(30, 30));
    return Array.from({length: faces.size()}, (_, index) => faces.get(index));
  } finally {
    faces.delete();
    gray.delete();
    source.delete();
  }
}

async function classify(model, {x, y, width, height}) {
  cropContext.drawImage(preview, x, y, width, height, 0, 0, size, size);
  const rgba = cropContext.getImageData(0, 0, size, size).data;
  const area = size * size;
  const values = new Float32Array(3 * area);
  for (let channel = 0; channel < 3; channel++) {
    for (let pixel = 0; pixel < area; pixel++) {
      values[channel * area + pixel] = (rgba[4 * pixel + channel] / 255 - mean[channel]) / deviation[channel];
    }
  }
  const {logits} = await model.run({image: new ort.Tensor("float32", values, [1, 3, size, size])});
  const peak = Math.max(...logits.data);
  const score = 1 / logits.data.reduce((sum, value) => sum + Math.exp(value - peak), 0);
  return `${classes[logits.data.indexOf(peak)]} · ${(100 * score).toFixed(1)}% model score`;
}

input.addEventListener("change", async () => {
  const file = input.files[0];
  if (!file) return;
  input.disabled = true;
  preview.hidden = true;
  predictions.replaceChildren();
  try {
    status.textContent = "Opening image…";
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, 1600 / Math.max(bitmap.width, bitmap.height));
    preview.width = Math.max(1, Math.round(bitmap.width * scale));
    preview.height = Math.max(1, Math.round(bitmap.height * scale));
    context.drawImage(bitmap, 0, 0, preview.width, preview.height);
    bitmap.close();
    preview.hidden = false;
    status.textContent = "Loading model and checking for faces…";
    resources ??= Promise.all([
      loadDetector(),
      ort.InferenceSession.create(new URL("./elg-fer.onnx", import.meta.url).href, {executionProviders: ["wasm"]}),
    ]).catch(error => { resources = undefined; throw error; });
    const [detector, model] = await resources;
    const faces = findFaces(detector);
    const results = await Promise.all(faces.map(face => classify(model, face)));
    status.textContent = faces.length ? `${faces.length} ${faces.length === 1 ? "face" : "faces"} detected.` : "No front-facing faces detected.";
    faces.forEach(({x, y, width, height}, index) => {
      context.strokeStyle = "#50e1af";
      context.lineWidth = Math.max(2, preview.width / 300);
      context.strokeRect(x, y, width, height);
      const item = document.createElement("li");
      item.textContent = results[index];
      predictions.append(item);
    });
  } catch (error) {
    console.error(error);
    status.textContent = preview.hidden ? "Could not open this image. Try another file." : "Prediction failed. Try selecting the image again.";
  } finally {
    input.disabled = false;
    input.value = "";
  }
});
