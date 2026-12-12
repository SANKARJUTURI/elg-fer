import {decodeFaces, detectorSize} from "./face-detector.js";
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

const detectorCanvas = document.createElement("canvas");
detectorCanvas.width = detectorCanvas.height = detectorSize;
const detectorContext = detectorCanvas.getContext("2d", { willReadFrequently: true });

async function findFaces(detector) {
  const scale = detectorSize / Math.max(preview.width, preview.height);
  const width = Math.max(1, Math.round(preview.width * scale));
  const height = Math.max(1, Math.round(preview.height * scale));
  detectorContext.clearRect(0, 0, detectorSize, detectorSize);
  detectorContext.drawImage(preview, 0, 0, width, height);
  const rgba = detectorContext.getImageData(0, 0, detectorSize, detectorSize).data;
  const area = detectorSize * detectorSize;
  const bgr = new Float32Array(3 * area);
  for (let index = 0; index < area; index++) {
    bgr[index] = rgba[4 * index + 2];
    bgr[area + index] = rgba[4 * index + 1];
    bgr[2 * area + index] = rgba[4 * index];
  }
  const input = new ort.Tensor("float32", bgr, [1, 3, detectorSize, detectorSize]);
  const outputs = await detector.run({input});
  return decodeFaces(outputs, width, height, preview.width, preview.height);
}

async function loadPolicy() {
  const response = await fetch(new URL("./elg-fer.policy.json", import.meta.url));
  if (!response.ok) throw new Error("Could not load the expression confidence policy");
  return response.json();
}

async function classify(model, policy, {x, y, width, height}) {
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
  const score = 1 / logits.data.reduce((sum, value) => sum + Math.exp((value - peak) / policy.temperature), 0);
  if (!(score >= policy.threshold)) return "Expression uncertain";
  return `${classes[logits.data.indexOf(peak)]} · ${(100 * score).toFixed(1)}% model score`;
}

input.addEventListener("change", async () => {
  const file = input.files[0];
  if (!file) return;
  input.disabled = camera.disabled = true;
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
    await predict();
  } catch (error) {
    console.error(error);
    status.textContent = preview.hidden ? "Could not open this image. Try another file." : "Prediction failed. Try selecting the image again.";
  } finally {
    input.disabled = camera.disabled = false;
    input.value = "";
  }
});

async function predict() {
    if (!resources) status.textContent = "Loading models…";
    resources ??= Promise.all([
      ort.InferenceSession.create(new URL("./face-detection-yunet.onnx", import.meta.url).href, {executionProviders: ["wasm"]}),
      ort.InferenceSession.create(new URL("./elg-fer.onnx", import.meta.url).href, {executionProviders: ["wasm"]}),
      loadPolicy(),
    ]).catch(error => { resources = undefined; throw error; });
    const [detector, model, policy] = await resources;
    const faces = await findFaces(detector);
    const results = await Promise.all(faces.map(face => classify(model, policy, face)));
    status.textContent = faces.length ? `${faces.length} ${faces.length === 1 ? "face" : "faces"} detected.` : "No faces detected.";
    faces.forEach(({x, y, width, height}, index) => {
      context.strokeStyle = "#50e1af";
      context.lineWidth = Math.max(2, preview.width / 300);
      context.strokeRect(x, y, width, height);
      const item = document.createElement("li");
      item.textContent = results[index];
      predictions.append(item);
    });
}

const camera = document.querySelector("#camera");
const video = document.createElement("video");
video.muted = video.playsInline = true;
let stream;
let busy = false;

function stopCamera() {
  stream?.getTracks().forEach(track => track.stop());
  stream = video.srcObject = null;
  preview.hidden = true;
  predictions.replaceChildren();
  camera.textContent = "Start webcam";
  input.disabled = camera.disabled = busy;
  status.textContent = "Webcam stopped.";
}

async function frame() {
  if (!stream) return;
  busy = true;
  try {
    const scale = Math.min(1, 800 / video.videoWidth);
    preview.width = Math.round(video.videoWidth * scale);
    preview.height = Math.round(video.videoHeight * scale);
    context.drawImage(video, 0, 0, preview.width, preview.height);
    preview.hidden = false;
    predictions.replaceChildren();
    await predict();
    if (stream) setTimeout(frame, 100);
    else stopCamera();
  } catch (error) {
    console.error(error);
    stopCamera();
    status.textContent = "Webcam prediction failed. Try opening a photo.";
  } finally {
    busy = false;
    if (!stream) input.disabled = camera.disabled = false;
  }
}

camera.onclick = async () => {
  if (stream) return stopCamera();
  input.disabled = camera.disabled = true;
  status.textContent = "Waiting for camera permission…";
  try {
    stream = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
    stream.getVideoTracks()[0].onended = stopCamera;
    video.srcObject = stream;
    await video.play();
    camera.textContent = "Stop webcam";
    camera.disabled = false;
    frame();
  } catch (error) {
    stopCamera();
    status.textContent = "Camera unavailable. Check browser permissions or choose a photo.";
  }
};
window.addEventListener("pagehide", stopCamera);
