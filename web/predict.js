import {decodeFaces, detectorSize} from "./face-detector.js";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.mjs";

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
const context = preview.getContext("2d");
const source = document.createElement("canvas");
const capture = source.getContext("2d");
const crop = document.createElement("canvas");
crop.width = crop.height = size;
const cropContext = crop.getContext("2d", { willReadFrequently: true });
let resources;

const detectorCanvas = document.createElement("canvas");
detectorCanvas.width = detectorCanvas.height = detectorSize;
const detectorContext = detectorCanvas.getContext("2d", { willReadFrequently: true });

async function findFaces(detector) {
  const scale = detectorSize / Math.max(source.width, source.height);
  const width = Math.max(1, Math.round(source.width * scale));
  const height = Math.max(1, Math.round(source.height * scale));
  detectorContext.clearRect(0, 0, detectorSize, detectorSize);
  detectorContext.drawImage(source, 0, 0, width, height);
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
  return decodeFaces(outputs, width, height, source.width, source.height);
}

async function loadPolicy() {
  const response = await fetch(new URL("./elg-fer.policy.json", import.meta.url));
  if (!response.ok) throw new Error("Could not load the expression confidence policy");
  return response.json();
}

async function classify(model, policy, {x, y, width, height}) {
  cropContext.drawImage(source, x, y, width, height, 0, 0, size, size);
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
    await pending;
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, 1600 / Math.max(bitmap.width, bitmap.height));
    source.width = Math.max(1, Math.round(bitmap.width * scale));
    source.height = Math.max(1, Math.round(bitmap.height * scale));
    capture.drawImage(bitmap, 0, 0, source.width, source.height);
    bitmap.close();
    status.textContent = "Analyzing photo…";
    await predict();
  } catch (error) {
    console.error(error);
    status.textContent = "Prediction failed. Try selecting the image again.";
  } finally {
    input.disabled = camera.disabled = false;
    input.value = "";
  }
});

async function modelBytes(url, version) {
  if (typeof url !== "string") return url; // Embedded offline build
  const response = await fetch(url + "?v=" + version, {cache: "force-cache"});
  if (!response.ok) throw new Error("Model download failed");
  return new Uint8Array(await response.arrayBuffer());
}

async function classifier(bytes) {
  const cpu = () => ort.InferenceSession.create(bytes, {executionProviders: ["wasm"]});
  if (!navigator.gpu || location.protocol === "file:") return cpu();
  try {
    const gpu = await ort.InferenceSession.create(bytes, {executionProviders: ["webgpu", "wasm"]});
    let fallback;
    return {
      async run(feeds) {
        if (!fallback) {
          try {
            return await gpu.run(feeds);
          } catch (error) {
            console.warn("Switching to CPU", error);
            fallback ??= cpu();
          }
        }
        return (await fallback).run(feeds);
      }
    };
  } catch {
    return cpu();
  }
}

function prepare() {
  resources ??= Promise.all([
    modelBytes(new URL("./face-detection-yunet.onnx", import.meta.url).href, "8f2383e4"),
    modelBytes(new URL("./elg-fer.onnx", import.meta.url).href, "372dbb9c"),
    loadPolicy(),
  ]).then(async ([detectorBytes, weights, policy]) => {
    // Both providers share the same runtime initialization.
    const detector = await ort.InferenceSession.create(detectorBytes, {executionProviders: ["wasm"]});
    return [detector, await classifier(weights), policy];
  }).catch(error => { resources = undefined; throw error; });
  return resources;
}

function annotate({x, y, width, height}, result) {
  const font = Math.max(15, Math.round(source.width / 25));
  context.strokeStyle = "#50e1af";
  context.lineWidth = Math.max(2, source.width / 240);
  context.strokeRect(x, y, width, height);
  context.font = "bold " + font + "px system-ui";
  const text = result.replace(" model score", "").replace("Expression uncertain", "Uncertain");
  const w = Math.min(source.width, Math.ceil(context.measureText(text).width) + 16);
  const h = font + 10;
  const left = Math.max(0, Math.min(x, source.width - w));
  const top = y >= h ? y - h : Math.min(y + height, source.height - h);
  context.fillStyle = "#102f2b";
  context.fillRect(left, top, w, h);
  context.fillStyle = "white";
  context.textBaseline = "middle";
  context.fillText(text, left + 8, top + h / 2, Math.max(1, w - 16));
}

async function predict(active) {
  const [detector, model, policy] = await prepare();
  const faces = await findFaces(detector);
  // WebGPU sessions allow only one inference at a time.
  const results = [];
  for (const face of faces) results.push(await classify(model, policy, face));
  if (active && stream !== active) return;
  if (preview.width !== source.width) preview.width = source.width;
  if (preview.height !== source.height) preview.height = source.height;
  context.drawImage(source, 0, 0);
  preview.hidden = false;
  status.textContent = faces.length ? `${faces.length} ${faces.length === 1 ? "face" : "faces"} detected.` : "No faces detected.";
  predictions.replaceChildren();
  faces.forEach((face, index) => {
    if (active) annotate(face, results[index]);
    const item = document.createElement("li");
    item.textContent = results[index];
    predictions.append(item);
  });
}

const camera = document.querySelector("#camera");
const flip = document.querySelector("#switch-camera");
const video = document.createElement("video");
video.muted = video.playsInline = true;
let stream;
let facing = "user";
let generation = 0;
let pending = Promise.resolve();

function stopCamera() {
  generation++;
  stream?.getTracks().forEach(track => track.stop());
  stream = video.srcObject = null;
  preview.hidden = flip.hidden = true;
  predictions.replaceChildren();
  camera.textContent = "Start webcam";
  camera.disabled = false;
  input.disabled = true;
  pending.finally(() => { if (!stream && !camera.disabled) input.disabled = false; });
  status.textContent = "Webcam stopped.";
}

async function frame(active) {
  if (stream !== active) return;
  try {
    const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
    const width = Math.round(video.videoWidth * scale);
    const height = Math.round(video.videoHeight * scale);
    if (source.width !== width) source.width = width;
    if (source.height !== height) source.height = height;
    capture.drawImage(video, 0, 0, width, height);
    await predict(active);
    if (stream !== active) return;
    const next = () => {
      if (stream === active) pending = frame(active);
    };
    if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(next);
    else requestAnimationFrame(next);
  } catch (error) {
    if (stream !== active) return;
    console.error(error);
    stopCamera();
    status.textContent = "Webcam prediction failed. Try opening a photo.";
  }
}

async function startCamera(mode, switching = false) {
  stopCamera();
  const id = generation;
  input.disabled = camera.disabled = true;
  status.textContent = switching ? "Switching camera…" : "Waiting for camera permission…";
  try {
    await pending;
    if (generation !== id) return;
    const active = await navigator.mediaDevices.getUserMedia({
      video: {width: {ideal: 640}, height: {ideal: 480},
              facingMode: switching ? {exact: mode} : {ideal: mode}},
      audio: false
    });
    if (generation !== id) return active.getTracks().forEach(track => track.stop());
    stream = active;
    const track = active.getVideoTracks()[0];
    facing = track.getSettings().facingMode || mode;
    track.onended = () => { if (stream === active) stopCamera(); };
    video.srcObject = active;
    await video.play();
    if (generation !== id) return;
    camera.textContent = "Stop webcam";
    camera.disabled = false;
    status.textContent = "Preparing predictions…";
    flip.hidden = !track.getSettings().facingMode;
    navigator.mediaDevices.enumerateDevices().then(devices => {
      if (stream === active && devices.filter(d => d.kind === "videoinput").length > 1)
        flip.hidden = false;
    }).catch(() => {});
    pending = frame(active);
  } catch (error) {
    if (generation !== id) return;
    if (switching) {
      await startCamera(facing);
      if (stream) flip.hidden = true;
      return;
    }
    stopCamera();
    status.textContent = "Camera unavailable. Check browser permissions or choose a photo.";
  }
}

camera.onclick = () => stream ? stopCamera() : startCamera(facing);
flip.onclick = () => startCamera(facing === "user" ? "environment" : "user", true);
window.addEventListener("pagehide", stopCamera);
if (!navigator.connection?.saveData) prepare().catch(console.warn);
