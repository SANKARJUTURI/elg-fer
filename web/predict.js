import {resizeRGB} from "./resize.js";
import {detectorSize, overlap} from "./face-detector.js?v=2";

const size = 128;
// Serialize requests because the GPU session cannot run overlapping predictions.
let worker;
let queue = Promise.resolve();
function request(data) {
  const job = queue.then(async () => {
    if (location.protocol === "file:") return infer(data); // Bundled offline edition
    if (worker === undefined) {
      try {
        worker = new Worker(new URL("./inference.js?v=4", import.meta.url), {type: "module"});
      } catch {
        worker = null;
      }
    }
    if (!worker) {
      await new Promise(resolve => setTimeout(resolve, 0));
      return (await import("./inference.js?v=4")).infer(data);
    }
    return new Promise((resolve, reject) => {
      worker.onmessage = ({data: reply}) => {
        if (reply.error) reject(new Error(reply.error));
        else resolve(reply.result);
      };
      worker.onerror = event => {
        worker?.terminate();
        worker = null;
        reject(new Error(event.message || "Worker failed"));
      };
      worker.postMessage(data, data.rgba ? [data.rgba.buffer] : []);
    });
  });
  queue = job.catch(() => {});
  return job;
}

const input = document.querySelector("#image");
const status = document.querySelector("#status");
const preview = document.querySelector("#preview");
const predictions = document.querySelector("#predictions");
const context = preview.getContext("2d");
const source = document.createElement("canvas");
const capture = source.getContext("2d", {willReadFrequently: true});

function captureRGB(image, width, height) {
  const w = image.videoWidth || image.width;
  const h = image.videoHeight || image.height;
  if (source.width !== w) source.width = w;
  if (source.height !== h) source.height = h;
  capture.save();
  if (image === video && facing !== "environment") {
    capture.translate(w, 0);
    capture.scale(-1, 1);
  }
  capture.drawImage(image, 0, 0);
  capture.restore();
  if (w !== width || h !== height) {
    const data = resizeRGB(capture.getImageData(0, 0, w, h), width, height);
    source.width = width;
    source.height = height;
    capture.putImageData(new ImageData(data, width, height), 0, 0);
  }
}

async function findFaces(sx = 0, sy = 0, sw = source.width, sh = source.height) {
  const scale = detectorSize / Math.max(sw, sh);
  const width = Math.max(1, Math.round(sw * scale));
  const height = Math.max(1, Math.round(sh * scale));
  const rgba = resizeRGB(capture.getImageData(sx, sy, sw, sh), width, height);
  return request({type: "detect", rgba, width, height,
    originalWidth: sw, originalHeight: sh});
}

// Retry distant faces at a larger scale if the full photo yielded no boxes.
async function scanPhoto() {
  const faces = await findFaces();
  if (faces.length || Math.max(source.width, source.height) <= detectorSize) return faces;
  const w = Math.ceil(source.width * 0.62);
  const h = Math.ceil(source.height * 0.62);
  for (const x of [0, source.width - w]) {
    for (const y of [0, source.height - h]) {
      for (const face of await findFaces(x, y, w, h)) {
        face.x += x;
        face.y += y;
        if (faces.every(other => overlap(face, other) <= 0.30)) faces.push(face);
      }
    }
  }
  return faces;
}

function classifyFace({x, y, width, height}) {
  const rgba = resizeRGB(capture.getImageData(x, y, width, height), size, size);
  return request({type: "classify", rgba});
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
    const longest = Math.max(bitmap.width, bitmap.height);
    const scale = Math.min(1600 / longest, Math.max(1, 480 / longest));
    captureRGB(bitmap, Math.max(1, Math.round(bitmap.width * scale)),
      Math.max(1, Math.round(bitmap.height * scale)));
    bitmap.close();
    status.textContent = "Analyzing photo…";
    showSource();
    await predict();
  } catch (error) {
    console.error(error);
    status.textContent = "Prediction failed. Try selecting the image again.";
  } finally {
    input.disabled = camera.disabled = false;
    input.value = "";
  }
});

function showSource() {
  if (preview.width !== source.width) preview.width = source.width;
  if (preview.height !== source.height) preview.height = source.height;
  context.drawImage(source, 0, 0);
  preview.hidden = false;
  predictions.replaceChildren();
}

function outline({x, y, width, height}) {
  context.strokeStyle = "#50e1af";
  context.lineWidth = Math.max(2, source.width / 320);
  context.strokeRect(x, y, width, height);
}

function annotate({x, y, width, height}, result, count) {
  const font = Math.max(10, Math.round(Math.min(source.width / 25, width / 6)));
  context.font = "bold " + font + "px system-ui";
  const short = result.replace(" model score", "").replace("Expression uncertain", "Uncertain");
  const lines = count > 1 || width < source.width * 0.45 ? short.split(" · ") : [short];
  const pad = Math.ceil(font / 4);
  const w = Math.min(width, Math.ceil(Math.max(...lines.map(line => context.measureText(line).width))) + 2 * pad);
  const h = font * lines.length + 2 * pad;
  const left = Math.max(0, Math.min(x + (width - w) / 2, source.width - w));
  // Keep captions within their own row even when faces are tightly packed.
  const top = Math.max(y, y + height - h);
  context.fillStyle = "#102f2b";
  context.fillRect(left, top, w, h);
  context.fillStyle = "white";
  context.textBaseline = "middle";
  context.textAlign = "center";
  lines.forEach((line, i) => {
    context.fillText(line, left + w / 2, top + pad + font * (i + 0.5), Math.max(1, w - 2 * pad));
  });
}

async function predict(active) {
  const faces = active ? await findFaces() : await scanPhoto();
  const total = faces.length;
  if (!active) faces.sort((a, b) => a.x - b.x);
  const results = [];
  function display(result, index) {
    annotate(faces[index], result, total);
    const item = document.createElement("li");
    item.textContent = result;
    predictions.append(item);
  }
  if (!active) faces.forEach(outline);
  for (const [index, face] of faces.entries()) {
    if (active && stream !== active) return;
    if (!active) status.textContent = `Analyzing face ${index + 1} of ${total}…`;
    results.push(await classifyFace(face));
    if (!active && results.length < total) display(results[index], index);
  }
  if (active && stream !== active) return;
  showSource();
  faces.forEach(outline);
  results.forEach(display);
  status.textContent = total ? `${total} ${total === 1 ? "face" : "faces"} detected.` : "No faces detected.";
}

const camera = document.querySelector("#camera");
const flip = document.querySelector("#switch-camera");
const video = document.createElement("video");
video.muted = video.playsInline = true;
let stream;
let starting = false;
let facing = "user";
let generation = 0;
let pending = Promise.resolve();

const panel = preview.closest("section");
const fullscreen = document.querySelector("#fullscreen");

function setExpanded(active) {
  panel.classList.toggle("expanded", active);
  fullscreen.textContent = active ? "Exit full screen" : "Full screen";
  if (!active && document.fullscreenElement === panel) {
    document.exitFullscreen().catch(() => {});
  }
}

fullscreen.onclick = async () => {
  const expand = !panel.classList.contains("expanded");
  setExpanded(expand);
  if (expand && document.fullscreenEnabled) {
    try {
      await panel.requestFullscreen();
      if (!panel.classList.contains("expanded")) setExpanded(false);
    } catch {
      // The fixed panel still fills the viewport on restricted browsers.
    }
  }
};
document.addEventListener("fullscreenchange", () => {
  if (!document.fullscreenElement) setExpanded(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape") setExpanded(false);
});

function stopCamera(keepExpanded = false) {
  if (!keepExpanded) setExpanded(false);
  fullscreen.hidden = !keepExpanded;
  panel.classList.remove("live");
  starting = false;
  generation++;
  stream?.getTracks().forEach(track => track.stop());
  stream = video.srcObject = null;
  preview.hidden = flip.hidden = true;
  predictions.replaceChildren();
  camera.textContent = "Start webcam";
  camera.disabled = false;
  input.disabled = true;
  pending.finally(() => { if (!starting && !stream && !camera.disabled) input.disabled = false; });
  status.textContent = "Webcam stopped.";
}

async function frame(active) {
  if (stream !== active) return;
  try {
    const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
    const width = Math.round(video.videoWidth * scale);
    const height = Math.round(video.videoHeight * scale);
    captureRGB(video, width, height);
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
  stopCamera(switching && panel.classList.contains("expanded"));
  const id = generation;
  starting = true;
  input.disabled = true;
  camera.textContent = "Cancel webcam";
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
    facing = track.getSettings().facingMode || (/back|rear|environment/i.test(track.label) ? "environment" : mode);
    track.onended = () => { if (stream === active) stopCamera(); };
    video.srcObject = active;
    await video.play();
    if (generation !== id) return;
    starting = false;
    panel.classList.add("live");
    fullscreen.hidden = false;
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

camera.onclick = () => starting || stream ? stopCamera() : startCamera(facing);
flip.onclick = () => startCamera(facing === "user" ? "environment" : "user", true);
window.addEventListener("pagehide", () => stopCamera());
if (!navigator.connection?.saveData) request({type: "prepare"}).catch(console.warn);
