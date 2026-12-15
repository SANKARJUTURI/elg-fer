import {detectorSize} from "./face-detector.js";

const size = 128;
// Serialize requests because the GPU session cannot run overlapping predictions.
let worker;
let queue = Promise.resolve();
function request(data) {
  const job = queue.then(async () => {
    if (location.protocol === "file:") return infer(data); // Bundled offline edition
    if (worker === undefined) {
      try {
        worker = new Worker(new URL("./inference.js", import.meta.url), {type: "module"});
      } catch {
        worker = null;
      }
    }
    if (!worker) {
      await new Promise(resolve => setTimeout(resolve, 0));
      return (await import("./inference.js")).infer(data);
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
const capture = source.getContext("2d");
const crop = document.createElement("canvas");
crop.width = crop.height = size;
const cropContext = crop.getContext("2d", { willReadFrequently: true });


const detectorCanvas = document.createElement("canvas");
detectorCanvas.width = detectorCanvas.height = detectorSize;
const detectorContext = detectorCanvas.getContext("2d", { willReadFrequently: true });

async function findFaces() {
  const scale = detectorSize / Math.max(source.width, source.height);
  const width = Math.max(1, Math.round(source.width * scale));
  const height = Math.max(1, Math.round(source.height * scale));
  detectorContext.clearRect(0, 0, detectorSize, detectorSize);
  detectorContext.drawImage(source, 0, 0, width, height);
  const rgba = detectorContext.getImageData(0, 0, detectorSize, detectorSize).data;
  return request({type: "detect", rgba, width, height,
    originalWidth: source.width, originalHeight: source.height});
}

function classify({x, y, width, height}) {
  cropContext.drawImage(source, x, y, width, height, 0, 0, size, size);
  const rgba = cropContext.getImageData(0, 0, size, size).data;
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
    source.width = Math.max(1, Math.round(bitmap.width * scale));
    source.height = Math.max(1, Math.round(bitmap.height * scale));
    capture.drawImage(bitmap, 0, 0, source.width, source.height);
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
  const lines = count > 1 ? short.split(" · ") : [short];
  const pad = Math.ceil(font / 4);
  const w = Math.min(source.width, Math.ceil(Math.max(...lines.map(line => context.measureText(line).width))) + 2 * pad);
  const h = font * lines.length + 2 * pad;
  const left = Math.max(0, Math.min(x + (width - w) / 2, source.width - w));
  const top = y >= h ? y - h : Math.min(y + height, source.height - h);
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
  const faces = await findFaces();
  const total = faces.length;
  if (!active) {
    faces.sort((a, b) => a.x - b.x);
    faces.forEach(outline);
  }
  const results = [];
  function display(face, index) {
    annotate(face, results[index], total);
    const item = document.createElement("li");
    item.textContent = results[index];
    predictions.append(item);
  }
  for (const [index, face] of faces.entries()) {
    if (active && stream !== active) return;
    if (!active) status.textContent = `Analyzing face ${index + 1} of ${total}…`;
    results.push(await classify(face));
    if (!active) display(face, index);
  }
  if (active) {
    if (stream !== active) return;
    showSource();
    faces.forEach(outline);
    faces.forEach(display);
  }
  status.textContent = total ? `${total} ${total === 1 ? "face" : "faces"} detected.` : "No faces detected.";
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
if (!navigator.connection?.saveData) request({type: "prepare"}).catch(console.warn);
