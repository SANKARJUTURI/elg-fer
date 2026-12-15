import {decodeFaces, detectorSize} from "./face-detector.js";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.mjs";

const classes = ["Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise", "Neutral"];
const size = 128;
const mean = [0.485, 0.456, 0.406];
const deviation = [0.229, 0.224, 0.225];
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

let resources;

async function detect(detector, {rgba, width, height, originalWidth, originalHeight}) {
  const area = detectorSize * detectorSize;
  const bgr = new Float32Array(3 * area);
  for (let index = 0; index < width * height; index++) {
    const offset = Math.floor(index / width) * detectorSize + index % width;
    bgr[offset] = rgba[4 * index + 2];
    bgr[area + offset] = rgba[4 * index + 1];
    bgr[2 * area + offset] = rgba[4 * index];
  }
  const input = new ort.Tensor("float32", bgr, [1, 3, detectorSize, detectorSize]);
  const outputs = await detector.run({input});
  return decodeFaces(outputs, width, height, originalWidth, originalHeight);
}

async function loadPolicy() {
  const response = await fetch(new URL("./elg-fer.policy.json", import.meta.url));
  if (!response.ok) throw new Error("Could not load the expression confidence policy");
  return response.json();
}

async function classify(model, policy, {rgba}) {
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

export async function infer(request) {
  const [detector, model, policy] = await prepare();
  if (request.type === "detect") return detect(detector, request);
  if (request.type === "classify") return classify(model, policy, request);
}

if (typeof document === "undefined") {
  self.onmessage = async ({data}) => {
    try {
      self.postMessage({result: await infer(data)});
    } catch (error) {
      self.postMessage({error: String(error)});
    }
  };
}
