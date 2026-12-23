"""CPU inference using the same fixed-batch model as the web client."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parents[1] / "web"


class PortableModel:
    classes = ("anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral")

    def __init__(self, threads):
        cv2.setNumThreads(threads)
        self.net = cv2.dnn.readNetFromONNX(str(ASSETS / "elg-fer.onnx"))
        self.inference_policy = json.loads((ASSETS / "elg-fer.policy.json").read_text())

    def predict(self, images):
        for image in images:
            image = image.resize((128, 128), Image.Resampling.BILINEAR)
            rgb = np.asarray(image, dtype=np.float32) / 255
            rgb -= (0.485, 0.456, 0.406)
            rgb /= (0.229, 0.224, 0.225)
            self.net.setInput(rgb.transpose(2, 0, 1)[None])
            logits = self.net.forward()[0]
            label = int(logits.argmax())
            weights = np.exp((logits - logits[label]) / self.inference_policy["temperature"])
            yield 1 / weights.sum(), label
