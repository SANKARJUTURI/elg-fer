import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def rounded(value):
    return math.floor(float(value) + 0.5)


def intersection_over_union(a, b):
    x, y, w, h = a
    u, v, r, s = b
    area = max(0, min(x+w, u+r) - max(x, u)) * max(0, min(y+h, v+s) - max(y, v))
    return area / (w*h + r*s - area)


class FaceDetector:
    size = 640

    def __init__(self):
        model = Path(__file__).resolve().parents[1] / "web" / "face-detection-yunet.onnx"
        self.detector = cv2.FaceDetectorYN.create(
            str(model), "", (self.size, self.size), 0.80, 0.30
        )

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = self.size / max(width, height)
        scaled_width = max(1, rounded(width * scale))
        scaled_height = max(1, rounded(height * scale))
        image = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        resized = np.asarray(Image.fromarray(frame).resize(
            (scaled_width, scaled_height), Image.Resampling.BILINEAR
        ))
        image[:scaled_height, :scaled_width] = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
        _, detections = self.detector.detect(image)
        if detections is None:
            return []
        faces = []
        for detection in detections:
            x, y, box_width, box_height = detection[:4]
            points = detection[4:14].reshape(5, 2)
            right_eye, left_eye, nose, right_mouth, left_mouth = points
            if not (
                np.isfinite(detection).all()
                and (points >= (0, 0)).all()
                and (points < (scaled_width, scaled_height)).all()
                and left_eye[0] - right_eye[0] >= 0.18 * box_width
                and abs(left_eye[1] - right_eye[1]) <= 0.25 * box_height
                and (right_eye[1] + left_eye[1]) / 2 < nose[1]
                and nose[1] < (right_mouth[1] + left_mouth[1]) / 2
            ):
                continue
            x_scale, y_scale = width / scaled_width, height / scaled_height
            left, top = max(0, rounded(x * x_scale)), max(0, rounded(y * y_scale))
            right = min(width, rounded((x + box_width) * x_scale))
            bottom = min(height, rounded((y + box_height) * y_scale))
            if right - left >= 30 and bottom - top >= 30:
                faces.append((left, top, right - left, bottom - top))
        return faces

    @staticmethod
    def prepare_photo(image):
        longest = max(image.size)
        scale = min(1600 / longest, max(1, 480 / longest))
        size = tuple(max(1, rounded(n * scale)) for n in image.size)
        return image.resize(size, Image.Resampling.BILINEAR)

    def prepare_camera(self, frame):
        height, width = frame.shape[:2]
        if max(width, height) <= self.size:
            return frame
        scale = self.size / max(width, height)
        size = (rounded(width * scale), rounded(height * scale))
        return np.asarray(Image.fromarray(frame).resize(size, Image.Resampling.BILINEAR))

    def detect_photo(self, frame):
        faces = self.detect(frame)
        height, width = frame.shape[:2]
        if not faces and max(width, height) > self.size:
            w, h = math.ceil(width * 0.62), math.ceil(height * 0.62)
            for x in (0, width - w):
                for y in (0, height - h):
                    for u, v, a, b in self.detect(frame[y:y+h, x:x+w]):
                        box = (x + u, y + v, a, b)
                        if all(intersection_over_union(box, other) <= 0.30 for other in faces):
                            faces.append(box)
        return sorted(faces, key=lambda box: box[0])
