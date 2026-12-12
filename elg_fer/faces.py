from pathlib import Path

import cv2
import numpy as np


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
        scaled_width = max(1, round(width * scale))
        scaled_height = max(1, round(height * scale))
        image = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        resized = cv2.resize(frame, (scaled_width, scaled_height))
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
            left, top = max(0, round(x * x_scale)), max(0, round(y * y_scale))
            right = min(width, round((x + box_width) * x_scale))
            bottom = min(height, round((y + box_height) * y_scale))
            if right - left >= 30 and bottom - top >= 30:
                faces.append((left, top, right - left, bottom - top))
        return faces
