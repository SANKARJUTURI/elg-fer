import argparse
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk
from .faces import FaceDetector


class CheckpointModel:
    def __init__(self, checkpoint, threads):
        import torch
        from .data import preprocess
        from .model import CLASSES, load_model

        torch.set_num_threads(threads)
        self.classes = CLASSES
        self.transform = preprocess()
        self.model = load_model(checkpoint)
        self.inference_policy = self.model.inference_policy

    def predict(self, images):
        import torch

        with torch.inference_mode():
            logits = self.model(torch.stack([self.transform(image) for image in images]))
            scores, labels = (logits / self.inference_policy["temperature"]).softmax(1).max(1)
            return zip(scores.tolist(), labels.tolist())


class ExpressionApp:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.detector = FaceDetector()
        self.camera = None
        self.job = None
        self.annotated_image = None
        root.title("ELG-FER · Expression Recognition")
        root.geometry("840x680")
        root.minsize(620, 500)
        toolbar = ttk.Frame(root, padding=14)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Open Image…", command=self.open_image).pack(side="left")
        self.camera_button = ttk.Button(toolbar, text="Start Webcam", command=self.toggle_camera)
        self.camera_button.pack(side="left", padx=8)
        self.fullscreen_button = ttk.Button(toolbar, text="Full Screen", command=self.toggle_fullscreen)
        self.fullscreen_button.pack(side="right")
        root.bind("<Escape>", lambda event: self.set_fullscreen(False))
        root.bind("<F11>", self.toggle_fullscreen)
        root.bind("<Configure>", self.sync_fullscreen)
        self.status = tk.StringVar(value="Open an image or start your webcam.")
        ttk.Label(root, textvariable=self.status, padding=(14, 6)).pack(side="bottom", fill="x")
        self.preview = tk.Label(root, bg="#17212b", fg="white", text="Image and webcam preview",
                                borderwidth=0, highlightthickness=0, padx=0, pady=0)
        self.preview.pack(fill="both", expand=True)
        self.preview.bind("<Configure>", self.render_preview)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def sync_fullscreen(self, event=None):
        if event is None or event.widget is self.root:
            active = self.root.attributes("-fullscreen")
            self.fullscreen_button.configure(text="Exit Full Screen" if active else "Full Screen")

    def set_fullscreen(self, active):
        self.root.attributes("-fullscreen", active)
        self.sync_fullscreen()

    def toggle_fullscreen(self, event=None):
        self.set_fullscreen(not self.root.attributes("-fullscreen"))

    def annotate(self, frame, photo=False):
        faces = self.detector.detect_photo(frame) if photo else self.detector.detect(frame)
        if not faces:
            return frame, 0
        crops = [Image.fromarray(frame[y:y+h, x:x+w]) for x, y, w, h in faces]
        policy = self.model.inference_policy
        # OpenCV draws in place, but Pillow can expose read-only pixels.
        frame = frame.copy()
        for (x, y, w, h), (score, label) in zip(faces, self.model.predict(crops)):
            if score >= policy["threshold"]:
                color = (80, 225, 175)
                caption = f"{self.model.classes[label].title()} {score:.1%}"
            else:
                color = (255, 205, 105)
                caption = "Expression uncertain"
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            position = (x, max(18, y - 7))
            cv2.putText(frame, caption, position, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(frame, caption, position, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        return frame, len(faces)

    def display(self, frame, photo=False):
        annotated, count = self.annotate(frame, photo)
        self.annotated_image = Image.fromarray(annotated)
        self.preview_is_photo = photo
        self.render_preview()
        self.status.set(f"Faces detected · {count}" if count else "No faces detected.")

    def render_preview(self, event=None):
        if self.annotated_image is None:
            return
        width, height = self.preview.winfo_width(), self.preview.winfo_height()
        if width <= 1 or height <= 1:
            return
        if self.preview_is_photo:
            image = self.annotated_image.copy()
            image.thumbnail((width, height))
        else:
            image = ImageOps.fit(self.annotated_image, (width, height), Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(image)
        self.preview.configure(image=self.photo, text="")

    def open_image(self):
        self.stop_camera()
        path = filedialog.askopenfilename(filetypes=[
            ("Images", "*.jpg *.jpeg *.png *.webp *.bmp"), ("All files", "*")
        ])
        if path:
            try:
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    image = self.detector.prepare_photo(image)
                self.display(np.asarray(image), photo=True)
            except (OSError, ValueError) as error:
                messagebox.showerror("Could not open image", str(error))

    def toggle_camera(self):
        if self.camera is not None:
            self.stop_camera()
            self.status.set("Webcam stopped.")
            return
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            self.stop_camera()
            messagebox.showerror("Webcam unavailable", "Check your camera connection and permissions.")
            return
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.camera_button.configure(text="Stop Webcam")
        self.update_camera()

    def update_camera(self):
        self.job = None
        success, frame = self.camera.read()
        if not success:
            self.stop_camera()
            self.status.set("Webcam frame unavailable.")
            return
        frame = cv2.flip(frame, 1)
        self.display(self.detector.prepare_camera(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.job = self.root.after(15, self.update_camera)

    def stop_camera(self):
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.camera_button.configure(text="Start Webcam")

    def close(self):
        self.stop_camera()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Open the ELG-FER desktop app")
    parser.add_argument("checkpoint", nargs="?")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Thread count must be positive")
    if args.checkpoint:
        model = CheckpointModel(args.checkpoint, args.threads)
    else:
        from .portable import PortableModel
        model = PortableModel(args.threads)
    if args.self_test:
        FaceDetector().detect(np.zeros((128, 128, 3), dtype=np.uint8))
        score, label = next(iter(model.predict([Image.new("RGB", (128, 128))])))
        if not (0 < score <= 1 and 0 <= label < len(model.classes)):
            raise RuntimeError("Invalid classifier output")
        return
    root = tk.Tk()
    ExpressionApp(root, model)
    root.mainloop()


if __name__ == "__main__":
    main()
