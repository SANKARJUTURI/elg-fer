import unittest
from threading import Event, Lock
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from elg_fer.app import ExpressionApp
from elg_fer.portable import PortableModel


class DesktopTest(unittest.TestCase):
    def test_annotate_readonly_photo(self):
        app = ExpressionApp.__new__(ExpressionApp)
        app.model = PortableModel(1)
        app.detector = Mock()
        app.detector.detect_photo.return_value = [(10, 40, 64, 64)]
        frame = np.asarray(Image.new("RGB", (240, 128)))
        frame.setflags(write=False)
        result, count = app.annotate(frame, photo=True)
        self.assertEqual(count, 1)
        self.assertTrue(result[40, 10].any())
        self.assertFalse(frame.any())

    def camera_app(self):
        app = ExpressionApp.__new__(ExpressionApp)
        app.session = None
        app.workers = []
        app.closing = False
        app.camera_lock = Lock()
        app.model_lock = Lock()
        app.root, app.status, app.camera_button, app.preview = Mock(), Mock(), Mock(), Mock()
        app.detector = Mock()
        app.detector.prepare_camera.side_effect = lambda frame: frame
        return app

    @patch("elg_fer.app.cv2.VideoCapture")
    def test_stop_during_prediction(self, capture):
        app = self.camera_app()
        entered, resume, released = Event(), Event(), Event()
        camera = capture.return_value
        camera.read.return_value = True, np.zeros((12, 16, 3), dtype=np.uint8)
        camera.release.side_effect = released.set

        def predict(frame):
            entered.set()
            resume.wait(3)
            return frame, 0

        app.annotate = predict
        app.toggle_camera()
        try:
            self.assertTrue(entered.wait(2))
            app.toggle_camera()
            self.assertTrue(released.wait(1))
            self.assertIsNone(app.annotated_image)
            self.assertIsNone(app.session)
            app.root.after_cancel.assert_called_once()
        finally:
            resume.set()
            app.stop_camera()
            for worker in app.workers:
                worker.join(1)
        app.update_camera()
        self.assertIsNone(app.job)
        camera.release.assert_called_once()

    @patch("elg_fer.app.cv2.VideoCapture")
    def test_quit_while_opening_camera(self, capture):
        app = self.camera_app()
        entered, resume = Event(), Event()
        camera = Mock()

        def slow_open(index):
            entered.set()
            resume.wait(3)
            return camera

        capture.side_effect = slow_open
        app.toggle_camera()
        self.assertTrue(entered.wait(2))
        app.close()
        app.close()
        resume.set()
        for worker in app.workers:
            worker.join(1)
        app.root.destroy.assert_called_once()
        app.root.quit.assert_called_once()
        camera.read.assert_not_called()
        camera.release.assert_called_once()
