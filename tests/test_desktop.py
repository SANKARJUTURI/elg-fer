import unittest
from unittest.mock import Mock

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
