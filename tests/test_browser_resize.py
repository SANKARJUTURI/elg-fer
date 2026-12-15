"""Check the browser pixel pipeline against the native training transform."""
import json
from pathlib import Path
import subprocess
import unittest

import numpy as np
from PIL import Image


class BrowserResizeTest(unittest.TestCase):
    def test_bilinear_pixels(self):
        module = Path(__file__).resolve().parents[1] / "web" / "resize.js"
        script = """
          import {readFileSync} from 'node:fs';
          const source = readFileSync(process.argv[1]).toString('base64');
          const {resizeRGB} = await import('data:text/javascript;base64,' + source);
          const [width,height,w,h] = JSON.parse(process.argv[2]);
          const data = new Uint8ClampedArray(readFileSync(0));
          process.stdout.write(Buffer.from(resizeRGB({data,width,height}, w, h)));
        """
        rng = np.random.default_rng(7)
        for sizes in [(48, 48, 480, 480), (385, 217, 128, 128),
                      (57, 92, 128, 128), (640, 480, 640, 480),
                      (853, 480, 640, 360), (1, 50, 1, 480)]:
            with self.subTest(sizes=sizes):
                width, height, w, h = sizes
                pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
                image = Image.fromarray(pixels)
                expected = image.resize((w, h), Image.Resampling.BILINEAR)
                result = subprocess.run(
                    ["node", "--input-type=module", "-e", script, str(module), json.dumps(sizes)],
                    input=image.convert("RGBA").tobytes(), capture_output=True, check=True,
                )
                actual = Image.frombytes("RGBA", (w, h), result.stdout).convert("RGB")
                np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
