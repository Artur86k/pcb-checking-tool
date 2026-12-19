import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from overlay_tool import presence_cnn, register
from overlay_tool.distortion import OffsetField
from overlay_tool.outline import Outline
from overlay_tool.pnp import Part


class RegistrationTest(unittest.TestCase):
    def setUp(self):
        # A long board with an asymmetric cutout to distinguish its ends.
        self.mask = np.full((601, 201), 255, np.uint8)
        cv2.circle(self.mask, (0, 100), 38, 0, -1)
        self.outline = Outline([], 0, 0, 20, 60, 10, self.mask)

    def test_connector_is_excluded_but_the_whole_board_is_kept(self):
        image = np.full((720, 660, 3), (40, 120, 195), np.uint8)
        image[60:661, 230:431][self.mask > 0] = (30, 145, 75)
        cv2.line(image, (425, 550), (560, 515), (12, 12, 12), 26)
        cv2.rectangle(image, (550, 470), (624, 545), (245, 245, 245), -1)
        for bottom in (False, True):
            with self.subTest(bottom=bottom):
                photo = cv2.rotate(cv2.flip(image, 1), cv2.ROTATE_90_CLOCKWISE) if bottom else image
                result = register.register_photo(
                    photo, self.outline, "bottom" if bottom else "top")
                self.assertGreater(result.iou, 0.97)
                self.assertTrue(result.recovered)
                # Check position as well as silhouette overlap. A stretched
                # or flipped crop can otherwise pass a tight IoU threshold.
                anchors = np.float32([[[250, 85], [410, 635]]])
                if bottom:
                    anchors = np.float32([[[634, 409], [84, 249]]])
                projected = cv2.perspectiveTransform(anchors, result.homography)
                np.testing.assert_allclose(projected[0], [[20, 25], [180, 575]], atol=4)

    def test_partial_board_is_not_stretched_to_fit(self):
        image = np.zeros((720, 660, 3), np.uint8)
        image[200:460, 200:410] = (30, 145, 75)
        with self.assertRaisesRegex(ValueError, "proportions"):
            register.register_photo(image, self.outline)


class PerformanceTest(unittest.TestCase):
    def test_grid_matches_pointwise_evaluation(self):
        rng = np.random.default_rng(42)
        x = np.linspace(-30, 60, 51, dtype=np.float32)
        y = np.linspace(80, -70, 127, dtype=np.float32)
        for degree in (2, 3):
            n = (degree + 1) * (degree + 2) // 2
            field = OffsetField(*rng.normal(size=(2, n)), degree, 50, 0.2, 0.1)
            expected = field(*np.meshgrid(x, y))
            np.testing.assert_allclose(field.grid(x, y), expected, atol=1e-12)

    def test_preview_and_check_share_one_decode_and_detect_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "photo.png")
            Path(path).touch()
            pixels = np.zeros((20, 2500, 3), np.uint8)
            with patch.object(register, "load_photo", return_value=pixels) as decode:
                cache = register.PhotoCache()
                self.assertEqual(cache.preview(path).shape[1], register.MAX_PHOTO_DIM)
                self.assertIs(cache.full(path), pixels)
                decode.assert_called_once()
                Path(path).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Reopen"):
                    cache.full(path)
                with patch.object(register, "MAX_CACHE_BYTES", 1):
                    cache.preview(path)
                    self.assertFalse(cache.cached)
                    cache.full(path)
                    self.assertEqual(decode.call_count, 3)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_cuda_failure_retries_entire_side_on_cpu(self):
        part = Part("C1", "", "top", "0402C", 0, 0, 0, 1, 0.5, True)
        with (patch.dict(os.environ, PCB_CNN_DEVICE="auto"),
              patch("torch.cuda.is_available", return_value=True),
              patch.object(presence_cnn, "_cuda_failed", False),
              patch.object(presence_cnn, "_predict",
                           side_effect=[RuntimeError("GPU error"), {}, {}]) as predict,
              self.assertLogs("overlay_tool.presence_cnn", level="WARNING")):
            for _ in range(2):
                presence_cnn._run([part], [np.zeros((20, 10, 3), np.uint8)],
                                  "top", None, 0.5)
            self.assertEqual([c.args[-1] for c in predict.call_args_list],
                             ["cuda", "cpu", "cpu"])
