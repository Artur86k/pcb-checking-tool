import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from overlay_tool import presence_cnn


@unittest.skipUnless(importlib.util.find_spec("torch"), "training requires torch")
class TrainingTest(unittest.TestCase):
    def test_new_board_without_reference_sites_or_holdouts(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            # The script resolves its design inputs and outputs relative to
            # its own location. Keep even the default model path isolated.
            root = Path(tmp)
            (root / "tools").mkdir()
            script = root / "tools" / "train_presence_cnn.py"
            shutil.copyfile(project / "tools" / script.name, script)
            (root / "pick_place").mkdir()
            pnp = root / "pick_place" / "Pick Place for SNT_rev3_1.txt"
            pnp.write_text("R1 10k TopLayer 0402R 5 5 0\n"
                           "R2 10k TopLayer 0402R 3 2 0\n", encoding="ascii")
            data = root / "sample.npz"
            x = np.random.default_rng(42).integers(
                0, 256, (4, 64, 64, 3), dtype=np.uint8)
            np.savez(data, X=x, y=[1, 0, 1, 0], refdes=["R1", "R2"] * 2,
                     photo=["a.jpg", "a.jpg", "b.jpg", "b.jpg"], margin_mm=0.4)
            run = subprocess.run(
                [sys.executable, str(script), str(data)], cwd=root,
                env=dict(os.environ, PYTHONPATH=str(project), PYTHONUTF8="1",
                         OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                capture_output=True, encoding="utf-8", timeout=120)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("final test-photo: skipped", run.stdout)
            self.assertIn("final test-site: skipped", run.stdout)
            model = root / "golden" / "presence_cnn.pt"
            self.assertTrue(model.is_file())
            self.assertEqual(presence_cnn.model_margin(str(model)), 0.4)
