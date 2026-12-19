import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from openpyxl import Workbook

from overlay_tool import presence_cnn
from overlay_tool.app import OverlayApp, _comment_dnp
from overlay_tool.bom import load_bom
from overlay_tool.outline import Outline
from overlay_tool.pnp import Part, load_pnp
from overlay_tool.presence import PresenceResult, check_presence
from overlay_tool.register import PhotoCache


class DesignFilesTest(unittest.TestCase):
    def test_header_is_not_a_part_and_package_can_be_blank(self):
        wb = Workbook()
        wb.active.append(["Наименование", "Описание", "Обозначение", "Кол-во"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bom.xlsx"
            wb.save(path)
            with self.assertRaisesRegex(ValueError, "No BOM rows"):
                load_bom(path)
            wb.active.append(["10k", None, "R1, R2", 2])
            wb.active.append(["Не устанавливается", None, "C1", 1])
            wb.save(path)
            items = load_bom(path)
        self.assertEqual(set(items), {"R1", "R2", "C1"})
        self.assertEqual(items["R2"].package, "")
        self.assertFalse(items["R1"].dnp)
        self.assertTrue(items["C1"].dnp)

    def test_dnp_comment_survives_export_encoding(self):
        row = 'R1 "Не устанавливается" TopLayer 0402R 5 5 90'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "placements.txt"
            for encoding in ("cp1251", "utf-8", "utf-8-sig"):
                with self.subTest(encoding=encoding):
                    path.write_text(row, encoding=encoding)
                    part, = load_pnp(path)
                    self.assertEqual(part.refdes, "R1")
                    self.assertTrue(_comment_dnp(part))


def part(ref, x=5, side="top"):
    return Part(ref, "", side, "0402R", x, 5, 0, 0.5, 1, True)


class PresenceTest(unittest.TestCase):
    def setUp(self):
        self.outline = Outline([], 0, 0, 10, 10, 10,
                               np.full((101, 101), 255, np.uint8))
        self.rgb = np.full((101, 101, 3), (20, 140, 20), np.uint8)

    def test_backends_skip_parked_parts_and_allow_edge_placements(self):
        parts = [part("R1"), part("R2", -1), part("R3", -30),
                 part("R4", side="bottom")]
        results = check_presence(self.rgb, self.outline, parts, "top")
        self.assertEqual(set(results), {"R1", "R2"})
        self.assertFalse(results["R1"].present)
        selected = presence_cnn._select(self.outline, parts, "top")
        self.assertEqual([p.refdes for p in selected], ["R1", "R2"])

    @patch("overlay_tool.app.messagebox")
    @patch("overlay_tool.app.presence_cnn.available", return_value=False)
    @patch("overlay_tool.app.threading.Thread")
    @patch.object(PhotoCache, "full")
    def test_failed_recheck_discards_old_verdicts(self, load, thread, available, box):
        # Execute Tk callbacks and the worker synchronously without a display.
        app = OverlayApp.__new__(OverlayApp)
        app.root = Mock()
        app.root.after = lambda delay, fn, *args: fn(*args)
        thread.return_value.start.side_effect = app._presence_worker
        app.buttons = [Mock()]
        app.status = Mock()
        app._draw_verdict_frames = Mock()
        app.images = [None, None]
        app.outline = self.outline
        app.warped = [self.rgb, self.rgb]
        app.reg_info = [(side, np.eye(3), 101, PhotoCache())
                        for side in ("top", "bottom")]
        top, bottom = part("R1"), part("R2", side="bottom")
        app.parts = [top, bottom]
        app.bom = {}
        old = PresenceResult(top, 0, (0, 0, 0), True)
        app.presence = [{"R1": old}, {}]
        load.side_effect = [OSError("photo gone"), self.rgb]
        with self.assertLogs("overlay_tool.app", level="INFO") as logs:
            app.run_presence_check()
        self.assertIn("failed=OSError", logs.output[0])
        self.assertIn("classify_s=", logs.output[1])
        self.assertEqual(app.presence[0], {})
        self.assertEqual(set(app.presence[1]), {"R2"})
        box.showwarning.assert_not_called()
        box.showerror.assert_called_once()
        status = app.status.config.call_args.kwargs["text"]
        self.assertIn("FAILED on top", status)
        self.assertIn("1 checked", status)
        app.buttons[0].config.assert_called_with(state="normal")

        load.side_effect = OSError("no photos")
        app.run_presence_check()
        self.assertEqual(app.presence, [{}, {}])
        status = app.status.config.call_args.kwargs["text"]
        self.assertIn("FAILED on top, bottom", status)
        self.assertNotIn("0 missing", status)
