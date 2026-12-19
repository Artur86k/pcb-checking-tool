"""Exercise the published example without a display or trained weights."""

import unittest
from pathlib import Path

from overlay_tool import distortion
from overlay_tool.bom import load_bom
from overlay_tool.outline import load_outline
from overlay_tool.pnp import load_pnp
from overlay_tool.presence import check_presence
from overlay_tool.register import PhotoCache, register_photo


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "luma-01"


class LumaExampleTest(unittest.TestCase):
    def test_color_check_finds_empty_r42(self):
        outline = load_outline(EXAMPLE / "luma-01.dxf")
        parts = load_pnp(EXAMPLE / "placements.txt")
        bom = load_bom(EXAMPLE / "bom.xlsx")
        self.assertEqual(len(bom), 92)
        self.assertCountEqual([part.refdes for part in parts], bom.keys())
        for part in parts:
            self.assertFalse(bom[part.refdes].dnp)
            self.assertEqual(bom[part.refdes].package, part.footprint)

        for side, count, missing in (("top", 42, set()), ("bottom", 50, {"R42"})):
            with self.subTest(side=side):
                path = str(EXAMPLE / f"{side}.png")
                cache = PhotoCache()
                preview = cache.preview(path)
                registration = register_photo(preview, outline, side)
                self.assertGreater(registration.iou, 0.97)
                photo = cache.full(path)
                scale = photo.shape[1] / preview.shape[1]
                hom = registration.homography
                offsets = distortion.measure_offsets(photo, outline, parts, side, hom, scale)
                raster = distortion.warp_board_raster(
                    photo, outline, hom, scale, outline.scale, distortion.fit_field(offsets)
                )
                results = check_presence(raster, outline, parts, side)
                self.assertEqual(len(results), count)
                absent = {ref for ref, result in results.items() if not result.present}
                self.assertEqual(absent, missing)
