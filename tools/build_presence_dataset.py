"""Build the presence-CNN dataset: 64x64 body-aligned crops from all photos.

Side of each photo is auto-verified: register under both hypotheses and
compare the warped result against a reference warp of a known photo.
"""
import sys, glob, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from overlay_tool.outline import load_outline
from overlay_tool.pnp import load_pnp
from overlay_tool.bom import load_bom
from overlay_tool.presence import in_board_bounds
from overlay_tool.register import load_photo, register_photo
from overlay_tool import distortion

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KNOWN = {"top": BASE + "/pcb_photo_samples/20260712_174803.jpg",
         "bottom": BASE + "/pcb_photo_samples/20260712_180418.dng"}
SIZE = 64
PPMM = 20.0
# margin around the body rectangle: covers pads, fillets and silkscreen.
# 0.7 chosen by ablation (0.2/0.4/0.7/1.0); must match
# presence_cnn.MARGIN_MM at inference.
# usage: build_presence_dataset.py [margin_mm] [output.npz]
MARGIN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.7
OUT = sys.argv[2] if len(sys.argv) > 2 else BASE + "/golden/presence_dataset.npz"
print(f"margin {MARGIN} mm -> {OUT}")

o = load_outline(BASE + "/board_outline/SNT_rev3_1_board_outline.DXF")
parts = load_pnp(BASE + "/pick_place/Pick Place for SNT_rev3_1.txt")
bom = load_bom(BASE + "/bom/P71_TXRX_rev3_1.xlsx")
parts = [p for p in parts if in_board_bounds(p, o) and p.refdes in bom]

def small_warp(path, side):
    img = load_photo(path)
    r = register_photo(img, o, side=side)
    return r, cv2.resize(r.warped_rgb, (128, 400))

refs = {}
for side, path in KNOWN.items():
    r, thumb = small_warp(path, side)
    refs[side] = thumb.astype(np.float32)

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

photos = []
for path in sorted(glob.glob(BASE + "/pcb_photo_samples/*")):
    if not path.lower().endswith((".jpg", ".dng", ".cr3", ".cr2", ".nef")):
        continue
    best = None
    for side in ("top", "bottom"):
        try:
            r, thumb = small_warp(path, side)
        except Exception as ex:
            continue
        c = corr(thumb.astype(np.float32), refs[side])
        if best is None or c > best[2]:
            best = (side, r, c)
    name = os.path.basename(path)
    # corr gate rejects photos of OTHER board designs: a sibling product
    # with a similar outline registers fine (IoU ~0.95) but its content
    # correlation stays ~0.2, while true SNT photos score >= 0.4
    if best is None or best[2] < 0.35 or best[1].iou < 0.95:
        print(f"skip {name}: corr={0 if best is None else round(best[2],2)} "
              f"(different design or bad registration)")
        continue
    photos.append((path, best[0], best[1]))
    print(f"{name}: {best[0]} corr={best[2]:.2f} iou={best[1].iou:.3f}")

dnp = {ref for ref, b in bom.items() if b.dnp}
X, y, ref_ids, photo_ids, sides = [], [], [], [], []
for path, side, r in photos:
    full = load_photo(path, max_dim=100000)
    small_w = load_photo(path).shape[1]
    f = full.shape[1] / small_w
    # self-calibrate residual lens distortion on this photo's components,
    # so training crops match the corrected-raster inference path
    samples = distortion.measure_offsets(full, o, parts, side, r.homography,
                                         f, skip=dnp)
    field = distortion.fit_field(samples)
    raster = distortion.warp_board_raster(full, o, r.homography, f, PPMM,
                                          field)
    if field is not None:
        print(f"  field: {field.rmse_before:.3f} -> {field.rmse_after:.3f} mm")
    for p in parts:
        if p.side != side:
            continue
        roi = distortion.extract_patch(raster, o, p, PPMM, margin_mm=MARGIN)
        if p.side == "bottom":
            roi = roi[:, ::-1]
        X.append(cv2.resize(roi, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
        y.append(0 if bom[p.refdes].dnp else 1)
        ref_ids.append(p.refdes)
        photo_ids.append(os.path.basename(path))
        sides.append(side)
    print(os.path.basename(path), "done", len(X))

if not X:
    sys.exit("No crops collected. Check the reference photos, registration "
             "scores and matching P&P and BOM designators.")
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
np.savez_compressed(OUT,
                    X=np.stack(X), y=np.array(y),
                    refdes=np.array(ref_ids), photo=np.array(photo_ids),
                    side=np.array(sides), margin_mm=MARGIN)
print("saved", len(X), "samples,",
      int(np.sum(np.array(y) == 0)), "bare /", int(np.sum(np.array(y) == 1)),
      "populated")
