"""Photo -> board-outline registration.

Pipeline: segment the board against the (dark) background, coarse-align the
board quad to the outline quad trying all 4 rotations x mirror (mirror covers
bottom-side photos), then refine with an ECC homography on the silhouettes.
The outline never moves — only the photo is warped.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

from .outline import Outline

MAX_PHOTO_DIM = 2200  # working resolution for segmentation/warp
MAX_CACHE_BYTES = 640 * 1024**2  # per side, enough for a 200 MP RGB photo


@dataclass
class RegistrationResult:
    warped_rgb: np.ndarray   # photo warped into the outline raster frame
    iou: float               # silhouette IoU after refinement
    homography: np.ndarray   # photo px -> outline raster px
    recovered: bool = False  # selected the alternate foreground mask


def load_photo(path: str, max_dim: int = MAX_PHOTO_DIM) -> np.ndarray:
    """Load JPG/PNG via OpenCV or camera raw via rawpy, downscaled, as RGB."""
    rgb = None
    if path.lower().endswith((".dng", ".raw", ".arw", ".cr2", ".cr3", ".nef")):
        try:
            import rawpy
            try:
                with rawpy.imread(path) as raw:
                    rgb = raw.postprocess(use_camera_wb=True, output_bps=8,
                                          no_auto_bright=False)
            except rawpy.LibRawError:
                # Samsung's compressed DNGs (JPEG-XL raw stream) can't be
                # unpacked by LibRaw — use the embedded full-size JPEG
                # preview instead, which is plenty for overlay work. The
                # failed unpack poisons the handle, so reopen the file.
                with rawpy.imread(path) as raw:
                    thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    bgr = cv2.imdecode(
                        np.frombuffer(thumb.data, np.uint8), cv2.IMREAD_COLOR)
                    if bgr is not None:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                else:
                    rgb = thumb.data
        except Exception:
            rgb = None  # not a readable raw at all; try OpenCV below
    if rgb is None:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot read image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return _resize(rgb, max_dim)


def _resize(rgb: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = max_dim / max(h, w)
    if s < 1.0:
        rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return rgb


class PhotoCache:
    """Keep the original pixels together with the registration they produced."""

    def __init__(self):
        self._key = None
        self._rgb = None

    @staticmethod
    def _identity(path: str):
        stat = os.stat(path)
        return os.path.abspath(path), stat.st_size, stat.st_mtime_ns

    def preview(self, path: str) -> np.ndarray:
        key = self._identity(path)
        rgb = load_photo(path, max_dim=100000)
        self._rgb = rgb if rgb.nbytes <= MAX_CACHE_BYTES else None
        self._key = key
        return _resize(rgb, MAX_PHOTO_DIM)

    @property
    def cached(self) -> bool:
        return self._rgb is not None

    def full(self, path: str) -> np.ndarray:
        if self._identity(path) != self._key:
            raise ValueError("Photo changed since registration. Reopen it before checking.")
        if self._rgb is None:
            return load_photo(path, max_dim=100000)
        return self._rgb


def segment_board(rgb: np.ndarray) -> np.ndarray:
    """Binary mask of the board: largest blob distinct from the background.

    The background color is estimated from the image border (the board is
    never flush against the frame edge), and pixels are classified by Lab
    color distance to it — works for dark fabric, blue plastic, any
    roughly uniform backdrop.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    b = max(8, int(0.04 * min(h, w)))
    border = np.concatenate([
        lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
        lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    bg_chroma = float(np.hypot(bg[1] - 128.0, bg[2] - 128.0))
    if bg_chroma < 12.0:
        # neutral (gray/black fabric) backdrop: board is brighter and more
        # saturated — union of the two Otsu splits (proven on such shots)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        _, mv = cv2.threshold(hsv[:, :, 2], 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, ms = cv2.threshold(hsv[:, :, 1], 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = cv2.bitwise_or(mv, ms)
    else:
        # colored backdrop (blue plastic): chroma-only (a,b) distance to
        # the border-estimated background color — lightness varies with
        # vignetting/shadows, chroma stays put. Threshold from the
        # border's own spread (Otsu fails when the board has two
        # appearance modes, green mask vs gold, and splits between them).
        dist = np.linalg.norm(lab[:, :, 1:] - bg[1:], axis=2)
        # A foreign object in the border band (tray, tools) inflates the
        # p99 until the board itself drops below the threshold. Objects are
        # localized, so estimate the spread per border segment (2 per edge)
        # and drop segments whose median is off the mat's — pixel-level
        # trimming can't help because the mat's own spread hides the object.
        h2, w2 = h // 2, w // 2
        segs = [dist[:b, :w2], dist[:b, w2:], dist[-b:, :w2], dist[-b:, w2:],
                dist[:h2, :b], dist[h2:, :b], dist[:h2, -b:], dist[h2:, -b:]]
        seg_med = np.array([np.median(s) for s in segs])
        med = float(np.median(seg_med))
        keep = [s for s, sm in zip(segs, seg_med) if sm <= med + 6.0]
        # median of per-segment p99s: one partially-contaminated segment
        # (object edge, glare patch) cannot drag the pooled tail up
        t = max(1.5 * float(np.median([np.percentile(s, 99.0)
                                       for s in keep])), 10.0)
        m = (dist > t).astype(np.uint8) * 255

    # Open FIRST: fabric texture passes Otsu as speckle, and closing would
    # merge it into the board. Holes inside the board are handled by the
    # external-contour fill below instead of a close.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No board found in photo (segmentation empty)")
    big = max(contours, key=cv2.contourArea)
    if cv2.contourArea(big) < 0.05 * m.size:
        raise ValueError("Board too small in frame — segmentation failed?")
    filled = np.zeros_like(m)
    cv2.drawContours(filled, [big], -1, 255, cv2.FILLED)

    # Strip thin appendages (attached wires) without eroding the board edge:
    # heavy erosion kills the wire, keep the surviving main blob, dilate it
    # back, and intersect with the original silhouette.
    ksz = max(9, (max(m.shape) // 80) | 1)
    kbig = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    core = cv2.erode(filled, kbig)
    cc, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cc:
        blob = np.zeros_like(m)
        cv2.drawContours(blob, [max(cc, key=cv2.contourArea)], -1, 255, cv2.FILLED)
        blob = cv2.dilate(blob, kbig)
        clipped = cv2.bitwise_and(filled, blob)
        cc2, _ = cv2.findContours(clipped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cc2:
            filled = np.zeros_like(m)
            cv2.drawContours(filled, [max(cc2, key=cv2.contourArea)], -1, 255,
                             cv2.FILLED)
    return filled


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.count_nonzero(cv2.bitwise_and(a, b))
    union = np.count_nonzero(cv2.bitwise_or(a, b))
    return inter / union if union else 0.0


def _shape(mask: np.ndarray) -> tuple[float, float, float]:
    """Rotated aspect ratio, box occupancy and convex hull occupancy."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Empty board silhouette")
    contour = max(contours, key=cv2.contourArea)
    short, long = sorted(cv2.minAreaRect(contour)[1])
    if short < 1:
        raise ValueError("Degenerate board silhouette")
    area = cv2.contourArea(contour)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    return long / short, area / (short * long), area / hull_area


def _trim_leads(mask: np.ndarray) -> np.ndarray:
    """Estimate the board envelope from its thick interior, excluding cables.

    The cable may join a large connector to the board. Erode in proportion
    to the board width, then expand only the main core's bounding rectangle.
    Intersecting with the input preserves the original edge pixels and cutouts.
    """
    small = cv2.resize(mask, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
    padded = cv2.copyMakeBorder(small, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    radius = 0.24 * dist.max()
    core = (dist > radius).astype(np.uint8)
    contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    (x, y), (w, h), angle = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    margin = 2 * radius + 3  # restore both sides plus downsampling tolerance
    rect = ((4*x, 4*y), (4*(w + margin), 4*(h + margin)), angle)
    envelope = cv2.fillConvexPoly(np.zeros_like(mask), cv2.boxPoints(rect).astype(np.int32), 255)
    return cv2.bitwise_and(mask, envelope)


def _alternate_masks(rgb: np.ndarray):
    """Recover from clipped board ends, fabric noise and bright backdrops."""
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (7, 7), 1.5), cv2.COLOR_RGB2LAB)
    # A tightly framed board may contaminate half the edge samples. The
    # corners still show the actual background in that case.
    k = max(1, int(0.08 * min(h, w)))
    corners = [lab[y:y+k, x:x+k].reshape(-1, 3)
               for y in (0, h-k) for x in (0, w-k)]
    bg = np.median(np.concatenate(corners), axis=0).astype(np.float32)
    dark = bg[0] < 120 and np.hypot(*(bg[1:] - 128)) < 10
    if dark:
        # A dark RAW capture can have very saturated background noise.
        foregrounds = [lab[:, :, 0] > bg[0] + 25]
    else:
        chroma = np.linalg.norm(lab[:, :, 1:].astype(np.float32) - bg[1:], axis=2)
        foregrounds = [chroma > t for t in (12, 22)]
    for fg in foregrounds:
        m = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        big = max(contours, key=cv2.contourArea)
        if cv2.contourArea(big) < 0.05 * m.size:
            continue
        mask = _trim_leads(cv2.drawContours(np.zeros_like(m), [big], -1, 255, -1))
        yield mask
        if dark:
            # A dark wire crossing the gold rim can look like a deep slot.
            # Offer a gap-closed candidate, never fill genuine DXF notches
            # unless the resulting silhouette fits the design better.
            size = max(3, int(max(h, w) * 0.03) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            pad = size // 2 + 1
            padded = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
            closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, kernel)
            yield closed[pad:-pad, pad:-pad]


def _coarse_align(photo_mask: np.ndarray, outline_mask: np.ndarray,
                  mirror: bool) -> list[tuple[np.ndarray, float]]:
    """Candidate photo->outline homographies from minAreaRect corner matching.

    A bottom-side photo is a mirrored view of the top-view outline frame, so
    the mirror is dictated by which side the photo shows (`mirror=True`) —
    never guessed from fit quality, because a near-symmetric outline makes
    the wrong choice score almost as well. The 4 rotations are returned
    sorted by silhouette IoU, best first; ECC refinement decides among them.
    """
    ph, pw = outline_mask.shape

    def rect_corners(mask):
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        box = cv2.boxPoints(cv2.minAreaRect(max(cnts, key=cv2.contourArea)))
        return box.astype(np.float32)

    src = rect_corners(photo_mask)
    dst = rect_corners(outline_mask)
    order = src[::-1] if mirror else src

    cands: list[tuple[np.ndarray, float]] = []
    for shift in range(4):                  # 4 rotations
        H = cv2.getPerspectiveTransform(np.roll(order, shift, axis=0), dst)
        warped = cv2.warpPerspective(photo_mask, H, (pw, ph))
        cands.append((H, _iou(warped, outline_mask)))
    cands.sort(key=lambda c: c[1], reverse=True)
    return cands


def register_photo(rgb: np.ndarray, outline: Outline,
                   side: str = "top") -> RegistrationResult:
    """Warp `rgb` into the outline's top-view raster frame.

    `side` must say which board side the photo shows: a bottom-side photo is
    mirrored into the top-view frame (flip back at display time for a
    bottom view).
    """
    out_mask = outline.mask
    oh, ow = out_mask.shape
    mirror = side == "bottom"
    expected_aspect, expected_fill, expected_solidity = _shape(out_mask)
    try:
        photo_mask = segment_board(rgb)
        aspect, fill, solidity = _shape(photo_mask)
    except ValueError:
        photo_mask = None
        aspect = fill = solidity = 0.0
    # A partial board stretched to the DXF rectangle can score a very high
    # IoU. Reject impossible proportions *before* estimating a homography.
    def plausible(ratio):
        return expected_aspect / 1.3 <= ratio <= expected_aspect * 1.3

    candidates = _coarse_align(photo_mask, out_mask, mirror) if plausible(aspect) else []
    recovered = False
    # Perspective alone can reduce box occupancy. Require a corresponding
    # change in convex hull occupancy before replacing a usable segmentation.
    if not candidates or (abs(fill - expected_fill) > 0.02
                          and abs(solidity - expected_solidity) > 0.01):
        for mask in _alternate_masks(rgb):
            if not mask.any() or not plausible(_shape(mask)[0]):
                continue
            trial = _coarse_align(mask, out_mask, mirror)
            margin = 0.0 if recovered else 0.005
            if not candidates or trial[0][1] > candidates[0][1] + margin:
                photo_mask, candidates, recovered = mask, trial, True
    if not candidates:
        raise ValueError("Board proportions do not match the outline. Check the DXF "
                         "and photograph the entire board against a uniform background.")

    # On a tight rectangular target, ECC can increase its score by expanding
    # the board past the raster edges. Leave background visible on all sides
    # when recovering a mask or matching a nearly solid rectangle.
    pad = 32 if recovered or expected_fill > 0.97 else 0
    if pad:
        out_mask = cv2.copyMakeBorder(out_mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        oh, ow = out_mask.shape
        candidates = _coarse_align(photo_mask, out_mask, mirror)

    # ECC refinement on blurred silhouettes, coarse-to-fine blur to avoid
    # local minima. Refine the top coarse candidates — a near-symmetric
    # outline can rank a 180-degree flip first at the coarse stage, but the
    # correct orientation wins after refinement. ECC's warp maps template
    # (outline) -> input (photo), so seed with H^-1 and invert back after.
    blurred = {}
    for sigma in (12.0, 3.0):
        blurred[sigma] = (
            cv2.GaussianBlur(out_mask, (0, 0), sigma).astype(np.float32) / 255.0,
            cv2.GaussianBlur(photo_mask, (0, 0), sigma).astype(np.float32) / 255.0,
        )

    H, best_iou = candidates[0]
    for H_cand, coarse_iou in candidates[:3]:
        warp = np.linalg.inv(H_cand).astype(np.float32)
        warp /= warp[2, 2]
        cand_best_h, cand_best_iou = H_cand, coarse_iou
        for sigma in (12.0, 3.0):
            template, inp = blurred[sigma]
            try:
                criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
                cv2.findTransformECC(template, inp, warp, cv2.MOTION_HOMOGRAPHY,
                                     criteria)
            except cv2.error:
                continue
            H_ref = np.linalg.inv(warp.astype(np.float64))
            refined = cv2.warpPerspective(photo_mask, H_ref, (ow, oh))
            score = _iou(refined, out_mask)
            if score >= cand_best_iou:
                cand_best_h, cand_best_iou = H_ref, score
        if cand_best_iou > best_iou:
            H, best_iou = cand_best_h, cand_best_iou
        if best_iou > 0.97:  # good enough — skip remaining candidates
            break

    if pad:
        H = np.array([[1, 0, -pad], [0, 1, -pad], [0, 0, 1]]) @ H
        out_mask = outline.mask
        oh, ow = out_mask.shape
    warped_rgb = cv2.warpPerspective(rgb, H, (ow, oh), flags=cv2.INTER_LINEAR)
    final_iou = _iou(cv2.warpPerspective(photo_mask, H, (ow, oh)), out_mask)
    return RegistrationResult(warped_rgb, final_iou, H, recovered)
