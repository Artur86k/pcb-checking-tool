"""CNN-based mounted/not-mounted classification of per-refdes ROIs.

A small CNN (TorchScript, trained on body-aligned 64x64 crops of this board
family labeled populated/bare from the BOM) replaces the color heuristic:
it handles cases hue rules cannot, e.g. parts whose top is itself a green
PCB (interposer-mounted BGAs) or translucent small passives.

The model file is looked up in ./golden/presence_cnn.pt (or an explicit
path). torch is an optional dependency — `available()` says whether the
CNN path can be used; callers fall back to the color heuristic otherwise.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import nullcontext

import cv2
import numpy as np

from .outline import Outline
from .pnp import Part
from .presence import PresenceResult, extract_roi, in_board_bounds

MODEL_FILE = os.path.join("golden", "presence_cnn.pt")
INPUT_SIZE = 64
PPMM = 20.0
# margin around the body rectangle so the crop covers pads, solder
# fillets and silkscreen — 0.7 mm won a margin ablation (halves false
# verdicts vs 0.4; 0.2 and 1.0 are both worse). MUST match the margin
# the deployed model was trained with: the authoritative value is the
# "<model>.json" sidecar written by tools/train_presence_cnn.py; this
# constant is only the fallback for models without one. A mismatch is
# catastrophic (a stale 0.4-margin model inferred at 0.7 called ~130
# populated parts bare per photo).
MARGIN_MM = 0.7
BATCH = 256

_model = None
_model_path = None
_model_device = None
_cuda_failed = False
_log = logging.getLogger(__name__)


def model_margin(path: str | None = None) -> float:
    """Crop margin the deployed model was trained with."""
    p = _find_model(path)
    if p:
        try:
            with open(os.path.splitext(p)[0] + ".json", encoding="utf-8") as f:
                return float(json.load(f)["margin_mm"])
        except (OSError, ValueError, KeyError):
            pass
    return MARGIN_MM


def _find_model(path: str | None = None) -> str | None:
    p = path or MODEL_FILE
    return p if os.path.isfile(p) else None


def available(path: str | None = None) -> bool:
    if _find_model(path) is None:
        return False
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        # not just ImportError: a broken install raises OSError (missing
        # VC++ runtime DLLs) — fall back to the color heuristic either way
        return False


def active_device() -> str:
    return _model_device or "unloaded"


def _load(path: str | None = None, device: str = "cpu"):
    global _model, _model_path, _model_device
    import torch
    p = _find_model(path)
    if _model is None or _model_path != p or _model_device != device:
        _model = torch.jit.load(p, map_location=device).eval()
        _model_path = p
        _model_device = device
    return _model


def _select(outline: Outline, parts: list[Part], side: str) -> list[Part]:
    return [p for p in parts if p.side == side and in_board_bounds(p, outline)]


def _run(sel: list[Part], rois: list[np.ndarray], side: str,
         model_path: str | None, thresh: float) -> dict[str, PresenceResult]:
    global _cuda_failed
    import torch
    crops, means = [], []
    for roi in rois:
        if side == "bottom":  # match training-time appearance normalization
            roi = roi[:, ::-1]
        means.append(roi.reshape(-1, 3).mean(axis=0))
        crops.append(cv2.resize(roi, (INPUT_SIZE, INPUT_SIZE),
                                interpolation=cv2.INTER_AREA))
    preference = os.getenv("PCB_CNN_DEVICE", "auto").lower()
    if preference not in ("auto", "cpu", "cuda"):
        raise ValueError("PCB_CNN_DEVICE must be auto, cpu or cuda")
    if preference != "cpu" and not _cuda_failed:
        try:
            if torch.cuda.is_available():
                return _predict(sel, crops, means, model_path, thresh, "cuda")
            if preference == "cuda":
                _log.warning("CUDA unavailable, using CPU")
        except (RuntimeError, OSError, AssertionError) as ex:
            # Retry the whole side, never mix devices within a result set.
            _cuda_failed = True
            _log.warning("CUDA inference failed, retrying on CPU: %s", ex)
    return _predict(sel, crops, means, model_path, thresh, "cpu")


def _predict(sel, crops, means, model_path, thresh, device):
    import torch
    model = _load(model_path, device)
    results: dict[str, PresenceResult] = {}
    # Keep borderline probabilities close to CPU FP32. Restore the caller's
    # precision settings even if a CUDA kernel fails.
    precision = (torch.backends.cudnn.flags(enabled=True, allow_tf32=False)
                 if device == "cuda" else nullcontext())
    with torch.no_grad(), precision:
        for i0 in range(0, len(crops), BATCH):
            batch = np.stack(crops[i0:i0 + BATCH]).astype(np.float32) / 255.0
            t = torch.from_numpy(batch.transpose(0, 3, 1, 2)).to(device)
            # flip-averaged prediction (presence is flip-invariant):
            # stabilizes borderline small parts
            prob = np.mean([
                torch.softmax(model(v), dim=1)[:, 1].cpu().numpy()
                for v in (t, t.flip(3), t.flip(2), t.flip(2).flip(3))],
                axis=0)
            for p, m, pp in zip(sel[i0:i0 + BATCH], means[i0:i0 + BATCH], prob):
                results[p.refdes] = PresenceResult(
                    part=p, bare_frac=float(1.0 - pp),
                    mean_rgb=tuple(float(v) for v in m),
                    present=bool(pp >= thresh))
    return results


def classify(full_rgb: np.ndarray, outline: Outline, parts: list[Part],
             side: str, photo_h: np.ndarray, photo_scale: float,
             model_path: str | None = None,
             thresh: float = 0.5) -> dict[str, PresenceResult]:
    """Presence verdict for every part of `side` from the full-res photo.

    `photo_h` / `photo_scale` as in presence.extract_roi. Returns the same
    result type as the color heuristic; `bare_frac` holds 1 - p(present).
    """
    sel = _select(outline, parts, side)
    margin = model_margin(model_path)
    rois = [extract_roi(full_rgb, p, outline, photo_h, photo_scale,
                        ppmm=PPMM, margin_mm=margin) for p in sel]
    return _run(sel, rois, side, model_path, thresh)


def classify_raster(raster: np.ndarray, ppmm: float, outline: Outline,
                    parts: list[Part], side: str,
                    model_path: str | None = None,
                    thresh: float = 0.5) -> dict[str, PresenceResult]:
    """Same as classify(), but from a (distortion-corrected) board raster."""
    from .distortion import extract_patch
    sel = _select(outline, parts, side)
    margin = model_margin(model_path)
    rois = [extract_patch(raster, outline, p, ppmm, margin_mm=margin)
            for p in sel]
    return _run(sel, rois, side, model_path, thresh)
