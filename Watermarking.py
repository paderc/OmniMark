from __future__ import annotations

import functools
import math
import random
from dataclasses import replace
from itertools import cycle
from typing import Any, Callable, Mapping

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw

from . import ColorUtils, TextUtils
from . import ProofWatermarks as pw
from .ProofWatermarks import Params

# Every renderer takes (image, params) and returns (watermarked, mask).
# `params` is a ProofWatermarks.Params (a plain dict is accepted and normalised).
# Angle is clockwise degrees; `count` is the density ("amount").
ParamsLike = "Params | Mapping[str, Any]"
Renderer = Callable[[Image.Image, ParamsLike], "tuple[Image.Image, Image.Image]"]


# ---------- shared helpers ----------

def _rng(seed: int | None):
    """random.Random(seed), or the global `random` module when unseeded (as before)."""
    return random if seed is None else random.Random(seed)


def _centre(w: int, h: int) -> tuple[float, float, float, float]:
    return (w / 4, h / 4, 3 * w / 4, 3 * h / 4)


def _median_for_region(
    image: Image.Image,
    region: tuple[float, float, float, float],
    randomize: bool = False,
    jitter: int = 60,
    invert: bool | None = None,
    rng=random,
) -> tuple[int, int, int]:
    cropped = image.crop(region)
    pixels = np.array(cropped)
    median_color = np.median(pixels.reshape(-1, 3), axis=0).astype(int)

    if not randomize:
        return tuple(median_color)

    r, g, b = (int(c) for c in median_color)
    gray = int(round(0.299 * r + 0.587 * g + 0.114 * b))
    value = gray + rng.randint(-int(jitter), int(jitter))

    if invert is None:
        invert = rng.random() < 0.5
    if invert:
        value = 255 - value

    value = max(0, min(255, value))
    return (value, value, value)


def _compose(base: Image.Image, mask: Image.Image, rgb, p: Params) -> tuple[Image.Image, Image.Image]:
    """Paint `mask` in `rgb` at `p.opacity` over `base`, punching holes first."""
    overlay = Image.new("RGBA", base.size, (*rgb, 0))
    overlay.putalpha(mask.point(lambda v: round(v * p.opacity)))
    if p.holes > 0:
        overlay = pw.punch_holes(overlay, p)
    marked = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    return marked, overlay.getchannel("A")


def _screen(mask: Image.Image, patch: Image.Image, x: int, y: int) -> None:
    """Merge `patch` into `mask` at (x, y) like alpha-over"""
    W, H = mask.size
    l, t, r, b = max(0, x), max(0, y), min(W, x + patch.width), min(H, y + patch.height)
    if r <= l or b <= t:
        return
    region = mask.crop((l, t, r, b))
    mask.paste(ImageChops.screen(region, patch.crop((l - x, t - y, r - x, b - y))), (l, t))


def _stamp_text(mask: Image.Image, text: str, font, cx: float, cy: float, angle: float) -> None:
    """Draw `text` centred on (cx, cy), rotated counter-clockwise around that point.
    """
    if not text:
        return
    l, t, r, b = font.getbbox(text, anchor="mm")
    R = math.ceil(math.hypot(max(-l, r), max(-t, b))) + 2
    fx, fy = cx - math.floor(cx), cy - math.floor(cy)
    patch = Image.new("L", (2 * R + 1, 2 * R + 1), 0)
    ImageDraw.Draw(patch).text((R + fx, R + fy), text, fill=255, anchor="mm", font=font)
    patch = patch.rotate(angle, resample=Image.BICUBIC, center=(R + fx, R + fy))
    _screen(mask, patch, math.floor(cx) - R, math.floor(cy) - R)


# holes

def hole_maker(wm_image: Image.Image, params: ParamsLike) -> Image.Image:
    """Punch little holes into watermark text so pattern-matching attacks miss it.

    Uses params.holes, params.hole_size and params.seed.
    """
    p = pw.normalize_params(params)
    if wm_image.mode in ("L", "1", "LA", "RGBA"):
        source = wm_image.convert("RGBA" if wm_image.mode in ("LA", "RGBA") else "L")
        return pw.punch_holes(source, p)

    from .Attack import _detect_strokes  # imported here: Attack may import this module
    rgb = np.array(ColorUtils._to_rgb(wm_image))
    mask, _ = _detect_strokes(rgb)
    strokes = (np.asarray(mask) > 0).astype(np.uint8) * 255
    holes = pw.hole_mask(strokes, p)[..., None]
    background = cv2.medianBlur(rgb, 21).astype(np.float32)
    out = rgb.astype(np.float32) * (1 - holes) + background * holes
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

# Each preset is a set of Params field overrides (already in normalised form).
PRESETS: dict[str, dict[str, Any]] = {
    "Event proof": {"pattern": ("cross",), "layers": ("pattern", "banner", "block", "caption")},
    "Stock lattice": {"pattern": ("lattice",), "layers": ("pattern", "block", "caption")},
    "Stock band": {"pattern": ("band",), "layers": ("pattern", "block", "caption")},
    "Diagonal rows": {"pattern": ("rows",), "layers": ("pattern", "caption")},
    "Wave lines": {"pattern": ("waves",), "layers": ("pattern", "block")},
    "Border frame": {"pattern": ("frame",), "layers": ("pattern", "block")},
}


def _contrast_color(image: Image.Image) -> str:
    """Black on bright images, white on dark ones (median of the whole frame)."""
    grey = np.asarray(ColorUtils._to_rgb(image).convert("L").resize((64, 64)))
    return "#000000" if float(np.median(grey)) > 140 else "#ffffff"


def params_for(name: str, image: Image.Image, params: ParamsLike) -> "tuple[Params, str] | None":
    """(Params, method) that ProofWatermarks uses for a preset; None for the classic three.

    The preset overrides pattern/layers/count and sets a contrast colour chosen
    from the image; everything else (text, logo, opacity, angle, holes, ...) is
    taken from `params`. Pass the result to ProofWatermarks.watermark_image().
    """
    p = pw.normalize_params(params)
    amount = p.count or 3
    p = replace(p, color=_contrast_color(image))
    if name in PRESETS:
        return replace(p, count=min(50, amount), **PRESETS[name]), "proof"
    if name == "TS mark":
        if amount > 1:
            p = replace(p, mode="tile", scale=min(1.0, max(0.05, 0.9 / amount)))
        return p, "mark"
    return None


def _preset(name: str) -> Renderer:
    def render_preset(image, params):
        p, method = params_for(name, image, params)
        marked, mask = pw.watermark_image(ColorUtils._to_rgb(image), p, method)
        return marked.convert("RGB"), mask
    render_preset.__name__ = "render_" + name.lower().replace(" ", "_")
    return render_preset


# registry

RENDERERS: dict[str, Renderer] = {
    **{name: _preset(name) for name in PRESETS},
    "TS mark": _preset("TS mark"),
}


def _image_only(fn: Renderer) -> Callable[..., Image.Image]:
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)[0]
    return wrapper

WATERMARKERS: dict[str, Callable[..., Image.Image]] = {name: _image_only(fn) for name, fn in RENDERERS.items()}


def mask_from_difference(original: Image.Image, marked: Image.Image, threshold: int = 6) -> Image.Image:
    """Approximate watermark mask for watermarkers that do not report one."""
    a = np.asarray(ColorUtils._to_rgb(original), np.int16)
    b = np.asarray(ColorUtils._to_rgb(marked), np.int16)
    return Image.fromarray(np.where(np.abs(a - b).max(axis=2) > threshold, 255, 0).astype(np.uint8))


def render(name: str, image: Image.Image, params: ParamsLike) -> tuple[Image.Image, Image.Image]:
    """(watermarked, mask) for any registry entry; entries added elsewhere get an estimated mask."""
    params = pw.normalize_params(params)
    if name in RENDERERS:
        return RENDERERS[name](image, params)
    marked = WATERMARKERS[name](image, params)
    return marked, mask_from_difference(image, marked)