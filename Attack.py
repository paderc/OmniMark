from __future__ import annotations

import hashlib
import importlib.util
import math
import time

import cv2
import numpy as np
import torch
from PIL import Image
from OmniMark import ColorUtils

from simple_lama_inpainting import SimpleLama

# ==============================================================================
# DEVICE / GLOBAL SETTINGS
# ==============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[torch] {torch.__version__} | cuda build: {torch.version.cuda} | using: {device}")
if device.type != "cuda":
    print("[torch] WARNING: running on CPU - LaMa will be slow.")

if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# Generative model (instruction-based editing). FLUX.2 [klein] 4B: Apache-2.0,
# 4-step distilled, ~13 GB VRAM with CPU offload. Needs a recent diffusers
# (`pip install -U diffusers transformers accelerate`).
GEN_MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
GEN_PROMPT = "Remove all watermarks. Restore the original ,white, e-commerce background."
GEN_STEPS = 2
GEN_MAX_MEGAPIXELS = 0.5
GEN_SEED = 0
GEN_ALLOW_CPU = False  # a 4B model on CPU takes minutes per image and 20+ GB RAM

# Where the LaMa attacks get their mask from:
#   "auto"       - generative change mask when the model is usable on CUDA, else classic
#   "generative" - always the generative change mask (errors if unavailable)
#   "classic"    - ColorUtils stroke detector (_detect_watermark_mask)
MASK_SOURCE = "auto"


# ==============================================================================
# PER-IMAGE CACHE (detection mask, generative edit, LaMa fill)
# ==============================================================================

def _image_cache(rgb: np.ndarray, ctx) -> dict:
    if not isinstance(ctx, dict):
        return {}
    key = f"{rgb.shape}:{hashlib.md5(rgb.tobytes()).hexdigest()}"
    if ctx.get("_wm_key") != key:
        for stale in ("_wm_det", "_wm_lama", "_wm_gen", "_wm_mask"):
            ctx.pop(stale, None)
        ctx["_wm_key"] = key
    return ctx


def _get_detection(rgb: np.ndarray, ctx, cache: dict | None = None):
    """(padded_mask_u8, stroke_width, stroke_mask_u8), computed once per image."""
    cache = _image_cache(rgb, ctx) if cache is None else cache
    if "_wm_det" not in cache:
        det = None
        if MASK_SOURCE == "generative" or (MASK_SOURCE == "auto" and _generative_usable()):
            try:
                det = _generative_detection(rgb, cache)
                if MASK_SOURCE == "auto" and not np.any(det[0]):
                    print("[mask] editor changed nothing; using classic detector")
                    det = None
            except Exception as e:
                if MASK_SOURCE == "generative":
                    raise
                print(f"[mask] generative mask failed ({e}); using classic detector")
        if det is None:
            det = _detect_watermark_mask(rgb, return_strokes=True)
        cache["_wm_det"] = det
    return cache["_wm_det"]


# ==============================================================================
# BASIC HELPERS / CLASSIC ATTACKS
# ==============================================================================

def _rgb_u8(image) -> np.ndarray:
    if isinstance(image, Image.Image):
        image = image.convert("RGB")
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Expected a PIL image or an RGB/RGBA/grayscale NumPy array.")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _odd_kernel(value: float, max_dim: int, minimum: int = 3) -> int:
    max_dim = int(max_dim)
    if max_dim < minimum:
        return 1
    upper = max_dim if max_dim % 2 else max_dim - 1
    value = max(minimum, int(round(value)))
    if value % 2 == 0:
        value += 1
    return min(value, upper)


def _feather(mask_u8: np.ndarray, sigma: float = 0.8) -> np.ndarray:
    alpha = (np.asarray(mask_u8) > 0).astype(np.float32)
    if sigma <= 0:
        return alpha
    return cv2.GaussianBlur(alpha, (0, 0), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REPLICATE).clip(0.0, 1.0)


def _detect_watermark_mask(rgb_u8: np.ndarray, kernel_fracs=(0.035, 0.05, 0.075),
                           max_cover: float = 0.35, min_cc_frac: float = 2e-5,
                           padding_scale: float = 1.1, return_strokes: bool = False):
    # return_strokes=True additionally returns the closed stroke mask before
    # padding (used by the AI attacks); the default return value is unchanged.
    rgb = _rgb_u8(rgb_u8)
    h, w = rgb.shape[:2]
    empty = np.zeros((h, w), dtype=np.uint8)
    if min(h, w) < 5:
        return (empty, 1.0, empty) if return_strokes else (empty, 1.0)

    def _collect(image: np.ndarray):
        masks, widths = [], []
        for frac in kernel_fracs:
            found, width_px = ColorUtils.detect_white_strokes(
                image, kernel_frac=float(frac), max_cover=float(max_cover),
                min_cc_frac=float(min_cc_frac))
            if found is None:
                found = empty.copy()
            found = np.asarray(found)
            if found.ndim == 3:
                found = cv2.cvtColor(found, cv2.COLOR_RGB2GRAY)
            if found.shape != (h, w):
                raise ValueError("ColorUtils.detect_white_strokes returned a mask with the wrong shape.")
            masks.append((found > 0).astype(np.uint8))
            widths.append(float(width_px) if width_px is not None else 1.0)
        stack = np.stack(masks, axis=0)
        votes = stack.sum(axis=0)
        middle = stack[len(stack) // 2] > 0
        consensus = votes >= 2
        return middle | consensus, middle, consensus, widths

    def _usable(m: np.ndarray) -> bool:
        cov = float(m.mean())
        return 1e-4 < cov <= max_cover

    combined, middle, consensus, widths = _collect(rgb)
    inv_combined, inv_middle, inv_consensus, inv_widths = _collect(255 - rgb)

    if not _usable(combined) and _usable(inv_combined):
        combined, middle, consensus, widths = inv_combined, inv_middle, inv_consensus, inv_widths

    if combined.mean() > max_cover:
        combined = consensus if consensus.any() and consensus.mean() <= max_cover else middle

    mask = combined.astype(np.uint8) * 255
    good_widths = [x for x in widths if np.isfinite(x) and x > 0]
    if not np.any(mask):
        width = max(1.0, float(np.median(good_widths or [1.0])))
        return (mask, width, mask) if return_strokes else (mask, width)

    stroke_width = max(1.0, float(np.median(good_widths or [2.0])))
    close_size = min(_odd_kernel(stroke_width * 1.1, min(h, w)), 7)

    if close_size >= 3:
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

    pad = int(np.clip(round(stroke_width * padding_scale), 1, 8))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    expanded = cv2.dilate(mask, dilate_kernel, iterations=1)

    if expanded.mean() / 255.0 > min(0.50, max_cover * 2.0):
        expanded = mask

    return (expanded, stroke_width, mask) if return_strokes else (expanded, stroke_width)


def _inpaint_feathered(rgb_u8: np.ndarray, mask_u8: np.ndarray,
                       radius: float = 5, feather: float = 0.8) -> np.ndarray:
    rgb = _rgb_u8(rgb_u8)
    mask = (np.asarray(mask_u8) > 0).astype(np.uint8) * 255
    if not np.any(mask):
        return rgb.copy()

    radius = max(1.0, float(radius))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    inpainted_bgr = cv2.inpaint(bgr, mask, radius, cv2.INPAINT_TELEA)
    inpainted = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)

    if feather <= 0:
        return inpainted

    alpha = _feather(mask, feather)[..., None]
    result = (1.0 - alpha) * rgb.astype(np.float32) + alpha * inpainted.astype(np.float32)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def attack_inpaint_blind(wm_image, passes: int = 2, radius: float | None = None,
                         feather: float = 0.8):
    img = _rgb_u8(wm_image)
    for _ in range(max(0, int(passes))):
        mask, stroke_width = _detect_watermark_mask(img)
        if not np.any(mask):
            break
        current_radius = (float(np.clip(round(stroke_width * 1.8), 3, 10))
                          if radius is None else max(1.0, float(radius)))
        img = _inpaint_feathered(img, mask, radius=current_radius, feather=feather)
    return Image.fromarray(img, mode="RGB")


def attack_unblend_hybrid(wm_image, inpaint_radius: float | None = None,
                          max_opacity: float = 0.5, feather: float = 0.8):
    rgb = _rgb_u8(wm_image)
    original = rgb.astype(np.float32)
    h, w = rgb.shape[:2]
    mask, stroke_width = _detect_watermark_mask(
        rgb, kernel_fracs=(0.025, 0.035, 0.05, 0.075), max_cover=0.40,
        min_cc_frac=5e-6, padding_scale=1.4)
    if not np.any(mask):
        return Image.fromarray(rgb, mode="RGB")

    radius = (float(np.clip(round(stroke_width * 1.8), 3, 10))
              if inpaint_radius is None else max(1.0, float(inpaint_radius)))
    max_opacity = float(np.clip(max_opacity, 0.10, 0.90))
    active = mask > 0

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    background_bgr = cv2.inpaint(bgr, mask, max(3.0, radius), cv2.INPAINT_TELEA)
    background = cv2.cvtColor(background_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    if active.any():
        wm_mean = float(original[active].mean())
        bg_mean = float(background[active].mean())
    else:
        wm_mean, bg_mean = 255.0, 0.0
    overlay_color = 255.0 if wm_mean >= bg_mean else 0.0

    direction = overlay_color - background
    delta = original - background
    numerator = np.sum(delta * direction, axis=2)
    denominator = np.sum(direction * direction, axis=2)
    alpha = np.divide(numerator, denominator, out=np.zeros((h, w), dtype=np.float32),
                      where=denominator > 16.0)
    alpha = np.clip(alpha, 0.0, 1.0)
    alpha[~active] = 0.0

    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.6)
    alpha[~active] = 0.0
    alpha = np.clip(alpha, 0.0, 1.0)

    safe_alpha = np.minimum(alpha, max_opacity)
    divisor = np.maximum(1.0 - safe_alpha, 1.0 - max_opacity)
    recovered = (original - overlay_color * safe_alpha[..., None]) / divisor[..., None]
    recovered = np.clip(recovered, 0.0, 255.0)

    start = max(0.0, max_opacity - 0.15)
    end = min(1.0, max_opacity + 0.10)
    t = np.clip((alpha - start) / max(end - start, 1e-6), 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    recovered = (1.0 - t[..., None]) * recovered + t[..., None] * background

    recovered[~active] = original[~active]

    if feather > 0:
        edge_alpha = _feather(mask, feather)[..., None]
        recovered = (1.0 - edge_alpha) * original + edge_alpha * recovered

    return Image.fromarray(np.clip(np.rint(recovered), 0, 255).astype(np.uint8), mode="RGB")


# ==============================================================================
# AI ATTACKS (LaMa)
# ==============================================================================
#
# Why LaMa stays: for a known mask of thin, text-like strokes, Big-LaMa is still
# the best quality-per-FLOP inpainter (one feed-forward pass, Fourier
# convolutions with an image-wide receptive field, trained on thin and thick
# masks). Diffusion inpainters cost 10-100x more and rewrite content; dedicated
# blind removers (SLBR, SplitNet, WDNet, DENet) need their own repos/weights and
# generalise poorly outside their synthetic training watermarks. Recent
# watermark-removal work builds on a LaMa backbone and adds the one thing
# inpainting ignores: the background still visible under a translucent mark.
# "AI (LaMa + Unblend)" does that without training (see _unblend_on_background).
#
# What was wrong with the previous LaMa variants:
#   * Guided:   LaMa zeroes every masked pixel before the network sees it
#               (input = image * (1 - mask)), so the Telea pre-fill was discarded.
#               It produced the same result as the plain attack at extra cost.
#   * Residual: re-ran the stroke detector on the cleaned image, where it picks up
#               natural edges and texture, then inpainted those too.
#   * Crop:     resampled every crop to a multiple of 8 (softening it) and
#               downscaled anything over 2048 px, blurring thin-stroke fills.

_lama_model = None


def _ensure_lama():
    global _lama_model
    if _lama_model is None:
        print("[LaMa] Loading model...")
        _lama_model = SimpleLama(device=device)
        if device.type == "cuda":
            _lama_model.model.to(device)
    return _lama_model


def _lama_forward(lama, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """One LaMa pass at native resolution.

    Mirror-pads to a multiple of 8 instead of resampling, crops the prediction
    back, and keeps every pixel outside the hole bit-exact.
    """
    h, w = rgb.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    img_p = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    msk_p = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    with torch.inference_mode():
        pred = lama(Image.fromarray(img_p), Image.fromarray(msk_p))
    pred = np.asarray(pred.convert("RGB"))
    if pred.shape[0] < h or pred.shape[1] < w:  # defensive: unexpected output size
        pred = cv2.resize(pred, (w + pw, h + ph), interpolation=cv2.INTER_CUBIC)
    pred = pred[:h, :w]
    hole = mask > 0
    out = rgb.copy()
    out[hole] = pred[hole]
    return out


def _spans(lo: int, hi: int, limit: int, tile: int, context: int, overlap: int):
    """Split [lo, hi) into (core0, core1, win0, win1) tuples along one axis.

    Cores partition [lo, hi); each window is its core plus surrounding context,
    clipped to the image and never longer than `tile`.
    """
    span = hi - lo
    if span + 2 * context <= tile:
        return [(lo, hi, max(0, lo - context), min(limit, hi + context))]
    step = max(8, tile - 2 * overlap)
    n = int(np.ceil(span / step))
    edges = np.linspace(lo, hi, n + 1).round().astype(int)
    return [(int(a), int(b), max(0, int(a) - overlap), min(limit, int(b) + overlap))
            for a, b in zip(edges[:-1], edges[1:])]


def _lama_inpaint(lama, rgb: np.ndarray, mask: np.ndarray, *, tile: int = 1024,
                  overlap: int = 128, min_context: int = 96) -> np.ndarray:
    """Native-resolution LaMa over arbitrary mask layouts.

    Nearby strokes are grouped (one word / one logo per group) and each group is
    inpainted inside a window with context around it. Groups bigger than a tile
    are processed tile by tile; each tile commits only its core, and later tiles
    see the committed pixels as known context, so there are no blend seams or
    double exposure in the overlaps.
    """
    out = rgb.copy()
    todo = mask > 0
    if not todo.any():
        return out
    h, w = todo.shape
    tile = max(256, int(tile) // 8 * 8)
    overlap = int(np.clip(overlap, 16, tile // 4))

    def plan(x, y, bw, bh):
        context = max(min_context, min(bw, bh) // 2)
        rows = _spans(y, y + bh, h, tile, context, overlap)
        cols = _spans(x, x + bw, w, tile, context, overlap)
        area = sum((r[3] - r[2]) * (c[3] - c[2]) for r in rows for c in cols)
        return rows, cols, area

    link = 150
    linked = cv2.dilate(todo.astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_RECT, (link, link)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(linked, connectivity=8)
    groups = [(k, *plan(*(int(v) for v in stats[k, :4]))) for k in range(1, n)]

    # Dense layouts (e.g. a watermark tiled over the whole image) make the
    # per-group windows overlap heavily; plain tiling of the union is cheaper.
    ys, xs = np.nonzero(todo)
    union = plan(int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1),
                 int(ys.max() - ys.min() + 1))
    if len(groups) > 1 and union[2] < sum(g[3] for g in groups):
        groups = [(0, *union)]

    for k, rows, cols, _ in groups:
        for cy0, cy1, wy0, wy1 in rows:
            for cx0, cx1, wx0, wx1 in cols:
                core = (slice(cy0, cy1), slice(cx0, cx1))
                commit = todo[core] if k == 0 else todo[core] & (labels[core] == k)
                if not commit.any():
                    continue
                win = (slice(wy0, wy1), slice(wx0, wx1))
                filled = _lama_forward(lama, out[win], todo[win].astype(np.uint8) * 255)
                oy, ox = cy0 - wy0, cx0 - wx0
                f_core = filled[oy:oy + (cy1 - cy0), ox:ox + (cx1 - cx0)]
                out[core][commit] = f_core[commit]
                todo[core][commit] = False
    return out


def _lama_fill(rgb: np.ndarray, mask: np.ndarray, *, tile: int,
               max_side: int | None) -> np.ndarray:
    """LaMa fill with optional global downscale and CUDA OOM back-off."""
    lama = _ensure_lama()
    h, w = rgb.shape[:2]
    while True:
        try:
            if max_side and max(h, w) > max_side:
                s = max_side / max(h, w)
                sw, sh = max(8, round(w * s)), max(8, round(h * s))
                small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
                smask = (cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA) > 0)
                sfill = _lama_inpaint(lama, small, smask.astype(np.uint8) * 255, tile=tile)
                up = cv2.resize(sfill, (w, h), interpolation=cv2.INTER_CUBIC)
                out = rgb.copy()
                hole = mask > 0
                out[hole] = up[hole]
                return out
            return _lama_inpaint(lama, rgb, mask, tile=tile)
        except RuntimeError as e:  # torch.cuda.OutOfMemoryError subclasses RuntimeError
            if "out of memory" not in str(e).lower() or tile <= 256:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            tile //= 2
            print(f"[LaMa] CUDA OOM - retrying with tile={tile}")


def _cached_lama_fill(rgb: np.ndarray, ctx, *, grow: int, tile: int,
                      max_side: int | None):
    """Returns (filled | None, mask_used, stroke_width, stroke_mask).

    Shared by both AI attacks, so running both on one image costs one LaMa pass.
    """
    cache = _image_cache(rgb, ctx)
    mask, stroke_width, strokes = _get_detection(rgb, ctx, cache)
    if not np.any(mask):
        return None, mask, stroke_width, strokes
    if grow > 0:  # swallow leftover anti-aliasing / JPEG ringing around the strokes
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        mask = cv2.dilate(mask, k)
    store = cache.setdefault("_wm_lama", {})
    key = (int(grow), int(tile), max_side)
    if key not in store:
        store[key] = _lama_fill(rgb, mask, tile=tile, max_side=max_side)
    return store[key], mask, stroke_width, strokes


_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def _smoothstep(x: float, lo: float, hi: float) -> float:
    t = float(np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _unblend_on_background(rgb: np.ndarray, background: np.ndarray, mask: np.ndarray,
                           strokes: np.ndarray | None = None, *,
                           opaque_lo: float = 0.60, opaque_hi: float = 0.85,
                           fit_tol: float = 0.12, max_bias: float = 16.0) -> np.ndarray:
    """Invert I = (1 - a) * B + a * c inside the mask, using the LaMa fill as B.

    The LaMa fill is used only to estimate a handful of parameters: one opacity
    `a` and one colour `c` for the whole watermark (true for ordinary overlaid
    text/logos; parts that don't fit get their own colour). Inside the strokes
    the background is then recovered from the image itself,
    I -> (I - a*c) / (1 - a), keeping the real texture instead of a
    hallucinated one. A second pass re-classifies uncertain pixels against a
    background rebuilt from the confidently recovered ones. Anti-aliased edges
    get a per-pixel opacity, untouched pixels inside the padded mask keep their
    original value, and opaque or badly-fitting parts fall back to the LaMa fill.
    """
    hole = mask > 0
    if not hole.any():
        return rgb.copy()
    ys, xs = np.nonzero(hole)
    box = (slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1))
    I = rgb[box].astype(np.float32)
    B = background[box].astype(np.float32)
    M = hole[box]

    # Spatial prior for the stroke interior: the detector's stroke mask before
    # padding. Pixels of the padded mask outside it keep their original value
    # unless they turn out to be part of an anti-aliased rim (see `edge` below).
    prior = M
    if strokes is not None:
        tight = (strokes[box] > 0) & M
        if tight.sum() >= 32:
            prior = tight

    def opacity(color, bg=B):
        """Per-pixel least-squares opacity of `color` over background `bg`."""
        cb = color - bg
        den = (cb * cb).sum(-1)
        ok = den > 64.0  # need |c - B| > 8 levels for a meaningful estimate
        a_pix = np.where(ok, ((I - bg) * cb).sum(-1) / np.maximum(den, 1e-6), 0.0)
        return a_pix.astype(np.float32), ok

    prior_f = prior.astype(np.float32)
    prior_w = cv2.GaussianBlur(prior_f, (0, 0), 1.2) + 1e-6

    def coverage(a_pix, a):
        # Relative opacity averaged over the stroke prior only (normalized
        # convolution), so stroke borders are not diluted by the padding band.
        return cv2.GaussianBlur((a_pix / max(a, 1e-3)) * prior_f, (0, 0), 1.2) / prior_w

    def interior(a_pix, ok, a):
        return prior & ok & (coverage(a_pix, a) >= 0.5)

    lighter = float(((I - B)[prior] @ _LUMA).mean()) >= 0.0
    color = np.full(3, 255.0 if lighter else 0.0, np.float32)
    a_pix, ok = opacity(color)
    vals = a_pix[prior & ok]
    top = float(np.percentile(vals, 90)) if vals.size >= 32 else 0.0
    if top <= 0.02:  # no measurable overlay relative to the LaMa background
        return background.copy()
    a = float(np.clip(np.median(vals[vals >= 0.5 * top]), 0.02, 0.98))

    # Alternate: interior pixels -> colour (mean-matched to LaMa) -> opacity (median).
    for _ in range(4):
        core = interior(a_pix, ok, a)
        if core.sum() < 32:
            break
        color = np.clip(((I[core] - (1.0 - a) * B[core]) / a).mean(0), 0.0, 255.0)
        a_pix, ok = opacity(color)
        sel = core & ok
        if sel.sum() < 32:
            break
        a = float(np.clip(np.median(a_pix[sel]), 0.02, 0.98))

    # Per-part check. The global (a, c) is preferred: with the right parameters
    # the inversion is exact whatever local bias the LaMa fill has. Parts that
    # do not fit it (another colour, an opaque piece) get their own colour,
    # mean-matched to LaMa, and are handed to LaMa if even that is implausible.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(M.astype(np.uint8), connectivity=8)
    core = interior(a_pix, ok, a)
    C = np.empty_like(I)
    C[:] = color
    valid = np.ones(n, bool)
    refit = 0
    for k in range(1, n):
        x, y, bw, bh = (int(v) for v in stats[k, :4])
        sub = (slice(y, y + bh), slice(x, x + bw))
        part = labels[sub] == k
        sel = part & prior[sub] & ok[sub]
        if sel.sum() < 24:
            continue
        a_k = a_pix[sub][sel]
        a_k = float(np.median(a_k[a_k >= 0.5 * float(np.percentile(a_k, 90))]))
        if abs(a_k - a) <= fit_tol:
            continue
        sel = part & core[sub]
        if sel.sum() < 24:
            sel = part & prior[sub]
        refit += 1
        raw = ((I[sub][sel] - (1.0 - a) * B[sub][sel]) / a).mean(0)
        ck = np.clip(raw, 0.0, 255.0)
        # Out-of-range colour: LaMa would need to be off by this many levels on
        # average for the translucent model to hold -> treat as model mismatch.
        implied_bias = float(np.abs(raw - ck).max()) * a / (1.0 - a)
        valid[k] = implied_bias <= max_bias
        C[sub][part] = ck

    def solve(bg):
        a_pix, ok = opacity(C, bg)
        s = coverage(a_pix, a)
        core = prior & ok & (s >= 0.5)
        near = cv2.dilate(core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        edge = near & ok & ~core & (a_pix >= 0.3 * a)  # anti-aliased rim
        A = np.zeros(M.shape, np.float32)
        A[core] = a
        rim = core & ~(cv2.erode(core.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        A[rim] = np.clip(a_pix[rim], 0.5 * a, a)
        A[edge] = np.clip(a_pix[edge], 0.0, a)
        A[~M] = 0.0
        R = np.clip((I - A[..., None] * C) / (1.0 - A[..., None]), 0.0, 255.0)
        return R, A, core, s

    R, A, core, s = solve(B)

    # Bootstrap: rebuild the local background from pixels that are now certain
    # (confident interior -> recovered value, untouched pixels -> original
    # value) and re-classify the rest against it. Much less dependent on how
    # good the LaMa fill is than the first pass.
    sure = (core & (s >= 0.75)) | (~prior & (A == 0))
    known = np.where(core[..., None], R, I) * sure[..., None]
    num = cv2.GaussianBlur(known, (0, 0), 2.0)
    den = cv2.GaussianBlur(sure.astype(np.float32), (0, 0), 2.0)[..., None]
    R, A, core, s = solve((num + 0.05 * B) / (den + 0.05))

    # Near-opaque marks: unblending only amplifies noise -> hand over to LaMa.
    weight = (1.0 - _smoothstep(a, opaque_lo, opaque_hi)) * valid[labels].astype(np.float32)
    weight[~M] = 1.0
    blended = B + weight[..., None] * (R - B)

    print(f"[LaMa+Unblend] opacity~{a:.2f} colour~{np.round(color).astype(int).tolist()} "
          f"unblend weight {1.0 - _smoothstep(a, opaque_lo, opaque_hi):.2f}, "
          f"parts: {n - 1}, refit {refit}, sent to LaMa {int((~valid[1:]).sum())}")

    out = rgb.copy()
    out[box] = np.where(M[..., None], np.clip(np.rint(blended), 0, 255), I).astype(np.uint8)
    return out


def attack_ai_simple_lama(wm_image, ctx=None, *, tile: int = 1024, grow: int = 1,
                          max_side: int | None = 1024):
    """LaMa inpainting of the detected mask at native resolution (tiled)."""
    rgb = _rgb_u8(wm_image)
    try:
        filled = _cached_lama_fill(rgb, ctx, grow=grow, tile=tile, max_side=max_side)[0]
    except Exception as e:
        print(f"[LaMa] Error: {e}")
        return Image.fromarray(rgb)
    return Image.fromarray(rgb if filled is None else filled)


def attack_ai_lama_unblend(wm_image, ctx=None, *, tile: int = 1024, grow: int = 1,
                           max_side: int | None = None, opaque_lo: float = 0.60,
                           opaque_hi: float = 0.85):
    """LaMa as a background prior + opacity/colour inversion for translucent marks.

    Recovers the real content under semi-transparent watermarks; degrades to the
    plain LaMa result for opaque ones. Reuses the LaMa fill cached in `ctx`.
    """
    rgb = _rgb_u8(wm_image)
    try:
        filled, mask, _, strokes = _cached_lama_fill(rgb, ctx, grow=grow, tile=tile,
                                                     max_side=max_side)
        if filled is None:
            return Image.fromarray(rgb)
        out = _unblend_on_background(rgb, filled, mask, strokes,
                                     opaque_lo=opaque_lo, opaque_hi=opaque_hi)
    except Exception as e:
        print(f"[LaMa+Unblend] Error: {e}")
        return Image.fromarray(rgb)
    return Image.fromarray(out)


# ==============================================================================
# GENERATIVE ATTACK (instruction-based editing, FLUX.2 [klein])
# ==============================================================================
#
# Blind detection is the hard part of visible-watermark removal: a mid-grey line
# at 80 % opacity looks like a leather highlight to any local, hand-made
# detector. An instruction-following editor understands "watermark" vs "photo"
# and removes lines, text, labels and logos in one pass. Its output is then
# used surgically:
#   1. align it to the input (editors can shift by a pixel or two),
#   2. remove its low-frequency colour drift,
#   3. take the pixels it changed as the watermark mask,
#   4. keep the original image everywhere else.
# The same mask drives the LaMa attacks, so all AI attacks share one model run.

_gen_pipe = None
_gen_error: str | None = None


def _generative_usable() -> bool:
    return (_gen_error is None and device.type == "cuda"
            and importlib.util.find_spec("diffusers") is not None)


def _ensure_gen():
    global _gen_pipe, _gen_error
    if _gen_pipe is not None:
        return _gen_pipe
    try:
        from diffusers import Flux2KleinPipeline
        dtype = (torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported()
                 else torch.float16 if device.type == "cuda" else torch.float32)
        print(f"[FLUX.2 klein] Loading {GEN_MODEL_ID} ...")
        pipe = Flux2KleinPipeline.from_pretrained(GEN_MODEL_ID, torch_dtype=dtype)

        if device.type == "cuda":
            total = torch.cuda.get_device_properties(0).total_memory
            if total < 20e9:
                pipe.enable_model_cpu_offload()   # needs `accelerate`; much faster than spilling
            else:
                pipe.to(device)
            for name in ("enable_vae_tiling",):   # optional memory savers, skip if missing
                fn = getattr(pipe, name, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass

        pipe.set_progress_bar_config(disable=True)
        _gen_pipe = pipe
        return pipe
    except Exception as e:
        _gen_error = str(e)
        raise


def _gen_size(h: int, w: int, max_mp: float, mult: int = 16) -> tuple[int, int]:
    s = min(1.0, math.sqrt(max_mp * 1e6 / float(h * w)))
    return (max(mult, int(round(h * s / mult)) * mult),
            max(mult, int(round(w * s / mult)) * mult))


def _align_to(src: np.ndarray, gen: np.ndarray) -> np.ndarray:
    """Undo a global sub-pixel/pixel shift of the edit relative to the input."""
    a = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor(gen, cv2.COLOR_RGB2GRAY).astype(np.float32)
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, win)
    limit = 0.03 * min(a.shape)
    if response < 0.05 or max(abs(dx), abs(dy)) < 0.25 or max(abs(dx), abs(dy)) > limit:
        return gen
    shift = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(gen, shift, (gen.shape[1], gen.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _change_mask(src: np.ndarray, gen: np.ndarray, *, t_hi: float = 60.0,
                 t_lo: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Pixels the editor really changed + the edit with its colour drift removed."""
    S = src.astype(np.float32)
    G = gen.astype(np.float32)
    H, W = S.shape[:2]
    sigma = max(4.0, 0.04 * min(H, W))
    # Low-frequency drift, estimated only where the edit left the image alone.
    calm = (np.abs(S - G).max(-1) < 24.0).astype(np.float32)
    calm = cv2.erode(calm, np.ones((5, 5), np.uint8))
    num = cv2.GaussianBlur((S - G) * calm[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(calm, (0, 0), sigma)[..., None]
    G = np.clip(G + num / np.maximum(den, 1e-3) * (den > 0.02), 0.0, 255.0)

    d = cv2.GaussianBlur(np.abs(S - G).max(-1), (0, 0), 0.8)
    weak = d > t_lo
    n, lab = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[d > t_hi])] = True  # hysteresis: weak pixels attached to strong ones
    keep[0] = False
    return keep[lab], G


def _generative_result(rgb: np.ndarray, cache: dict) -> dict:
    """Run (or fetch) the edit for this image: working-res src, edit, change mask."""
    store = cache.setdefault("_wm_gen", {})
    # ADDED 3.5 TO THE CACHE KEY SO IT FORCES A RE-RUN
    key = (GEN_MODEL_ID, GEN_PROMPT, GEN_STEPS, GEN_MAX_MEGAPIXELS, GEN_SEED, 3.5)
    if key in store:
        return store[key]
    pipe = _ensure_gen()
    h, w = rgb.shape[:2]
    H, W = _gen_size(h, w, GEN_MAX_MEGAPIXELS)
    interp = cv2.INTER_AREA if H * W < h * w else cv2.INTER_CUBIC
    src = cv2.resize(rgb, (W, H), interpolation=interp)

    gen_args = dict(image=Image.fromarray(src), prompt=GEN_PROMPT,
                    guidance_scale=1, num_inference_steps=GEN_STEPS,
                    generator=torch.Generator("cpu").manual_seed(GEN_SEED))

    with torch.inference_mode():
        try:
            out = pipe(**gen_args).images[0]
        except TypeError:
            out = pipe(**gen_args).images[0]

    gen = np.asarray(out.convert("RGB"))
    if gen.shape[:2] != (H, W):
        gen = cv2.resize(gen, (W, H), interpolation=cv2.INTER_CUBIC)
    mask, gen_fixed = _change_mask(src, gen)
    res = {"src": src, "gen": gen_fixed, "mask": mask, "coverage": float(mask.mean())}
    print(f"[FLUX.2 klein] {W}x{H}, changed {100 * res['coverage']:.1f}% of the image")
    store[key] = res
    return res


def _generative_detection(rgb: np.ndarray, cache: dict, max_cover: float = 0.6):
    """Full-resolution (padded_mask, stroke_width, stroke_mask) from the edit."""
    res = _generative_result(rgb, cache)
    if res["coverage"] > max_cover:
        raise RuntimeError(f"edit changed {100 * res['coverage']:.0f}% of the image")
    h, w = rgb.shape[:2]
    tight = cv2.resize(res["mask"].astype(np.float32), (w, h),
                       interpolation=cv2.INTER_LINEAR) > 0.5
    scale = max(h / res["mask"].shape[0], w / res["mask"].shape[1])
    pad = int(np.clip(math.ceil(scale) + 1, 2, 8))
    padded = cv2.dilate(tight.astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))
    dt = cv2.distanceTransform(tight.astype(np.uint8), cv2.DIST_L2, 3)
    stroke = float(2.0 * np.percentile(dt[tight], 75)) if tight.any() else 1.0
    return padded * 255, max(1.0, stroke), tight.astype(np.uint8) * 255


def attack_ai_generative(wm_image, ctx=None):
    """Instruction-based removal (FLUX.2 klein) composited onto the original pixels."""
    rgb = _rgb_u8(wm_image)
    if device.type != "cuda" and not GEN_ALLOW_CPU:
        return Image.fromarray(rgb)
    try:
        res = _generative_result(rgb, _image_cache(rgb, ctx))
    except Exception as e:
        print(f"[FLUX.2 klein] Error: {e}")
        return Image.fromarray(rgb)

    h, w = rgb.shape[:2]
    gen_full = cv2.resize(res["gen"], (w, h), interpolation=cv2.INTER_CUBIC)

    return Image.fromarray(np.clip(np.rint(gen_full), 0, 255).astype(np.uint8))


# ==============================================================================
# ATTACKS REGISTRY
# ==============================================================================
_ATTACKS_RAW = {
    #"Inpaint (blind)":     lambda wm, ctx: attack_inpaint_blind(wm),
    #"Unblend":             lambda wm, ctx: attack_unblend_hybrid(wm),
    #"AI (LaMa)":           lambda wm, ctx: attack_ai_simple_lama(wm, ctx),
    #"AI (LaMa + Unblend)": lambda wm, ctx: attack_ai_lama_unblend(wm, ctx),
}

if importlib.util.find_spec("diffusers") is not None:
    _ATTACKS_RAW["AI (FLUX.2 klein)"] = lambda wm, ctx: attack_ai_generative(wm, ctx)
else:
    print("[FLUX.2 klein] diffusers not installed")


def _timed(name, fn):
    def wrapper(wm, ctx):
        t0 = time.perf_counter()
        out = fn(wm, ctx)
        print(f"[time] {name}: {time.perf_counter() - t0:.1f}s")
        return out
    return wrapper


ATTACKS = {k: _timed(k, v) for k, v in _ATTACKS_RAW.items()}


def prepare(only=None):
    """Warm up any models this process will use. Safe to call multiple times.

    Cheap when the model isn't installed or isn't usable on this machine; loud
    when a load fails so the caller can decide what to do.
    """
    names = list(ATTACKS) if only is None else list(only)
    if "AI (FLUX.2 klein)" in names and _generative_usable():
        try:
            _ensure_gen()
        except Exception as e:
            print(f"[FLUX.2 klein] prepare failed: {e}")