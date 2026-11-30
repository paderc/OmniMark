"""
Simple parameter sweep: watermark -> attack -> measure -> scoreboard.

    test_folder/
        scoreboard.csv      top 10 runs by restoration score
        summary.csv         mean restoration per variant (all images)
        <variant>/<image_index>/<combo>/
            wm_image.png, attacked.png, params.json, metrics.json

Variants (ProofWatermarks has a single renderer; a variant is a layer preset):
    mark    block layer only (a single or tiled text mark)
    proof   all layers: pattern + banner + block + caption

Restoration score = (SSIM(orig, attacked) - SSIM(orig, watermarked))
                    -----------------------------------------------
                             (1 - SSIM(orig, watermarked))

    1.0  = attack fully restored the original
    0.0  = attack left the watermarked image unchanged vs original
    <0   = attack made the image look worse than the watermarked version

Usage:  python -m OmniMark.Test <image_folder> "<watermark text>"
"""
import csv
import itertools
import json
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

from . import Attack as atk
from . import Measurers as ms
from . import ProofWatermarks as pw

OPACITY_OPTIONS = [0.33, 0.66, 1]
SCALE_OPTIONS = [0.3, 0.6, 1]
COLOR_OPTIONS = ["#ffffff", "#000000", "#7F7F7F", "#ADD8E6"]
ANGLE_OPTIONS = [0, -30]
MODE_OPTIONS = ["single", "tile"]
SPACING_OPTIONS = [0.5, 3]       # tile mode only
STAGGER_OPTIONS = [True, False]  # tile mode only
PATTERN_OPTIONS = list(pw.PATTERNS)  # "proof" variant only

# variant name -> value of the "layers" parameter
VARIANTS = {
    "mark": "block",
    "proof": ",".join(pw.LAYERS),
}

ATTEMPTS_PER_IMAGE = 1
TOP = 10
MIN_WM_DAMAGE = 0.02
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def clear_and_make(folder_name: str):
    if os.path.exists(folder_name):
        shutil.rmtree(folder_name)
    os.makedirs(folder_name)


def combos(variant: str, wm_text: str):
    """All parameter dicts for one variant."""
    out = []
    for mode in MODE_OPTIONS:
        axes = {"opacity": OPACITY_OPTIONS, "scale": SCALE_OPTIONS,
                "color": COLOR_OPTIONS, "angle": ANGLE_OPTIONS}
        if variant == "proof":
            axes["pattern"] = PATTERN_OPTIONS
        if mode == "tile":
            axes["spacing"] = SPACING_OPTIONS
            axes["stagger"] = STAGGER_OPTIONS
        for values in itertools.product(*axes.values()):
            out.append({"text": wm_text, "layers": VARIANTS[variant], "mode": mode,
                        "position": "center", "shadow": False,
                        **dict(zip(axes, values))})
    return out


def compare(a, b):
    try:
        return {k: float(v) for k, v in ms.compare(a, b).items()}
    except Exception as e:
        print(f"  compare failed: {e}")
        return None


def restoration_score(ssim_wm_vs_orig, ssim_atk_vs_orig):
    """How much of the watermark's damage the attack undid (0..1, can be <0)."""
    damage = 1.0 - ssim_wm_vs_orig
    if damage < MIN_WM_DAMAGE:
        return None  # watermark barely changed the image - nothing to restore
    return (ssim_atk_vs_orig - ssim_wm_vs_orig) / damage


def test(image_folder: str, wm_text: str, main_folder: str = "test_folder"):
    images = sorted(p for p in Path(image_folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"No images found in {image_folder}")
    print(f"{len(images)} image(s) found")

    i = 0
    while os.path.exists(main_folder + "_" + str(i)):
        i += 1
    main_folder = main_folder + "_" + str(i)
    os.makedirs(main_folder)

    atk.prepare()

    # Sample ATTEMPTS_PER_IMAGE jobs per image, so every image is exercised equally
    # regardless of how many images you pass in.
    rng = random.Random(0)
    jobs = []
    for img_idx in range(len(images)):
        image_jobs = [(img_idx, variant, params)
                      for variant in VARIANTS
                      for params in combos(variant, wm_text)]
        rng.shuffle(image_jobs)
        jobs.extend(image_jobs[:ATTEMPTS_PER_IMAGE])
    jobs.sort(key=lambda j: (j[1], j[0]))
    print(f"{len(jobs)} attempts total "
          f"({ATTEMPTS_PER_IMAGE}/image x {len(images)} images)")

    counters = {}
    results = []
    per_variant_scores = defaultdict(list)

    for img_idx, variant, params in jobs:
        image = Image.open(images[img_idx]).convert("RGB")
        key = (variant, img_idx)
        counters[key] = counters.get(key, -1) + 1
        folder = Path(main_folder) / variant / str(img_idx) / str(counters[key])
        folder.mkdir(parents=True)
        print(f"[{variant}/{img_idx}/{counters[key]}]")

        try:
            marked, _ = pw.watermark_image(image, params)
            marked = marked.convert("RGB")
            marked.save(folder / "wm_image.png")
            with open(folder / "params.json", "w") as f:
                json.dump({"variant": variant, "image": images[img_idx].name, "params": params},
                          f, indent=2)

            (attack_name, attack_fn), = atk.ATTACKS.items()  # the one attack
            ctx = dict(text=wm_text, opacity=params["opacity"], rotation=-params["angle"],
                       amount=1, original=image)
            attacked = attack_fn(marked, ctx).convert("RGB")
            attacked.save(folder / "attacked.png")
        except Exception as e:
            print(f"  failed: {type(e).__name__}: {e}")
            continue

        # Need three SSIMs: (orig, wm) [damage], (orig, attacked) [residual damage],
        # and (wm, attacked) [how much attack altered the marked image].
        metrics = {
            "wm_vs_original":  compare(image,  marked),
            "vs_original":     compare(image,  attacked),
            "vs_watermarked":  compare(marked, attacked),
        }
        with open(folder / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

        if metrics["wm_vs_original"] and metrics["vs_original"]:
            ssim_wm  = metrics["wm_vs_original"]["SSIM"]
            ssim_atk = metrics["vs_original"]["SSIM"]
            score = restoration_score(ssim_wm, ssim_atk)
            if score is not None:
                per_variant_scores[variant].append(score)
                results.append({
                    "variant": variant, "img_idx": img_idx, "folder": folder.name,
                    "restoration": score, "ssim_wm": ssim_wm, "ssim_atk": ssim_atk,
                    "psnr": metrics["vs_original"]["PSNR(dB)"],
                    "mse":  metrics["vs_original"]["MSE"],
                })

    # ---- Scoreboard: top runs by restoration score ------------------------
    results.sort(key=lambda r: r["restoration"], reverse=True)
    with open(Path(main_folder) / "scoreboard.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "variant", "image", "folder",
                    "restoration", "SSIM(wm,orig)", "SSIM(attacked,orig)",
                    "PSNR(dB)", "MSE"])
        for rank, r in enumerate(results[:TOP], 1):
            w.writerow([rank, r["variant"], r["img_idx"], r["folder"],
                        f"{r['restoration']:.4f}",
                        f"{r['ssim_wm']:.4f}", f"{r['ssim_atk']:.4f}",
                        f"{r['psnr']:.2f}", f"{r['mse']:.6f}"])
            print(f"{rank:>2}. {r['variant']}/{r['img_idx']}/{r['folder']}  "
                  f"restoration={r['restoration']:.4f}  "
                  f"SSIM(wm,orig)={r['ssim_wm']:.4f}  "
                  f"SSIM(attacked,orig)={r['ssim_atk']:.4f}")

    # ---- Summary: mean restoration per variant (useful for multi-image) ---
    if per_variant_scores:
        with open(Path(main_folder) / "summary.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["variant", "n_runs", "mean_restoration"])
            for variant, scores in sorted(
                    per_variant_scores.items(),
                    key=lambda kv: sum(kv[1]) / len(kv[1]), reverse=True):
                mean = sum(scores) / len(scores)
                w.writerow([variant, len(scores), f"{mean:.4f}"])
                print(f"  summary: {variant:<10} mean restoration={mean:.4f} "
                      f"(n={len(scores)})")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    test(sys.argv[1], sys.argv[2])