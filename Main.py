"""
Visible-watermark attack bench.

Batch mode works as before: every watermarker x every attack in one figure,
plus a PSNR/SSIM/MSE table. Live mode opens an editor where sliders change
the watermark in real time; the attacks run when you press "Run attacks", or
after every change with "Auto-run attacks" ticked.

Every watermarker is called as render(name, image, params) with a single
ProofWatermarks.Params object (text, opacity, clockwise angle, count, holes,
hole_size, seed, logo). The UI keeps plain values in a dict and turns them
into Params with make_params().

The live editor can load an optional logo/badge image. Watermarkers advertise
a logo slot only when they can use one:
    presets whose layer list contains "block"  -> logo replaces the block text
    "TS mark"                                  -> logo replaces the text, TS-style
    the three classic renderers                -> no slot; logo is ignored
When no logo is loaded, nothing extra is drawn.

    python main.py                     asks for everything, batch by default
    python main.py photo.jpg --live    straight into the live editor
    python main.py photo.jpg --batch   straight into batch mode
    python main.py photo.jpg --live --logo brand.png
"""
import os
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider, TextBox
from PIL import Image

from OmniMark import Watermarking as wm
from OmniMark import Measurers as ms
from OmniMark import Attack as atk
from OmniMark import ProofWatermarks as pwm

PREVIEW_SIDE = 900
MIN_FRAME_MS = 60
should_attack : bool

# ---------- helpers ----------

def ask(prompt, cast=str, default=None):
    try:
        raw = input(prompt).strip()
    except EOFError:
        raw = ""
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        print(f"  could not read {raw!r}, using {default}")
        return default


def pick_file(title="Choose image"):
    try:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()
        try:
            path = filedialog.askopenfilename(parent=root, title=title, filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.gif *.tif *.tiff"),
                ("All files", "*.*"),
            ])
        finally:
            root.destroy()
        return path or None
    except Exception:
        try:
            return input(f"{title} (path, empty to skip): ").strip() or None
        except EOFError:
            return None


def load_logo(path):
    if not path:
        return None, None
    try:
        img = Image.open(path)
        img.load()
        return img, Path(path).name
    except Exception as e:
        print(f"  could not load logo {path!r}: {type(e).__name__}: {e}")
        return None, None


def logo_slot(name):
    if name == "TS mark":
        return "logo"
    preset = wm.PRESETS.get(name)
    if preset and "block" in preset.get("layers", ()):
        return "logo"
    return None


def make_params(raw, name=None, logo=None):
    """Params for one watermarker from the UI's plain values.

    raw: dict with text, opacity, angle (clockwise degrees), count, holes,
    hole_size, seed. The logo is attached only when `name` has a logo slot.
    """
    use_logo = logo if (name is None or logo_slot(name)) else None
    return pwm.normalize_params({**raw, "text": raw.get("text") or "WATERMARK", "logo": use_logo})


def attack_ctx(raw, image):
    """Context dict the attacks expect (they still use rotation = counter-clockwise)."""
    return dict(text=raw["text"], opacity=raw["opacity"], rotation=-raw["angle"],
                amount=raw["count"], original=image)


def compare(a, b):
    try:
        return ms.compare(a, b)
    except Exception as e:
        print(f"[compare] {type(e).__name__}: {e}")
        return None


def format_metrics(m):
    if m is None:
        return "N/A"
    p = "inf" if math.isinf(m["PSNR(dB)"]) else f"{m['PSNR(dB)']:.2f}"
    return f"PSNR {p:>6} dB   SSIM {m['SSIM']:.4f}   MSE {m['MSE']:8.2f}"


# batch

def pick_watermarkers():
    names = list(wm.WATERMARKERS)
    print("\nWatermarkers:")
    for i, name in enumerate(names, 1):
        print(f"  {i:>2}. {name}")
    raw = ask("Run which, e.g. 1,4-6 [all]: ", str, "")
    if not raw:
        return names
    chosen = []
    try:
        for part in raw.split(","):
            a, _, b = part.strip().partition("-")
            chosen += [names[i - 1] for i in range(int(a), int(b or a) + 1) if 1 <= i <= len(names)]
    except ValueError:
        print("  could not read that, running all")
    return list(dict.fromkeys(chosen)) or names


def cell_size(image, nrows, max_height=13.0):
    aspect = image.height / image.width
    w, h = 3.2, 3.2 * aspect + 0.35
    if h * nrows > max_height:
        h = max_height / nrows
        w = max(1.2, (h - 0.35) / aspect)
    return w, h


def run_batch(image, raw, names, logo=None):
    rows = []
    ncols = 2 + len(atk.ATTACKS)
    cell_w, cell_h = cell_size(image, len(names))
    fig, axes = plt.subplots(len(names), ncols, figsize=(cell_w * ncols, cell_h * len(names)), squeeze=False)
    for r, wm_name in enumerate(names):
        marked, _ = wm.render(wm_name, image, make_params(raw, wm_name, logo))
        rows.append((wm_name, "watermark vs original", compare(image, marked)))
        panels = [("Original", image), (wm_name, marked)]

        ctx = attack_ctx(raw, image)
        for atk_name, atk_fn in atk.ATTACKS.items():
            try:
                attacked = atk_fn(marked, ctx)
            except Exception as e:
                print(f"[{atk_name}] raised {type(e).__name__}: {e}")
                attacked = None
            if attacked is None:
                rows.append((wm_name, f"{atk_name} vs original", None))
                rows.append((wm_name, f"{atk_name} vs watermarked", None))
                panels.append((f"{atk_name} (failed)", None))
                continue
            rows.append((wm_name, f"{atk_name} vs original", compare(image, attacked)))
            rows.append((wm_name, f"{atk_name} vs watermarked", compare(marked, attacked)))
            panels.append((atk_name, attacked))

        for c, (title, im) in enumerate(panels):
            axes[r][c].imshow(im if im is not None else np.full((10, 10, 3), 200, dtype=np.uint8))
            axes[r][c].set_title(title, fontsize=8)
            axes[r][c].axis("off")

    print(f"\n{'Watermark':<22}{'Comparison':<36}{'PSNR(dB)':>10}{'SSIM':>9}{'MSE':>11}")
    print("-" * 88)
    for wm_name, label, m in rows:
        if m is None:
            print(f"{wm_name:<22}{label:<36}{'N/A':>10}{'N/A':>9}{'N/A':>11}")
            continue
        p = "inf" if math.isinf(m["PSNR(dB)"]) else f"{m['PSNR(dB)']:.2f}"
        print(f"{wm_name:<22}{label:<36}{p:>10}{m['SSIM']:>9.4f}{m['MSE']:>11.2f}")

    print("\nReading the table:")
    print("  'watermark vs original' : visual cost of the watermark")
    print("  'attack vs original'    : how close the attacked image is to the clean one")
    print("  'attack vs watermarked' : how much the attack changed the image")
    print("  'N/A'                   : the attack failed")
    plt.tight_layout()
    plt.show()


# live editor

def _clamp(v, lo, hi):
    return max(lo, min(hi, v))
 
 
class LiveEditor:
    RESIZE_DEBOUNCE_MS = 120
 
    def __init__(self, image, path, raw, logo=None, should_attack=False, logo_name=None):
        self.full = image
        self.image = image.copy()
        self.image.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE), Image.LANCZOS)
        self.path = Path(path)
        self.names = list(wm.WATERMARKERS)
        self.name = self.names[0]
        text = raw["text"]
        self.text = text
        self.logo = logo
        self.logo_name = logo_name
        self.marked = self.mask = None
        self.wm_line = ""
        self.measured = False
        self.stale = True
        self.fs = 8.0
 
        n = 2 + len(atk.ATTACKS)
        self.fig = plt.figure(figsize=(max(11.0, 3.4 * min(n, 5)), 8.6))
        try:
            self.fig.canvas.manager.set_window_title("Watermark live editor")
        except AttributeError:
            pass
 
        # panel cache, so previews can be redrawn at a new size after a resize
        self.panels = [dict(img=None, title="", gray=False, color="black") for _ in range(n)]
        self.axes = [self.fig.add_axes([0, 0, 0.1, 0.1]) for _ in range(n)]
        self.status = self.fig.text(0.01, 0.4, "", family="monospace", va="top")
 
        # left: watermarkers
        self.ax_radio = self.fig.add_axes([0, 0, 0.1, 0.1])
        self.ax_radio.set_title("Watermarker", loc="left")
        self.radio = RadioButtons(self.ax_radio, self.names, active=0)
        self.radio.on_clicked(self._picked)
 
        # middle: sliders + text
        def slider(label, lo, hi, init, step=None):
            s = Slider(self.fig.add_axes([0, 0, 0.1, 0.03]), label, lo, hi,
                       valinit=min(hi, max(lo, init)), valstep=step)
            s.on_changed(self._changed)
            return s
 
        self.sliders = [
            slider("Opacity", 0, 1, raw["opacity"]),
            slider("Angle (cw)", -180, 180, raw["angle"], 1),
            slider("Amount", 1, 10, raw["count"], 1),
            slider("Holes", 0, 1, raw["holes"], 0.01),
            slider("Hole size", 0, 1, raw["hole_size"], 0.01),
            slider("Seed", 0, 99, 1, 1),
        ]
        (self.s_opacity, self.s_angle, self.s_count,
         self.s_holes, self.s_hole_size, self.s_seed) = self.sliders
        self.ax_text = self.fig.add_axes([0, 0, 0.1, 0.03])
        self.textbox = TextBox(self.ax_text, "Text ", initial=text)
        self.textbox.on_submit(self._text)
 
        # right: checks, buttons, logo
        self.ax_checks = self.fig.add_axes([0, 0, 0.1, 0.1])
        self.checks = CheckButtons(self.ax_checks, ["Show mask", "Auto-run attacks"], [False, False])
        self.checks.on_clicked(self._toggled)
        self.ax_run = self.fig.add_axes([0, 0, 0.1, 0.05])
        self.b_run = Button(self.ax_run, "Run attacks")
        self.b_run.on_clicked(lambda _e: self.run_attacks())
        self.ax_save = self.fig.add_axes([0, 0, 0.1, 0.05])
        self.b_save = Button(self.ax_save, "Save full size")
        self.b_save.on_clicked(lambda _e: self.save())
        self.ax_logo_btn = self.fig.add_axes([0, 0, 0.1, 0.05])
        self.b_logo = Button(self.ax_logo_btn, "Logo…")
        self.b_logo.on_clicked(lambda _e: self._load_logo())
        self.ax_clear = self.fig.add_axes([0, 0, 0.03, 0.05])
        self.b_clear_logo = Button(self.ax_clear, "×")
        self.b_clear_logo.on_clicked(lambda _e: self._clear_logo())
        self.ax_logo = self.fig.add_axes([0, 0, 0.1, 0.05])
 
        self.fig.canvas.mpl_connect("button_release_event", self._released)
        self.fig.canvas.mpl_connect("resize_event", self._on_resize)
 
        self._last_frame = 0.0
        self._pending = False
        self._timer = self.fig.canvas.new_timer(interval=MIN_FRAME_MS)
        self._timer.single_shot = True
        self._timer.add_callback(self._flush)
 
        self._resize_timer = self.fig.canvas.new_timer(interval=self.RESIZE_DEBOUNCE_MS)
        self._resize_timer.single_shot = True
        self._resize_timer.add_callback(self._relayout)
 
        self._layout()
        self._set_panel(0, self.image, "Original")
        self._refresh_logo()
        self.render()
        self.run_attacks()
 
    # ---------- responsive layout ----------
 
    def _layout(self):
        """Place every widget from the current window size (pixels, origin top-left)."""
        fig = self.fig
        W, H = (float(v) for v in (fig.get_size_inches() * fig.dpi))
        W, H = max(W, 300.0), max(H, 300.0)
        s = _clamp(min(W / 1300.0, H / 850.0), 0.75, 1.6)   # UI scale
        self.fs = 8.0 * s
        pt = fig.dpi / 72.0                                  # points -> pixels
        m = 10.0 * s
 
        def rect(x, y, w, h):
            return [x / W, 1 - (y + h) / H, max(w, 1) / W, max(h, 1) / H]
 
        # vertical budget
        n_lines = len(atk.ATTACKS) + 2
        status_h = n_lines * self.fs * 1.55 * pt
        ctrl_h = _clamp(0.34 * H, 190 * s, 300 * s)
        prev_h = max(0.25 * H, H - status_h - ctrl_h - 4 * m)
        status_y = 2 * m + prev_h
        ctrl_y = H - m - ctrl_h
 
        # preview grid: pick the column count that makes images biggest
        n = len(self.axes)
        aspect = self.image.height / self.image.width
        title_h = self.fs * 2.2 * pt
        gap = 6 * s
        avail_w = W - 2 * m
        best = None
        for cols in range(1, n + 1):
            rows = math.ceil(n / cols)
            cw, ch = avail_w / cols, prev_h / rows
            img_w = min(cw - gap, (ch - title_h - gap) / aspect)
            if best is None or img_w > best[0]:
                best = (img_w, cols, rows, cw, ch)
        img_w, cols, rows, cw, ch = best
        img_w = max(img_w, 20)
        img_h = img_w * aspect
        for i, ax in enumerate(self.axes):
            r, c = divmod(i, cols)
            # centre a short last row
            in_row = cols if r < rows - 1 else n - (rows - 1) * cols
            x0 = m + (avail_w - in_row * cw) / 2 + c * cw + (cw - img_w) / 2
            y0 = m + r * ch + title_h + (ch - title_h - img_h) / 2
            ax.set_position(rect(x0, y0, img_w, img_h))
 
        # status text
        self.status.set_position((m / W, 1 - status_y / H))
        self.status.set_fontsize(self.fs)
 
        # controls: three columns
        inner_w = W - 2 * m
        radio_w = 0.22 * inner_w
        mid_w = 0.40 * inner_w
        x_radio = m
        x_mid = x_radio + radio_w + 2 * m
        x_right = x_mid + mid_w + 2 * m
        right_w = W - m - x_right
 
        self.ax_radio.set_position(rect(x_radio, ctrl_y + 18 * s, radio_w, ctrl_h - 18 * s))
        self.ax_radio.title.set_fontsize(self.fs * 1.1)
        for lab in self.radio.labels:
            lab.set_fontsize(self.fs)
 
        label_w, val_w = 82 * s, 40 * s
        sl_w = max(mid_w - label_w - val_w, 40)
        rows_n = len(self.sliders) + 1
        rh = ctrl_h / (rows_n + 0.4)
        sh = rh * 0.62
        for i, sld in enumerate(self.sliders):
            sld.ax.set_position(rect(x_mid + label_w, ctrl_y + i * rh + (rh - sh) / 2, sl_w, sh))
            sld.label.set_fontsize(self.fs)
            sld.valtext.set_fontsize(self.fs)
        self.ax_text.set_position(rect(x_mid + label_w, ctrl_y + len(self.sliders) * rh + (rh - sh) / 2,
                                       sl_w + val_w * 0.8, sh))
        self.textbox.label.set_fontsize(self.fs)
        self.textbox.text_disp.set_fontsize(self.fs)
 
        # right column, stacked by fractions of the control height
        g = 0.03 * ctrl_h
        y = ctrl_y
        h_checks = 0.27 * ctrl_h
        self.ax_checks.set_position(rect(x_right, y, right_w, h_checks))
        for lab in self.checks.labels:
            lab.set_fontsize(self.fs)
        y += h_checks + g
        h_btn = 0.14 * ctrl_h
        for ax_btn, b in ((self.ax_run, self.b_run), (self.ax_save, self.b_save)):
            ax_btn.set_position(rect(x_right, y, right_w, h_btn))
            b.label.set_fontsize(self.fs)
            y += h_btn + g
        self.ax_logo_btn.set_position(rect(x_right, y, right_w * 0.78, h_btn))
        self.ax_clear.set_position(rect(x_right + right_w * 0.82, y, right_w * 0.18, h_btn))
        self.b_logo.label.set_fontsize(self.fs)
        self.b_clear_logo.label.set_fontsize(self.fs)
        y += h_btn + g
        self.ax_logo.set_position(rect(x_right, y, right_w, max(ctrl_y + ctrl_h - y, 10)))
 
    def _on_resize(self, _event):
        self._resize_timer.stop()
        self._resize_timer.start()
 
    def _relayout(self):
        self._layout()
        self._refresh_logo(draw=False)
        self._redraw_panels()
        self.fig.canvas.draw_idle()
 
    # ---------- panels ----------
 
    def _draw_panel(self, i):
        p, ax = self.panels[i], self.axes[i]
        ax.clear()
        ax.axis("off")
        if p["img"] is None:
            ax.imshow(np.full((10, 10, 3), 200, dtype=np.uint8))
        else:
            box = ax.get_window_extent()
            small = p["img"].copy()
            small.thumbnail((max(16, int(box.width)), max(16, int(box.height))), Image.BILINEAR)
            if p["gray"]:
                ax.imshow(small, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            else:
                ax.imshow(small, interpolation="nearest")
        ax.set_title(p["title"], fontsize=self.fs, color=p["color"])
 
    def _set_panel(self, i, img, title, gray=False, color="black"):
        self.panels[i] = dict(img=img, title=title, gray=gray, color=color)
        self._draw_panel(i)
 
    def _retitle(self, i, title, color):
        self.panels[i]["title"], self.panels[i]["color"] = title, color
        self.axes[i].set_title(title, fontsize=self.fs, color=color)
 
    def _redraw_panels(self):
        for i in range(len(self.axes)):
            self._draw_panel(i)
 
    # ---------- current widget values ----------
 
    @property
    def raw(self):
        return {"text": self.text, "opacity": float(self.s_opacity.val),
                "angle": float(self.s_angle.val), "count": int(self.s_count.val),
                "holes": float(self.s_holes.val), "hole_size": float(self.s_hole_size.val),
                "seed": int(self.s_seed.val)}
 
    @property
    def params(self):
        return make_params(self.raw, self.name, self.logo)
 
    @property
    def auto(self):
        return self.checks.get_status()[1]
 
    # ---------- logo widgets ----------
 
    def _refresh_logo(self, draw=True):
        slot = logo_slot(self.name)
        self.b_logo.label.set_text("Logo…")
        self.b_logo.ax.set_facecolor("#f5f5f5" if slot else "#ececec")
        self.b_clear_logo.set_active(self.logo is not None)
        self.ax_logo.clear()
        self.ax_logo.set_xticks([]); self.ax_logo.set_yticks([])
        self.ax_logo.set_frame_on(False)
        if self.logo is None:
            self.ax_logo.text(0.5, 0.5, "(no logo loaded)", ha="center", va="center",
                              fontsize=self.fs * 0.9, color="0.55", transform=self.ax_logo.transAxes)
        else:
            box = self.ax_logo.get_window_extent()
            thumb = self.logo.copy()
            thumb.thumbnail((max(16, int(box.width)), max(16, int(box.height))), Image.LANCZOS)
            if thumb.mode not in ("RGB", "RGBA"):
                thumb = thumb.convert("RGBA")
            self.ax_logo.imshow(thumb)
        if draw:
            self.fig.canvas.draw_idle()
 
    def _logo_line(self):
        slot = logo_slot(self.name)
        if self.logo is None:
            return "logo: none" + ("" if slot else " (this watermarker has no logo slot)")
        if slot is None:
            return f"logo: {self.logo_name} (ignored here: no slot)"
        return f"logo: {self.logo_name} -> {slot}"
 
    def _load_logo(self):
        path = pick_file("Choose a logo / badge image")
        if not path:
            return
        logo, name = load_logo(path)
        if logo is None:
            self._set_status([self.wm_line or "no watermark yet",
                              f"could not load: {Path(path).name}"])
            return
        self.logo, self.logo_name = logo, name
        self._refresh_logo()
        self.render()
        if self.auto:
            self.run_attacks()
 
    def _clear_logo(self):
        if self.logo is None:
            return
        self.logo = self.logo_name = None
        self._refresh_logo()
        self.render()
        if self.auto:
            self.run_attacks()
 
    # ---------- rendering ----------
 
    def _set_status(self, lines):
        self.status.set_text("\n".join(lines + [self._logo_line()]))
        self.fig.canvas.draw_idle()
 
    def _show_watermark(self, elapsed_ms=None):
        show_mask = self.checks.get_status()[0] and self.mask is not None
        title = self.name + (" - mask" if show_mask else "")
        if elapsed_ms is not None:
            title += f" ({elapsed_ms:.0f} ms)"
        self._set_panel(1, self.mask if show_mask else self.marked, title, gray=show_mask)
 
    def render(self, measure=True):
        start = time.perf_counter()
        try:
            self.marked, self.mask = wm.render(self.name, self.image, self.params)
            self.wm_line = ""
        except Exception as e:
            self.marked = self.mask = None
            self.wm_line = f"watermark failed: {type(e).__name__}: {e}"
        self._show_watermark((time.perf_counter() - start) * 1000)
        self.measured = self.marked is None
        self.stale = True
        for i, name in enumerate(atk.ATTACKS, start=2):
            self._retitle(i, f"{name} - press Run attacks", "0.55")
        if measure:
            self.measure()
        else:
            self._set_status([self.wm_line or "let go of the slider to measure"])
 
    def measure(self):
        if not self.measured:
            self.wm_line = f"{'watermark vs original':<36}{format_metrics(compare(self.image, self.marked))}"
            self.measured = True
        self._set_status([self.wm_line])
 
    def run_attacks(self):
        if self.marked is None:
            return
        self.measure()
        self._set_status([self.wm_line, "running attacks..."])
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        ctx = attack_ctx(self.raw, self.image)
        lines = [self.wm_line]
        for i, (atk_name, atk_fn) in enumerate(atk.ATTACKS.items(), start=2):
            start = time.perf_counter()
            try:
                attacked = atk_fn(self.marked, ctx)
            except Exception as e:
                print(f"[{atk_name}] raised {type(e).__name__}: {e}")
                attacked = None
            elapsed = (time.perf_counter() - start) * 1000
            if attacked is None:
                self._set_panel(i, None, f"{atk_name} (failed)")
                lines.append(f"{atk_name[:24] + ' vs original':<36}failed")
                continue
            self._set_panel(i, attacked, f"{atk_name} ({elapsed:.0f} ms)")
            lines.append(f"{atk_name[:24] + ' vs original':<36}{format_metrics(compare(self.image, attacked))}")
        self.stale = False
        self._set_status(lines)
 
    def save(self):
        marked, mask = wm.render(self.name, self.full, self.params)
        slug = "".join(c if c.isalnum() else "_" for c in self.name.lower())
        out = self.path.with_name(f"{self.path.stem}_{slug}.png")
        marked.save(out)
        mask.save(out.with_name(f"{out.stem}_mask.png"))
        print(f"Saved {out} and its mask")
        self._set_status([self.wm_line, f"saved {out.name} and {out.stem}_mask.png"])
 
    # ---------- widget callbacks ----------
 
    def _changed(self, _value):
        if (time.perf_counter() - self._last_frame) * 1000 >= MIN_FRAME_MS:
            self._pending = False
            self.render(measure=False)
            self._last_frame = time.perf_counter()
        else:
            self._pending = True
            self._timer.stop()
            self._timer.start()
 
    def _flush(self):
        if self._pending:
            self._pending = False
            self.render(measure=False)
            self._last_frame = time.perf_counter()
 
    def _picked(self, label):
        self.name = label
        self._refresh_logo()
        self.render()
 
    def _text(self, text):
        if text != self.text:
            self.text = text
            self.render()
            if self.auto and should_attack:
                self.run_attacks()
 
    def _toggled(self, label):
        if label == "Show mask":
            self._show_watermark()
            self.fig.canvas.draw_idle()
        elif self.auto and self.stale:
            self.run_attacks()
 
    def _released(self, event):
        if event.inaxes in self.axes:
            return
        self._flush()
        if not self.measured:
            self.measure()
        if self.auto and self.stale:
            self.run_attacks()
 
    def show(self):
        plt.show()
    
# ---------- CLI ----------

def parse_argv(argv):
    """Tiny parser: positional path plus --live/--batch/--logo PATH (or --logo=PATH)."""
    flags = {"live": False, "batch": False, "logo": None}
    positional = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--live":
            flags["live"] = True
        elif a == "--batch":
            flags["batch"] = True
        elif a == "--logo" and i + 1 < len(argv):
            flags["logo"] = argv[i + 1]; i += 1
        elif a.startswith("--logo="):
            flags["logo"] = a.split("=", 1)[1]
        elif not a.startswith("--"):
            positional.append(a)
        i += 1
    return positional, flags


def main():
    positional, flags = parse_argv(sys.argv[1:])
    path = positional[0] if positional else input("Enter image path: ").strip().strip('"')
    image = Image.open(path).convert("RGB")
    text = ask("Enter watermark: ", str, "")
    should_attack = ask("Should attack [Y]es [N]o: ", str, "Y") in {"Y", "y"}
    raw = {
        "text": text,
        "opacity": 0.8,
        "angle": 0.0,     # clockwise degrees
        "count": 3,       # "amount"
        "holes": 0.0,
        "hole_size": 0.0,
        "seed": None,
    }
    logo_path = ""#flags["logo"] or ask("Optional logo/badge image (empty to skip): ", str, "")
    logo, logo_name = load_logo(logo_path)

    if flags["live"]:
        live = True
    elif flags["batch"]:
        live = False
    else:
        live = "l"#ask("Mode - [b]atch table or [l]ive editor [b]: ", str, "l").lower().startswith("l")

    if should_attack:
        atk.prepare()


    if live:
        LiveEditor(image, path, raw, logo=logo, should_attack=should_attack, logo_name=logo_name).show()
    else:
        run_batch(image, raw, pick_watermarkers(), logo=logo)


if __name__ == "__main__":
    main()