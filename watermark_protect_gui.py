from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageFont, ImageTk

try:
    import numpy as np
except ImportError:
    np = None

SETTINGS_PATH = Path(__file__).with_name("watermark_tool_settings.json")


@dataclass
class WatermarkConfig:
    text: str = "SAMPLE"
    font_percent: float = 4.0
    opacity: int = 86
    density: float = 1.0
    angle_range: float = 35.0
    jitter: float = 0.32
    chroma_strength: float = 0.75
    micro_contrast_strength: float = 0.45
    seed: int = 42
    adaptive_contrast: bool = True


def _load_font(pixel_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "arial.ttf",
        "segoeui.ttf",
        "tahoma.ttf",
        "DejaVuSans.ttf",
    ]
    for font_name in candidates:
        try:
            return ImageFont.truetype(font_name, size=max(10, pixel_size))
        except OSError:
            continue
    return ImageFont.load_default()


def _rotate_and_scale(img: Image.Image, angle: float, scale: float) -> Image.Image:
    if abs(scale - 1.0) > 1e-6:
        w, h = img.size
        nw = max(2, int(w * scale))
        nh = max(2, int(h * scale))
        img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    return img.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)


def _rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.stack((y, cb, cr), axis=-1)


def _ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1] - 128.0
    cr = ycbcr[..., 2] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    rgb = np.stack((r, g, b), axis=-1)
    return np.clip(rgb, 0, 255)


def _render_text_mark(text: str, font: ImageFont.ImageFont, alpha: int, fg: tuple[int, int, int]) -> Image.Image:
    scratch = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    draw = ImageDraw.Draw(scratch)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = max(2, bbox[2] - bbox[0])
    th = max(2, bbox[3] - bbox[1])
    pad = max(8, int(max(tw, th) * 0.16))

    mark = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
    d2 = ImageDraw.Draw(mark)
    # Light shadow improves readability while preserving scene context.
    d2.text((pad + 1, pad + 1), text, font=font, fill=(0, 0, 0, min(110, alpha)))
    d2.text((pad, pad), text, font=font, fill=(fg[0], fg[1], fg[2], alpha))
    return mark


def _render_logo_mark(logo: Image.Image, alpha: int) -> Image.Image:
    logo = logo.convert("RGBA")
    if np is None:
        a = logo.getchannel("A").point(lambda p: int(max(0, min(255, p * (alpha / 255.0)))))
        logo.putalpha(a)
        return logo
    rgba = np.array(logo).astype(np.float32)
    rgba[..., 3] = np.clip(rgba[..., 3] * (alpha / 255.0), 0, 255)
    return Image.fromarray(rgba.astype(np.uint8), mode="RGBA")


def apply_protective_watermark(
    image: Image.Image,
    cfg: WatermarkConfig,
    logo: Image.Image | None = None,
) -> Image.Image:
    base_rgb = image.convert("RGB")
    w, h = base_rgb.size
    min_dim = max(300, min(w, h))
    rng = random.Random(cfg.seed)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if np is not None:
        base_np = np.array(base_rgb, dtype=np.float32)
        gray = 0.299 * base_np[..., 0] + 0.587 * base_np[..., 1] + 0.114 * base_np[..., 2]
    else:
        gray = base_rgb.convert("L")

    font_px = int(min_dim * (cfg.font_percent / 100.0))
    font = _load_font(font_px)
    probe = _render_text_mark(cfg.text, font, max(1, cfg.opacity), (255, 255, 255)) if logo is None else _render_logo_mark(logo, max(1, cfg.opacity))
    pw, ph = probe.size

    base_step = max(60, int(max(pw, ph) * (1.55 / max(0.25, cfg.density))))

    for gy in range(-base_step, h + base_step, base_step):
        for gx in range(-base_step, w + base_step, base_step):
            jx = int(rng.uniform(-cfg.jitter, cfg.jitter) * base_step)
            jy = int(rng.uniform(-cfg.jitter, cfg.jitter) * base_step)
            cx = gx + jx
            cy = gy + jy
            if cx < -pw or cy < -ph or cx >= w or cy >= h:
                continue

            sample_x = min(w - 1, max(0, cx))
            sample_y = min(h - 1, max(0, cy))
            if np is not None:
                lum = float(gray[sample_y, sample_x])
            else:
                lum = float(gray.getpixel((sample_x, sample_y)))

            if cfg.adaptive_contrast:
                if lum > 148:
                    fg = (15, 15, 15)
                else:
                    fg = (245, 245, 245)
            else:
                fg = (235, 235, 235)

            local_alpha = int(max(16, min(220, cfg.opacity * rng.uniform(0.72, 1.28))))
            angle = rng.uniform(-cfg.angle_range, cfg.angle_range)
            scale = rng.uniform(0.82, 1.22)

            if logo is None:
                mark = _render_text_mark(cfg.text, font, local_alpha, fg)
            else:
                mark = _render_logo_mark(logo, local_alpha)
            mark = _rotate_and_scale(mark, angle=angle, scale=scale)

            px = cx - mark.size[0] // 2
            py = cy - mark.size[1] // 2
            overlay.alpha_composite(mark, (px, py))

    composed = Image.alpha_composite(base_rgb.convert("RGBA"), overlay).convert("RGB")

    if np is not None and (cfg.chroma_strength > 0.0 or cfg.micro_contrast_strength > 0.0):
        comp_np = np.array(composed, dtype=np.float32)
        ycbcr = _rgb_to_ycbcr(comp_np)

        overlay_alpha = np.array(overlay.split()[3], dtype=np.float32) / 255.0
        if overlay_alpha.max() > 0:
            overlay_alpha = overlay_alpha / max(1e-6, overlay_alpha.max())

        noise = np.random.default_rng(cfg.seed).normal(0.0, 1.0, size=(h, w)).astype(np.float32)
        noise = noise / max(1e-6, float(noise.std()))

        wm_pattern = 0.78 * overlay_alpha + 0.22 * noise
        wm_pattern = np.clip(wm_pattern, -1.2, 1.2)

        if cfg.chroma_strength > 0.0:
            chroma_delta = wm_pattern * (cfg.chroma_strength * 7.0)
            ycbcr[..., 1] = np.clip(ycbcr[..., 1] + chroma_delta, 0, 255)
            ycbcr[..., 2] = np.clip(ycbcr[..., 2] - 0.86 * chroma_delta, 0, 255)

        if cfg.micro_contrast_strength > 0.0:
            micro = (wm_pattern - wm_pattern.mean()) * (cfg.micro_contrast_strength * 2.8)
            ycbcr[..., 0] = np.clip(ycbcr[..., 0] + micro, 0, 255)

        protected = _ycbcr_to_rgb(ycbcr).astype(np.uint8)
        composed = Image.fromarray(protected, mode="RGB")

    return composed


class WatermarkApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Protective Watermark Tool")
        self.root.geometry("1320x860")
        self.root.minsize(980, 620)

        self.src_image: Image.Image | None = None
        self.logo_image: Image.Image | None = None
        self.logo_path: str = ""
        self.result_image: Image.Image | None = None
        self.preview_tk: ImageTk.PhotoImage | None = None
        self.preview_source_image: Image.Image | None = None
        self._resize_job: str | None = None
        self._save_job: str | None = None
        self._loading_settings = False
        self._controls_window_id: int | None = None
        self.numpy_available = np is not None

        self._build_ui()
        self._attach_settings_autosave()
        self._load_settings()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill=tk.BOTH, expand=True)
        main.grid_columnconfigure(1, weight=1)
        main.grid_rowconfigure(0, weight=1)

        left = ttk.Frame(main, width=380)
        left.grid(row=0, column=0, sticky="nsw", padx=(0, 10))
        left.grid_propagate(False)

        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1)

        controls_canvas = tk.Canvas(left, borderwidth=0, highlightthickness=0)
        controls_scroll = ttk.Scrollbar(left, orient="vertical", command=controls_canvas.yview)
        controls_canvas.configure(yscrollcommand=controls_scroll.set)
        controls_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        controls_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        controls = ttk.Frame(controls_canvas, padding=(0, 0, 8, 0))
        self._controls_window_id = controls_canvas.create_window((0, 0), window=controls, anchor="nw")

        controls.bind(
            "<Configure>",
            lambda _e: controls_canvas.configure(scrollregion=controls_canvas.bbox("all")),
        )
        controls_canvas.bind(
            "<Configure>",
            lambda e: controls_canvas.itemconfigure(self._controls_window_id, width=e.width),
        )
        controls_canvas.bind("<Enter>", lambda _e: self._bind_mousewheel(controls_canvas))
        controls_canvas.bind("<Leave>", lambda _e: self._unbind_mousewheel())

        ttk.Label(controls, text="Input").pack(anchor=tk.W)
        btns = ttk.Frame(controls)
        btns.pack(fill=tk.X, pady=(4, 10))

        ttk.Button(btns, text="Open Photo", command=self.open_photo).pack(fill=tk.X, pady=(0, 6))
        ttk.Button(btns, text="Open Logo (PNG)", command=self.open_logo).pack(fill=tk.X, pady=(0, 6))
        ttk.Button(btns, text="Clear Logo", command=self.clear_logo).pack(fill=tk.X)

        self.photo_label_var = tk.StringVar(value="Photo: not loaded")
        self.logo_label_var = tk.StringVar(value="Logo: none (text mode)")
        ttk.Label(controls, textvariable=self.photo_label_var, wraplength=330).pack(anchor=tk.W)
        ttk.Label(controls, textvariable=self.logo_label_var, wraplength=330).pack(anchor=tk.W, pady=(0, 12))

        self.text_var = tk.StringVar(value="@YOUR_BRAND")
        self.font_percent_var = tk.DoubleVar(value=4.0)
        self.opacity_var = tk.IntVar(value=86)
        self.density_var = tk.DoubleVar(value=1.0)
        self.angle_var = tk.DoubleVar(value=35.0)
        self.jitter_var = tk.DoubleVar(value=0.32)
        self.chroma_var = tk.DoubleVar(value=0.75)
        self.micro_var = tk.DoubleVar(value=0.45)
        self.seed_var = tk.IntVar(value=42)
        self.adaptive_var = tk.BooleanVar(value=True)

        self._add_labeled_entry(controls, "Watermark text", self.text_var)
        self._add_slider(controls, "Font size (% of min side)", self.font_percent_var, 1.0, 12.0)
        self._add_slider(controls, "Visible opacity", self.opacity_var, 20, 180, is_int=True)
        self._add_slider(controls, "Density", self.density_var, 0.35, 2.0)
        self._add_slider(controls, "Rotation range (deg)", self.angle_var, 0.0, 70.0)
        self._add_slider(controls, "Position jitter", self.jitter_var, 0.0, 0.65)
        self._add_slider(controls, "Chroma embed strength", self.chroma_var, 0.0, 1.4)
        self._add_slider(controls, "Micro-contrast strength", self.micro_var, 0.0, 1.2)
        self._add_slider(controls, "Seed", self.seed_var, 0, 9999, is_int=True)

        ttk.Checkbutton(controls, text="Adaptive contrast", variable=self.adaptive_var).pack(anchor=tk.W, pady=(6, 10))

        action_row = ttk.Frame(controls)
        action_row.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(action_row, text="Apply Preview", command=self.apply_preview).pack(fill=tk.X, pady=(0, 6))
        ttk.Button(action_row, text="Save As", command=self.save_as).pack(fill=tk.X)

        if self.numpy_available:
            status = "Load a photo to start."
        else:
            status = "Load a photo to start. Numpy not found: advanced chroma layer is disabled."
        self.status_var = tk.StringVar(value=status)
        ttk.Label(controls, textvariable=self.status_var, wraplength=330).pack(anchor=tk.W, pady=(10, 10))

        self.preview_container = ttk.Frame(right, padding=6)
        self.preview_container.grid(row=0, column=0, sticky="nsew")
        self.preview_container.grid_columnconfigure(0, weight=1)
        self.preview_container.grid_rowconfigure(0, weight=1)

        self.preview_label = ttk.Label(self.preview_container, anchor=tk.CENTER)
        self.preview_label.grid(row=0, column=0, sticky="nsew")
        self.preview_container.bind("<Configure>", self._on_preview_container_resize)

    def _add_labeled_entry(self, parent: ttk.Frame, label: str, var: tk.StringVar) -> None:
        ttk.Label(parent, text=label).pack(anchor=tk.W)
        ttk.Entry(parent, textvariable=var).pack(fill=tk.X, pady=(0, 8))

    def _add_slider(
        self,
        parent: ttk.Frame,
        label: str,
        var: tk.Variable,
        min_v: float,
        max_v: float,
        is_int: bool = False,
    ) -> None:
        ttk.Label(parent, text=label).pack(anchor=tk.W)
        scale = ttk.Scale(parent, from_=min_v, to=max_v, variable=var)
        scale.pack(fill=tk.X)

        value_label = ttk.Label(parent)
        value_label.pack(anchor=tk.E, pady=(0, 8))

        def refresh_label(*_: object) -> None:
            val = var.get()
            if is_int:
                value_label.configure(text=str(int(round(float(val)))))
            else:
                value_label.configure(text=f"{float(val):.2f}")

        var.trace_add("write", refresh_label)
        refresh_label()

    def _bind_mousewheel(self, canvas: tk.Canvas) -> None:
        self.root.bind_all(
            "<MouseWheel>",
            lambda e: canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"),
        )

    def _unbind_mousewheel(self) -> None:
        self.root.unbind_all("<MouseWheel>")

    def _attach_settings_autosave(self) -> None:
        tracked_vars = [
            self.text_var,
            self.font_percent_var,
            self.opacity_var,
            self.density_var,
            self.angle_var,
            self.jitter_var,
            self.chroma_var,
            self.micro_var,
            self.seed_var,
            self.adaptive_var,
        ]
        for var in tracked_vars:
            var.trace_add("write", lambda *_: self._schedule_save_settings())

    def _settings_payload(self) -> dict:
        return {
            "text": self.text_var.get(),
            "font_percent": float(self.font_percent_var.get()),
            "opacity": int(round(float(self.opacity_var.get()))),
            "density": float(self.density_var.get()),
            "angle_range": float(self.angle_var.get()),
            "jitter": float(self.jitter_var.get()),
            "chroma_strength": float(self.chroma_var.get()),
            "micro_contrast_strength": float(self.micro_var.get()),
            "seed": int(round(float(self.seed_var.get()))),
            "adaptive_contrast": bool(self.adaptive_var.get()),
            "logo_path": self.logo_path,
        }

    def _schedule_save_settings(self) -> None:
        if self._loading_settings:
            return
        if self._save_job is not None:
            self.root.after_cancel(self._save_job)
        self._save_job = self.root.after(220, self._save_settings_now)

    def _save_settings_now(self) -> None:
        self._save_job = None
        try:
            SETTINGS_PATH.write_text(
                json.dumps(self._settings_payload(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _load_settings(self) -> None:
        if not SETTINGS_PATH.exists():
            return
        try:
            payload = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return

        self._loading_settings = True
        try:
            self.text_var.set(str(payload.get("text", self.text_var.get())))
            self.font_percent_var.set(float(payload.get("font_percent", self.font_percent_var.get())))
            self.opacity_var.set(int(payload.get("opacity", self.opacity_var.get())))
            self.density_var.set(float(payload.get("density", self.density_var.get())))
            self.angle_var.set(float(payload.get("angle_range", self.angle_var.get())))
            self.jitter_var.set(float(payload.get("jitter", self.jitter_var.get())))
            self.chroma_var.set(float(payload.get("chroma_strength", self.chroma_var.get())))
            self.micro_var.set(float(payload.get("micro_contrast_strength", self.micro_var.get())))
            self.seed_var.set(int(payload.get("seed", self.seed_var.get())))
            self.adaptive_var.set(bool(payload.get("adaptive_contrast", self.adaptive_var.get())))
        finally:
            self._loading_settings = False

        logo_path = str(payload.get("logo_path", "")).strip()
        if logo_path and Path(logo_path).exists():
            try:
                logo = Image.open(logo_path).convert("RGBA")
                max_side = max(logo.size)
                if max_side > 700:
                    ratio = 700.0 / max_side
                    logo = logo.resize((int(logo.size[0] * ratio), int(logo.size[1] * ratio)), Image.Resampling.LANCZOS)
                self.logo_image = logo
                self.logo_path = logo_path
                self.logo_label_var.set(f"Logo: {logo_path}")
            except Exception:
                self.logo_image = None
                self.logo_path = ""
                self.logo_label_var.set("Logo: none (text mode)")

    def open_photo(self) -> None:
        path = filedialog.askopenfilename(
            title="Select photo",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff")],
        )
        if not path:
            return
        try:
            self.src_image = Image.open(path).convert("RGB")
            self.result_image = None
            self.photo_label_var.set(f"Photo: {path}")
            self.status_var.set("Photo loaded. Click Apply Preview.")
            self._show_preview(self.src_image)
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to load image:\n{exc}")

    def open_logo(self) -> None:
        path = filedialog.askopenfilename(
            title="Select logo",
            filetypes=[("PNG", "*.png"), ("Images", "*.png *.webp")],
        )
        if not path:
            return
        try:
            logo = Image.open(path).convert("RGBA")
            max_side = max(logo.size)
            if max_side > 700:
                ratio = 700.0 / max_side
                logo = logo.resize((int(logo.size[0] * ratio), int(logo.size[1] * ratio)), Image.Resampling.LANCZOS)
            self.logo_image = logo
            self.logo_path = path
            self.logo_label_var.set(f"Logo: {path}")
            self.status_var.set("Logo loaded. Watermark uses logo instead of text.")
            self._schedule_save_settings()
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to load logo:\n{exc}")

    def clear_logo(self) -> None:
        self.logo_image = None
        self.logo_path = ""
        self.logo_label_var.set("Logo: none (text mode)")
        self._schedule_save_settings()

    def _read_config(self) -> WatermarkConfig:
        return WatermarkConfig(
            text=self.text_var.get().strip() or "WATERMARK",
            font_percent=float(self.font_percent_var.get()),
            opacity=int(round(float(self.opacity_var.get()))),
            density=float(self.density_var.get()),
            angle_range=float(self.angle_var.get()),
            jitter=float(self.jitter_var.get()),
            chroma_strength=float(self.chroma_var.get()),
            micro_contrast_strength=float(self.micro_var.get()),
            seed=int(round(float(self.seed_var.get()))),
            adaptive_contrast=bool(self.adaptive_var.get()),
        )

    def apply_preview(self) -> None:
        if self.src_image is None:
            messagebox.showinfo("Info", "Load a photo first.")
            return
        try:
            self.status_var.set("Applying watermark, please wait...")
            self.root.update_idletasks()
            cfg = self._read_config()
            self.result_image = apply_protective_watermark(self.src_image, cfg, logo=self.logo_image)
            self._show_preview(self.result_image)
            self.status_var.set("Preview updated. If quality is good, click Save As.")
            self._schedule_save_settings()
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to apply watermark:\n{exc}")

    def save_as(self) -> None:
        if self.result_image is None:
            messagebox.showinfo("Info", "No processed image. Click Apply Preview first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save watermarked image",
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg *.jpeg"), ("PNG", "*.png"), ("WEBP", "*.webp")],
            initialfile="watermarked.jpg",
        )
        if not path:
            return
        try:
            ext = Path(path).suffix.lower()
            if ext in {".jpg", ".jpeg"}:
                self.result_image.save(path, quality=95, subsampling=0)
            elif ext == ".webp":
                self.result_image.save(path, quality=95, method=6)
            else:
                self.result_image.save(path)
            self.status_var.set(f"Saved: {path}")
            self._schedule_save_settings()
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to save:\n{exc}")

    def _show_preview(self, image: Image.Image) -> None:
        self.preview_source_image = image
        max_w = max(300, self.preview_container.winfo_width() - 12)
        max_h = max(240, self.preview_container.winfo_height() - 12)
        w, h = image.size
        scale = min(max_w / w, max_h / h, 1.0)
        view = image
        if scale < 1.0:
            nw = max(2, int(w * scale))
            nh = max(2, int(h * scale))
            view = image.resize((nw, nh), Image.Resampling.LANCZOS)

        self.preview_tk = ImageTk.PhotoImage(view)
        self.preview_label.configure(image=self.preview_tk)

    def _on_preview_container_resize(self, _event: tk.Event) -> None:
        if self._resize_job is not None:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(60, self._refresh_preview_after_resize)

    def _refresh_preview_after_resize(self) -> None:
        self._resize_job = None
        if self.preview_source_image is not None:
            self._show_preview(self.preview_source_image)

    def _on_close(self) -> None:
        if self._save_job is not None:
            self.root.after_cancel(self._save_job)
            self._save_job = None
        self._save_settings_now()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    try:
        style = ttk.Style(root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
    except tk.TclError:
        pass

    app = WatermarkApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
