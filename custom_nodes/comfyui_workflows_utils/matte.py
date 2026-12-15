"""Background removal with a real alpha channel: BiRefNet (MIT) cut-out, edge defringe, transparent saving.

  BiRefNetMatte        BiRefNet predicts a soft matte; the image gets that matte as its alpha channel. Optional edge
                       defringe (colour decontamination: the colour of semi-transparent edge pixels, and of the fully
                       transparent pixels around them, is replaced by the nearest solid foreground colour, so no white or
                       dark halo shows when the cut-out sits on another background) and an optional hard alpha threshold.
  FlattenPadSquare     Composites an image (with or without alpha) on a flat colour and pads it to a square: the input
                       OmniSVG wants, and handy for any model that cannot read alpha.
  SaveTransparentImage Saves RGBA as PNG or lossless WebP (the core Save Image node writes PNG only).

The model is the MIT-licensed ZhengPeng7/BiRefNet checkpoint, loaded only from models/birefnet/<name>/ (downloaded by
docker/models.py with the workflow); the node never goes online. `apply_alpha_matte`, `flatten_pad_square` and
`save_rgba` are plain numpy/Pillow functions, tested without ComfyUI, torch or the weights.
"""
import gc
import json
import logging
import os

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .localmodels import local_model_dir

# model name -> (input resolution the model was trained at, Hugging Face repo)
BIREFNET_MODELS = {
    "BiRefNet-general": {"size": 1024, "repo": "ZhengPeng7/BiRefNet"},
    "BiRefNet_HR": {"size": 2048, "repo": "ZhengPeng7/BiRefNet_HR"},
}
BIREFNET_FOLDER = "birefnet"
BIREFNET_FILES = ("config.json", "BiRefNet_config.py", "birefnet.py", "model.safetensors")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CORE_ALPHA = 0.95            # pixels at least this opaque count as solid foreground when estimating edge colours
SAVE_FORMATS = ["png", "webp (lossless)"]


# ----------------------------------------------------------------------------- pure numpy / Pillow helpers
def _as_float_rgb(rgb):
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(f"rgb must be height x width x 3, got shape {a.shape}")
    a = a[..., :3]
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    return np.clip(np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def _as_float_matte(matte, shape):
    m = np.asarray(matte)
    if m.ndim == 3 and m.shape[2] == 1:
        m = m[..., 0]
    if m.ndim != 2 or m.shape != tuple(shape):
        raise ValueError(f"matte must be {shape[0]} x {shape[1]} like the image, got shape {np.asarray(matte).shape}")
    if m.dtype == np.uint8:
        return m.astype(np.float32) / 255.0
    return np.clip(np.nan_to_num(m.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def _box_sum(a, r):
    """Sum over a (2r+1) x (2r+1) window around every pixel (zeros outside), via cumulative sums."""
    a = a.astype(np.float64)
    for axis in (0, 1):
        n = a.shape[axis]
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(a, pad), axis=axis)
        a = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis) - np.take(c, np.arange(n), axis=axis)
    return a


def estimate_foreground(rgb, alpha, radius=8):
    """Colour for every pixel that is not solid foreground (alpha < CORE_ALPHA): the average colour of the solid pixels
    within `radius`, widening the window (doubling) until every such pixel has an estimate. Solid pixels keep their colour.
    Returns float32 height x width x 3; the input unchanged when no pixel is solid."""
    known = alpha >= CORE_ALPHA
    if not known.any():
        return rgb.copy()
    todo = ~known
    out = rgb.astype(np.float64)
    weights = known.astype(np.float64)
    weighted = rgb.astype(np.float64) * weights[..., None]
    limit = max(rgb.shape[0], rgb.shape[1])
    r = max(1, int(radius))
    while todo.any():
        r = min(r, limit)
        num, den = _box_sum(weighted, r), _box_sum(weights, r)
        got = todo & (den > 0.5)
        out[got] = num[got] / den[got][:, None]
        todo &= ~got
        if r >= limit:
            break
        r *= 2
    return out.astype(np.float32)


def apply_alpha_matte(rgb, matte, *, defringe=True, alpha_cutoff=0.0, defringe_radius=8):
    """RGB image + matte -> float32 RGBA (height x width x 4, values 0..1).

    rgb      height x width x 3 (a 4th channel is ignored), float 0..1 or uint8.
    matte    height x width, float 0..1 (1 = foreground) or uint8.
    defringe replace the colour of every pixel that is not solid foreground by the nearest solid foreground colour (see
             estimate_foreground), measured with the soft matte before any threshold. Off: colours are left as they are.
    alpha_cutoff  0 keeps the soft matte as alpha; above 0 alpha becomes 1 where the matte is at least this and 0 elsewhere.
    defringe_radius  how far (px) the first colour search reaches; it widens by itself where needed.
    """
    if not 0.0 <= float(alpha_cutoff) <= 1.0:
        raise ValueError("alpha_cutoff must be between 0 and 1")
    color = _as_float_rgb(rgb)
    alpha = _as_float_matte(matte, color.shape[:2])
    if defringe:
        color = estimate_foreground(color, alpha, defringe_radius)
    if alpha_cutoff > 0.0:
        alpha = (alpha >= alpha_cutoff).astype(np.float32)
    return np.dstack([color, alpha]).astype(np.float32)


def to_uint8(a):
    return np.clip(np.rint(np.asarray(a, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)


def flatten_pad_square(image, size=448, margin=0.04, background="#ffffff"):
    """Composite an image (float 0..1 or uint8, with 3 or 4 channels) on `background`, fit it inside a size x size square
    (keeping its proportions, `margin` of the side left empty on each side) and return float32 size x size x 3."""
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(f"image must be height x width x 3 or 4, got shape {a.shape}")
    size = int(size)
    if size < 16:
        raise ValueError("size must be at least 16")
    bg = background.strip().lstrip("#")
    if len(bg) == 3:
        bg = "".join(c * 2 for c in bg)
    if len(bg) != 6 or any(c not in "0123456789abcdefABCDEF" for c in bg):
        raise ValueError(f"background must be a hex colour like #ffffff, got '{background}'")
    bg_rgb = tuple(int(bg[i:i + 2], 16) for i in (0, 2, 4))
    rgba = Image.fromarray(a if a.dtype == np.uint8 else to_uint8(a)).convert("RGBA")
    margin = min(max(float(margin), 0.0), 0.45)
    inner = max(1, int(round(size * (1.0 - 2 * margin))))
    scale = inner / max(rgba.width, rgba.height)
    w, h = max(1, round(rgba.width * scale)), max(1, round(rgba.height * scale))
    rgba = rgba.resize((w, h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), bg_rgb + (255,))
    canvas.alpha_composite(rgba, ((size - w) // 2, (size - h) // 2))
    return np.asarray(canvas.convert("RGB"), dtype=np.float32) / 255.0


def save_rgba(rgba, path, fmt="png", metadata=None):
    """Write an RGBA array (float 0..1 or uint8, height x width x 4) as PNG or lossless WebP, keeping the alpha channel.
    The WebP keeps the colours of fully transparent pixels too (exact=True), which is where defringe puts the edge colours.
    metadata (a dict of str -> JSON-able) goes into PNG text chunks. Returns the path."""
    a = np.asarray(rgba)
    if a.ndim != 3 or a.shape[2] != 4:
        raise ValueError(f"rgba must be height x width x 4, got shape {a.shape}")
    img = Image.fromarray(a if a.dtype == np.uint8 else to_uint8(a))
    if fmt == "png":
        info = PngInfo()
        for key, value in (metadata or {}).items():
            info.add_text(key, value if isinstance(value, str) else json.dumps(value))
        img.save(path, format="PNG", pnginfo=info, compress_level=4)
    elif fmt in ("webp", "webp (lossless)"):
        img.save(path, format="WEBP", lossless=True, exact=True, quality=100, method=4)
    else:
        raise ValueError(f"unknown format '{fmt}'; choose png or webp (lossless)")
    return path


# ----------------------------------------------------------------------------- nodes
def _tensor_to_numpy(image):
    return image.detach().cpu().numpy().astype(np.float32)


class BiRefNetMatte:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "model": (list(BIREFNET_MODELS), {"default": "BiRefNet-general",
                                              "tooltip": "BiRefNet-general (0.44 GB, 1024 px) suits most pictures; BiRefNet_HR (0.44 GB, 2048 px) keeps fine edges (hair, fur, thin lines) on big images but needs more VRAM and time."}),
            "defringe": ("BOOLEAN", {"default": True,
                                     "tooltip": "Replace the colour of edge pixels (and of the transparent pixels around the subject) by the nearest solid colour of the subject, so no light or dark halo shows on another background."}),
            "defringe_radius": ("INT", {"default": 8, "min": 1, "max": 64,
                                        "tooltip": "How far (px) to look for solid colour first; it widens by itself where nothing solid is that close."}),
            "alpha_cutoff": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                       "tooltip": "0 keeps the soft matte. Above 0 makes alpha hard: opaque where the matte is at least this value, transparent elsewhere (0.5 is the usual pick for crisp pixel-art or vector edges)."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "run"
    CATEGORY = "comfyui_workflows/image"
    DESCRIPTION = ("Removes the background with BiRefNet (MIT). image = RGBA with a true alpha channel (edge defringe optional); "
                   "mask = the subject, 1 = kept (the same as the alpha channel, not LoadImage's inverted mask). "
                   "Transparency the input already has is kept.")

    def run(self, image, model, defringe, defringe_radius, alpha_cutoff):
        import torch
        import comfy.model_management as mm

        info = BIREFNET_MODELS[model]
        folder = local_model_dir(BIREFNET_FOLDER, model, BIREFNET_MODELS, BIREFNET_FILES, workflow="image/remove-background")
        device = mm.get_torch_device()
        use_half = device.type == "cuda"
        net = mean = std = x = pred = None
        try:
            mm.free_memory((8 if info["size"] > 1024 else 3) * 1024 ** 3, device)
            from transformers import AutoModelForImageSegmentation
            # Remote code is read from the local folder only (files pinned by revision in the workflow); low_cpu_mem_usage
            # stays off because BiRefNet's __init__ calls .item() on tensors, which fails on transformers' meta device.
            net = AutoModelForImageSegmentation.from_pretrained(
                str(folder), trust_remote_code=True, local_files_only=True, low_cpu_mem_usage=False).eval().to(device)
            dtype = torch.float16 if use_half else torch.float32
            net = net.to(dtype)
            mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
            std = torch.tensor(IMAGENET_STD, device=device, dtype=dtype).view(1, 3, 1, 1)
            rgba_out, masks = [], []
            for i in range(image.shape[0]):
                mm.throw_exception_if_processing_interrupted()
                rgb = image[i:i + 1, :, :, :3]
                h, w = rgb.shape[1:3]
                seen = rgb
                if image.shape[3] == 4:             # an input that already has transparency: the model sees it on white, the result keeps it
                    given = image[i:i + 1, :, :, 3:4]
                    seen = rgb * given + (1.0 - given)
                x = seen.permute(0, 3, 1, 2).to(device=device, dtype=dtype)
                x = torch.nn.functional.interpolate(x, size=(info["size"], info["size"]), mode="bilinear", align_corners=False)
                with torch.no_grad():
                    pred = net((x - mean) / std)
                pred = (pred[-1] if isinstance(pred, (list, tuple)) else pred).sigmoid().float()
                matte = torch.nn.functional.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)
                matte = matte[0, 0].clamp(0, 1).cpu().numpy()
                if image.shape[3] == 4:
                    matte = matte * image[i, :, :, 3].cpu().numpy()
                rgba = apply_alpha_matte(_tensor_to_numpy(rgb[0]), matte, defringe=defringe,
                                         alpha_cutoff=alpha_cutoff, defringe_radius=defringe_radius)
                rgba_out.append(rgba)
                masks.append(rgba[..., 3])
            return (torch.from_numpy(np.stack(rgba_out)), torch.from_numpy(np.stack(masks)))
        finally:
            del net, mean, std, x, pred
            gc.collect()
            try:
                mm.soft_empty_cache()
            except Exception as e:              # noqa: BLE001 - cleanup must not hide the real error
                logging.debug("BiRefNetMatte: soft_empty_cache failed (%s)", e)


class FlattenPadSquare:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "size": ("INT", {"default": 448, "min": 64, "max": 2048, "step": 8,
                             "tooltip": "Side of the square in px. OmniSVG looks at 448 x 448."}),
            "margin": ("FLOAT", {"default": 0.04, "min": 0.0, "max": 0.45, "step": 0.01,
                                 "tooltip": "Empty border on each side, as a fraction of the square."}),
            "background": ("STRING", {"default": "#ffffff", "tooltip": "Flat colour the transparent parts become (hex)."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"
    CATEGORY = "comfyui_workflows/image"
    DESCRIPTION = "Puts the image (alpha allowed) on a flat colour and pads it to a square, keeping its proportions."

    def run(self, image, size, margin, background):
        import torch
        out = [flatten_pad_square(_tensor_to_numpy(image[i]), size, margin, background) for i in range(image.shape[0])]
        return (torch.from_numpy(np.stack(out)),)


class SaveTransparentImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "cutout/cutout", "tooltip": "Saved under output/; subfolders allowed."}),
                "format": (SAVE_FORMATS, {"default": "webp (lossless)",
                                          "tooltip": "png, or lossless WebP (smaller, alpha kept exactly). Images without an alpha channel are saved opaque."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "comfyui_workflows/image"
    DESCRIPTION = "Saves images with their alpha channel as PNG or lossless WebP."

    def save(self, images, filename_prefix, format, prompt=None, extra_pnginfo=None):
        import folder_paths
        ext = "png" if format == "png" else "webp"
        h, w = images.shape[1:3]
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory(), w, h)
        meta = {}
        if prompt is not None:
            meta["prompt"] = json.dumps(prompt)
        for k, v in (extra_pnginfo or {}).items():
            meta[k] = json.dumps(v)
        results = []
        for i in range(images.shape[0]):
            a = _tensor_to_numpy(images[i])
            if a.shape[2] == 3:
                a = np.dstack([a, np.ones(a.shape[:2], np.float32)])
            file = f"{name}_{counter:05}_.{ext}"
            save_rgba(a, os.path.join(folder, file), ext, meta if ext == "png" else None)
            results.append({"filename": file, "subfolder": subfolder, "type": "output"})
            counter += 1
        return {"ui": {"images": results}}
