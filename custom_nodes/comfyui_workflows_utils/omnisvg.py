"""OmniSVG 1.1 nodes: text or image -> an SVG made of editable semantic paths (shapes with colours), not a trace of pixels.

OmniSVG (Apache-2.0, https://github.com/OmniSVG/OmniSVG) is a Qwen2.5-VL model fine-tuned to write SVG as a stream of
discrete tokens (path commands, coordinates on a 200 x 200 grid, colours). Two checkpoints: OmniSVG1.1_4B (default,
~7.7 GB on disk) and OmniSVG1.1_8B (~17.2 GB). This module is self-contained:

  * `OmniSVGCodec` turns the generated token ids into an SVG. It is a numpy port of the reference
    SVGTokenizer.process_generated_tokens / raster_svg and of the DeepSVG path writer the reference uses, with the same
    token ranges and arithmetic (the reference needs the whole DeepSVG package and its cairo/IPython/moviepy imports).
  * The nodes load the weights only from models/omnisvg/<name>/ and the Qwen tokenizer/processor files from
    models/omnisvg/Qwen2.5-VL-processor/ (docker/models.py downloads both with the workflow; the node never goes online),
    run the model in bf16, and free the GPU when they finish.
  * The preview image is drawn with cairosvg when it is installed; without it the preview is a plain grey square and the
    SVG itself is unaffected.

Everything except `generate` is plain Python/numpy and is tested without ComfyUI, torch or the weights.
"""
import gc
import io
import logging
import re
import xml.etree.ElementTree as ET

import numpy as np

from .localmodels import local_model_dir
from .matte import flatten_pad_square

MODELS = {
    "OmniSVG1.1_4B": {"size": "4B"},
    "OmniSVG1.1_8B": {"size": "8B"},
}
OMNISVG_FOLDER = "omnisvg"
WEIGHT_FILES = ("config.json", "pytorch_model.bin")
PROCESSOR_NAME = "Qwen2.5-VL-processor"      # tokenizer + image processor files only (identical in the 3B and 7B repos)
PROCESSOR_FILES = ("chat_template.json", "merges.txt", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
                   "vocab.json")

# Token layout per checkpoint and shared constants, from the reference config.yaml.
LAYOUTS = {
    "4B": {"num_mask_and_eom": 151938, "base_offset": 151936, "pix_pad": 151943, "coord_pad": 151943},
    "8B": {"num_mask_and_eom": 152066, "base_offset": 152064, "pix_pad": 152071, "coord_pad": 152071},
}
SVG_END = 1                    # tokens.svg_end
BBOX = 200                     # coordinates live on a 200 x 200 grid
COLOR_TOKEN_START = 40010      # colors.color_token_start: "none"; +1 "currentColor"; +2.. = 4096 12-bit colours
MAX_COLOR_TOKENS = 4098
BLACK_COLOR_TOKEN = 40012
CMD_MOVE, CMD_LINE, CMD_CURVE, CMD_ARC, CMD_CLOSE = -5, -4, -3, -2, -1
ARC_PARAM_OFFSET, ARC_PARAM_RANGE = 44500, 100
BOS_TOKEN_ID, EOS_TOKEN_ID, PAD_TOKEN_ID = 196998, 196999, 151643
OUTPUT_SIZE = 512              # width/height written on the <svg> (the viewBox stays 0 0 200 200)
MIN_SVG_LENGTH = 20
EMPTY_RENDER_MEAN = 250        # a candidate whose render is whiter than this (0..255) is blank

SYSTEM_PROMPT = ("You are an expert SVG code generator. \n"
                 "Generate precise, valid SVG path commands that accurately represent the described scene or object.\n"
                 "Focus on capturing key shapes, spatial relationships, and visual composition.")
TEXT_INSTRUCTION = ("Generate an SVG illustration for: {prompt}\n"
                    "        \n"
                    "Requirements:\n"
                    "- Create complete SVG path commands\n"
                    "- Include proper coordinates and colors\n"
                    "- Maintain visual clarity and composition")
IMAGE_INSTRUCTION = "Generate SVG code that accurately represents this image:"

# name -> (min, max, default) for every generation setting; clamp_generation_params keeps requests inside these.
LIMITS = {
    "max_tokens": (256, 2048, 1536),
    "temperature": (0.05, 2.0, 0.5),
    "top_p": (0.05, 1.0, 0.9),
    "top_k": (1, 200, 50),
    "repetition_penalty": (1.0, 2.0, 1.05),
    "candidates": (1, 4, 2),
    "seed": (0, 2 ** 32 - 1, 0),
}
PROMPT_MAX_CHARS = 2000


class OmniSVGError(RuntimeError):
    """OmniSVG produced nothing usable, or its output / settings were rejected."""


# ----------------------------------------------------------------------------- settings
def clamp_generation_params(**params):
    """Each given setting forced into LIMITS (ints stay ints; NaN / None / text fall back to the default)."""
    out = {}
    for key, value in params.items():
        if key not in LIMITS:
            raise KeyError(f"unknown generation setting '{key}'")
        lo, hi, default = LIMITS[key]
        try:
            v = float(value)
            if v != v:
                raise ValueError
        except (TypeError, ValueError):
            v = default
        v = min(max(v, lo), hi)
        out[key] = int(round(v)) if isinstance(default, int) else v
    return out


def clean_prompt(text):
    t = " ".join(str(text or "").split())
    if not t:
        raise OmniSVGError("the prompt is empty: describe what the SVG should show")
    return t[:PROMPT_MAX_CHARS]


# ----------------------------------------------------------------------------- tokens -> SVG
def _num(v):
    f = float(v)
    return str(int(f)) if f == int(f) else f"{f:.4f}".rstrip("0").rstrip(".")


class OmniSVGCodec:
    """Generated token ids -> SVG text, for one checkpoint size ("4B" or "8B")."""

    def __init__(self, model_size="4B"):
        if model_size not in LAYOUTS:
            raise ValueError(f"unknown model size '{model_size}'; choose one of {', '.join(LAYOUTS)}")
        lay = LAYOUTS[model_size]
        self.model_size = model_size
        self.base = lay["base_offset"]
        self.num_mask_and_eom = lay["num_mask_and_eom"]
        self.pix_pad = lay["pix_pad"]
        self.coord_pad = lay["coord_pad"]
        self.pixel_offset = self.num_mask_and_eom - self.base + SVG_END - CMD_MOVE
        self.cmd_token_start = self.num_mask_and_eom + SVG_END
        self.cmd_token_end = self.pix_pad + SVG_END
        self.coord_token_start = self.pix_pad + SVG_END
        self.color_coord_boundary = COLOR_TOKEN_START + 1 + self.base
        self.color_threshold = COLOR_TOKEN_START - self.pixel_offset + 1
        self.arc_param_start = ARC_PARAM_OFFSET + self.base

    # -- token ids <-> xy pairs (xy_to_ids is the inverse; the tests use it to build token streams)
    def ids_to_xy(self, ids):
        """Port of SVGTokenizer.process_generated_tokens. Token ids -> int64 array of (x, y) pairs."""
        toks = [int(t) for t in ids]
        while toks and toks[-1] in (EOS_TOKEN_ID, BOS_TOKEN_ID):
            toks.pop()
        pairs = []
        for t in toks:
            if self.cmd_token_start <= t < self.cmd_token_end:
                pairs.append((t - self.base, t - self.base))
            elif self.coord_token_start <= t < self.color_coord_boundary:
                index = t - self.coord_token_start
                if 0 <= index < BBOX * BBOX:                     # indexes past the grid are padding
                    x, y = index % BBOX, index // BBOX
                    shift = self.coord_pad + SVG_END - self.base
                    pairs.append((x + shift, y + shift))
            elif self.arc_param_start + 1 <= t < self.arc_param_start + 1 + ARC_PARAM_RANGE:
                v = t - self.arc_param_start - 1
                pairs.append((v, v))
            elif self.color_coord_boundary <= t < self.arc_param_start:
                pairs.append((t - self.base, t - self.base))
        return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)

    def xy_to_paths(self, pairs):
        """Port of SVGTokenizer.raster_svg. (x, y) pairs -> (list of N x 14 command arrays, list of colour tokens)."""
        if len(pairs) == 0:
            return [], []
        px = pairs - self.pixel_offset
        n = len(px)
        paths, colors, rows = [], [], []
        def is_coord(pt):
            return 0 <= pt[0] < BBOX and 0 <= pt[1] < BBOX

        def is_arc_param(pt):
            v = pt[0] + self.pixel_offset
            return 0 <= v < ARC_PARAM_RANGE

        i = 0
        while i < n:
            head = px[i][0]
            row = np.zeros(14)
            if head == CMD_MOVE:
                if i + 2 >= n:
                    break
                if not (is_coord(px[i + 1]) and is_coord(px[i + 2])):
                    i += 1
                    continue
                row[0], row[12:14] = 0, px[i + 2]
                i += 3
            elif head == CMD_LINE:
                if i + 1 >= n:
                    break
                if not is_coord(px[i + 1]):
                    i += 1
                    continue
                row[0], row[12:14] = 1, px[i + 1]
                i += 2
            elif head == CMD_CURVE:
                if i + 3 >= n:
                    break
                if not (is_coord(px[i + 1]) and is_coord(px[i + 2]) and is_coord(px[i + 3])):
                    i += 1
                    continue
                row[0], row[8:10], row[10:12], row[12:14] = 2, px[i + 1], px[i + 2], px[i + 3]
                i += 4
            elif head == CMD_ARC:
                if i + 5 >= n:
                    break
                if not (is_coord(px[i + 1]) and is_arc_param(px[i + 2]) and is_arc_param(px[i + 3])
                        and is_arc_param(px[i + 4]) and is_coord(px[i + 5])):
                    i += 1
                    continue
                row[0], row[1:3] = 3, px[i + 1]
                row[3] = px[i + 2][0] + self.pixel_offset       # x-axis rotation, then the two flags: stored as plain values
                row[4] = px[i + 3][0] + self.pixel_offset
                row[5] = px[i + 4][0] + self.pixel_offset
                row[12:14] = px[i + 5]
                i += 6
            elif head == CMD_CLOSE:
                if i + 1 >= n:
                    break
                if not is_coord(px[i + 1]):
                    i += 1
                    continue
                row[0], row[12:14] = 6, px[i + 1]
                i += 2
            elif head >= self.color_threshold:
                if rows:
                    paths.append(np.stack(rows))
                    colors.append(int(head + self.pixel_offset - 1))
                    rows = []
                i += 1
                continue
            else:
                i += 1
                continue
            rows.append(row)
        if rows:
            paths.append(np.stack(rows))
        return paths, colors

    @staticmethod
    def color_name(token):
        """Colour token -> CSS colour ("none", "currentColor" or #rrggbb from 12 bits)."""
        if token == COLOR_TOKEN_START:
            return "none"
        if token == COLOR_TOKEN_START + 1:
            return "currentColor"
        idx = token - (COLOR_TOKEN_START + 2)
        if idx < 0 or idx >= MAX_COLOR_TOKENS - 2:
            return "#808080"
        r, g, b = (idx >> 8) & 0xF, (idx >> 4) & 0xF, idx & 0xF
        return "#%02x%02x%02x" % ((r << 4) | r, (g << 4) | g, (b << 4) | b)

    @staticmethod
    def path_d(rows):
        """Command rows -> the `d` attribute. A Move opens a subpath, a Close ends it; commands outside one are skipped."""
        parts, is_open = [], False
        for row in rows:
            kind = int(row[0])
            if kind == 0:
                parts.append(f"M {_num(row[12])} {_num(row[13])}")
                is_open = True
            elif not is_open:
                continue
            elif kind == 1:
                parts.append(f"L {_num(row[12])} {_num(row[13])}")
            elif kind == 2:
                parts.append("C " + " ".join(_num(v) for v in row[8:14]))
            elif kind == 3:
                large = "1" if row[4] >= 0.5 else "0"
                sweep = "1" if row[5] >= 0.5 else "0"
                parts.append("A " + " ".join([_num(row[1]), _num(row[2]), _num(row[3]), large, sweep,
                                              _num(row[12]), _num(row[13])]))
            elif kind == 6:
                if row[12] != 0 or row[13] != 0:
                    parts.append(f"L {_num(row[12])} {_num(row[13])}")
                parts.append("Z")
                is_open = False
        return " ".join(parts)

    def decode(self, ids):
        """Token ids -> {"svg", "paths", "commands", "span_x", "span_y"}, or None when nothing drawable was generated.
        span_* is how much of the canvas the geometry covers (0..1), measured without drawing anything."""
        pairs = self.ids_to_xy(ids)
        paths, colors = self.xy_to_paths(pairs)
        if not paths:
            return None
        while len(colors) < len(paths):
            colors.append(BLACK_COLOR_TOKEN)                      # paths without a colour token are black, as in the reference
        shapes, n_cmd, points = [], 0, []
        for rows, token in zip(paths, colors):
            d = self.path_d(rows)
            if not d:
                continue
            shapes.append(f'<path fill="{self.color_name(token)}" d="{d}"/>')
            n_cmd += len(rows)
            points.append(rows[:, 12:14])
            curves = rows[rows[:, 0] == 2]
            if len(curves):
                points.append(curves[:, 8:12].reshape(-1, 2))
        if not shapes:
            return None
        pts = np.concatenate(points)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {BBOX} {BBOX}" width="{OUTPUT_SIZE}" height="{OUTPUT_SIZE}">'
               + "\n".join(shapes) + "</svg>")
        return {"svg": svg, "paths": len(shapes), "commands": n_cmd,
                "span_x": float(pts[:, 0].max() - pts[:, 0].min()) / BBOX,
                "span_y": float(pts[:, 1].max() - pts[:, 1].min()) / BBOX}

    # -- inverse, for tests and tooling
    def command_id(self, cmd):
        return self.base + self.pixel_offset + cmd

    def xy_to_ids(self, x, y):
        return self.coord_token_start + y * BBOX + x

    def color_id(self, token):
        return self.base + 1 + token


# ----------------------------------------------------------------------------- SVG checks
ALLOWED_TAGS = {"svg", "g", "path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "defs", "title", "desc",
                "linearGradient", "radialGradient", "stop", "clipPath"}
SVG_BLOCK = re.compile(r"<svg\b.*?</svg\s*>", re.IGNORECASE | re.DOTALL)
FORBIDDEN = re.compile(r"<!DOCTYPE|<!ENTITY|<\?xml-stylesheet|\bon\w+\s*=|javascript:", re.IGNORECASE)
DRAWABLE = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon"}
MAX_SVG_BYTES = 4 * 1024 * 1024


FORBIDDEN_ATTR_VAL = re.compile(r"(?:\b(?:javascript|vbscript|data)\s*:|url\s*\(\s*['\"]?(?!#))", re.IGNORECASE)


def sanitize_svg(text):
    """The first complete <svg>...</svg> in `text`, checked: well-formed XML, only drawing elements (no script, style,
    image or foreignObject), no entities or event handlers, at least one shape, an xmlns. Raises OmniSVGError otherwise."""
    if not isinstance(text, str) or not text.strip():
        raise OmniSVGError("the model returned no SVG text")
    m = SVG_BLOCK.search(text)
    if not m:
        raise OmniSVGError("no complete <svg>...</svg> found in the model output")
    svg = m.group(0)
    if len(svg) < MIN_SVG_LENGTH:
        raise OmniSVGError("the SVG is too short to contain a shape")
    if len(svg.encode("utf-8")) > MAX_SVG_BYTES:
        raise OmniSVGError("the SVG is larger than 4 MB")
    if FORBIDDEN.search(svg):
        raise OmniSVGError("the SVG contains a DOCTYPE, entity, event handler or script link")
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as e:
        raise OmniSVGError(f"the SVG is not well-formed XML ({e})") from e
    shapes = 0
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""
        if tag not in ALLOWED_TAGS:
            raise OmniSVGError(f"the SVG uses <{tag}>, which is not a drawing element")
        for ak, av in el.attrib.items():
            ak_local = ak.rsplit("}", 1)[-1].lower()
            av_str = str(av)
            if ak_local.startswith("on") or FORBIDDEN_ATTR_VAL.search(av_str):
                raise OmniSVGError(f"the SVG contains a forbidden attribute ({ak_local})")
            if ak_local == "href" and not av_str.strip().startswith("#"):
                raise OmniSVGError("the SVG contains an external href")
        if tag in DRAWABLE and (tag != "path" or (el.get("d") or "").strip()):
            shapes += 1
    if shapes == 0:
        raise OmniSVGError("the SVG has no shape to draw")
    if "xmlns=" not in svg.split(">", 1)[0]:
        svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    return svg


def geometry_ok(decoded):
    """Cheap blank-page test on the decoded geometry (no drawing): a real subpath that covers part of the canvas."""
    if decoded is None or decoded["commands"] < 3:
        return False
    return decoded["span_x"] >= 0.1 or decoded["span_y"] >= 0.1


def render_preview(svg, size=512):
    """float32 1 x size x size x 3 picture of the SVG on white (cairosvg), or None when cairosvg or libcairo is missing."""
    try:
        import cairosvg
        from PIL import Image
        png = cairosvg.svg2png(bytestring=svg.encode("utf-8"), output_width=size, output_height=size)
        rgba = Image.open(io.BytesIO(png)).convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        return np.asarray(bg.convert("RGB"), dtype=np.float32)[None] / 255.0
    except Exception as e:                      # noqa: BLE001 - cairosvg / libcairo are optional
        logging.warning("OmniSVG: no preview (cairosvg unavailable: %s: %s); the SVG is unaffected", type(e).__name__, e)
        return None


def placeholder_preview(size=512):
    return np.full((1, size, size, 3), 0.85, dtype=np.float32)


# ----------------------------------------------------------------------------- weights
# transformers 4.52+ renamed Qwen2.5-VL submodules (visual.* -> model.visual.*, model.* -> model.language_model.*).
# transformers 4.52-4.x exposed this as model._checkpoint_conversion_mapping; transformers 5.x dropped that attribute,
# so we fall back to this rename table whenever expected_keys uses the model.visual / model.language_model layout.
QWEN25_VL_KEY_MAP = {
    r"^visual\.": "model.visual.",
    r"^model\.(?!language_model\.|visual\.)": "model.language_model.",
}


def convert_state_dict_keys(state, conversion_mapping=None, expected_keys=None):
    """Keys of the released checkpoint (saved from a wrapper whose model sits under "transformer.") -> the keys of the
    installed transformers' Qwen2_5_VLForConditionalGeneration. Newer transformers rename the sub-modules (via
    `_checkpoint_conversion_mapping` on 4.52-4.x, or inferred from `expected_keys` on 5.x)."""
    mapping = conversion_mapping
    if not mapping and expected_keys:
        exp = set(expected_keys)
        if any(k.startswith("model.visual.") for k in exp) and any(k.startswith("model.language_model.") for k in exp):
            mapping = QWEN25_VL_KEY_MAP
    out = {}
    for key, value in state.items():
        k = key[len("transformer."):] if key.startswith("transformer.") else key
        for pattern, repl in (mapping or {}).items():
            new = re.sub(pattern, repl, k)
            if new != k:
                k = new
                break
        out[k] = value
    return out


def resolve_weights(model_name, models_dir=None):
    """(weights folder, processor folder) for a model name, after the path and file checks of local_model_dir."""
    weights = local_model_dir(OMNISVG_FOLDER, model_name, MODELS, WEIGHT_FILES,
                              workflow="image-to-svg/omnisvg", models_dir=models_dir)
    processor = local_model_dir(OMNISVG_FOLDER, PROCESSOR_NAME, {PROCESSOR_NAME}, PROCESSOR_FILES,
                                workflow="image-to-svg/omnisvg", models_dir=models_dir)
    return weights, processor


def _load_model(weights, device, dtype):
    import torch
    from transformers import AutoConfig, Qwen2_5_VLForConditionalGeneration

    config = AutoConfig.from_pretrained(str(weights), local_files_only=True)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            model = Qwen2_5_VLForConditionalGeneration._from_config(config, attn_implementation="sdpa")
    finally:
        torch.set_default_dtype(previous)
    try:
        state = torch.load(str(weights / "pytorch_model.bin"), map_location="cpu", weights_only=True, mmap=True)
    except Exception:                           # noqa: BLE001 - an old-format file cannot be memory-mapped
        state = torch.load(str(weights / "pytorch_model.bin"), map_location="cpu", weights_only=True)
    state = convert_state_dict_keys(
        state,
        getattr(model, "_checkpoint_conversion_mapping", None),
        expected_keys=model.state_dict().keys(),
    )
    result = model.load_state_dict(state, strict=False)
    del state
    missing = [k for k in result.missing_keys if not (k == "lm_head.weight" and getattr(config, "tie_word_embeddings", False))]
    if missing or result.unexpected_keys:
        raise OmniSVGError(
            f"the OmniSVG weights do not fit this transformers version ({len(missing)} missing, "
            f"{len(result.unexpected_keys)} unexpected keys, e.g. {(missing or result.unexpected_keys)[0]}); "
            "OmniSVG was released for transformers 4.51.3")
    model.tie_weights()
    return model.eval()


def generate(kind, model_name, prompt=None, image=None, **settings):
    """Run OmniSVG once. kind "text" needs `prompt`, kind "image" needs `image` (float RGB(A) array, height x width x 3|4).
    Returns (svg text, candidates tried). Raises MissingModelError when files are missing, OmniSVGError when no candidate
    came out usable. The GPU is cleared before returning."""
    import torch
    import comfy.model_management as mm
    from PIL import Image
    from transformers import AutoProcessor, StoppingCriteria, StoppingCriteriaList

    p = clamp_generation_params(**settings)
    if kind == "text":
        user = [{"type": "text", "text": TEXT_INSTRUCTION.format(prompt=clean_prompt(prompt))}]
    elif kind == "image":
        if image is None:
            raise OmniSVGError("no image given")
        flat = flatten_pad_square(image, size=448, margin=0.0)   # transparent parts become white; a square input stays as it is
        user = [{"type": "text", "text": IMAGE_INSTRUCTION}, {"type": "image", "image": Image.fromarray((flat * 255 + 0.5).astype(np.uint8))}]
    else:
        raise ValueError(f"unknown kind '{kind}'")
    weights, processor_dir = resolve_weights(model_name)
    codec = OmniSVGCodec(MODELS[model_name]["size"])

    device = mm.get_torch_device()
    dtype = (torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported())
             else (torch.float16 if device.type == "cuda" else torch.float32))
    model = inputs = out = None
    try:
        mm.unload_all_models()                  # the weights need the card: let go of whatever ComfyUI keeps loaded
        mm.soft_empty_cache()
        processor = AutoProcessor.from_pretrained(str(processor_dir), local_files_only=True)
        processor.tokenizer.padding_side = "left"
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [m["image"] for m in user if m["type"] == "image"]
        inputs = processor(text=[text], images=images or None, padding=True, return_tensors="pt")
        model = _load_model(weights, device, dtype)
        # Keep only the inputs OmniSVG's reference inference passes; transformers 5.x's AutoProcessor also emits
        # mm_token_type_ids, which is unnecessary here and slows Qwen2.5-VL autoregressive decoding by ~45%.
        model_input_keys = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
        inputs = {k: (inputs[k].to(device, dtype=dtype) if k == "pixel_values" else inputs[k].to(device))
                  for k in model_input_keys if k in inputs}

        class Interrupted(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return torch.full((input_ids.shape[0],), bool(mm.processing_interrupted()), dtype=torch.bool, device=input_ids.device)

        torch.manual_seed(p["seed"])
        if device.type == "cuda":
            torch.cuda.manual_seed_all(p["seed"])
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=p["max_tokens"], do_sample=True, temperature=p["temperature"],
                                 top_p=p["top_p"], top_k=p["top_k"], repetition_penalty=p["repetition_penalty"],
                                 num_return_sequences=p["candidates"], eos_token_id=EOS_TOKEN_ID, pad_token_id=PAD_TOKEN_ID,
                                 use_cache=True, stopping_criteria=StoppingCriteriaList([Interrupted()]))
        mm.throw_exception_if_processing_interrupted()
        generated = out[:, inputs["input_ids"].shape[1]:].cpu().tolist()
    finally:
        del model, inputs, out
        gc.collect()
        try:
            mm.soft_empty_cache()
        except Exception as e:                  # noqa: BLE001 - cleanup must not hide the real error
            logging.debug("OmniSVG: soft_empty_cache failed (%s)", e)

    reasons = []
    for ids in generated:
        decoded = codec.decode([t for t in ids if t != PAD_TOKEN_ID])
        if not geometry_ok(decoded):
            reasons.append("no geometry")
            continue
        try:
            svg = sanitize_svg(decoded["svg"])
        except OmniSVGError as e:
            reasons.append(str(e))
            continue
        preview = render_preview(svg)
        if preview is not None and preview.mean() * 255 > EMPTY_RENDER_MEAN:
            reasons.append("blank picture")
            continue
        return svg, len(generated), preview
    raise OmniSVGError(f"OmniSVG produced no usable SVG in {len(generated)} candidate(s) ({'; '.join(sorted(set(reasons)))}). "
                       "Try another seed, more candidates, a higher max_tokens, or a clearer prompt / cleaner input image.")


# ----------------------------------------------------------------------------- nodes
def _sampling_inputs(temperature):
    """The settings both nodes share, in widget order."""
    return {
        "model": (list(MODELS), {"default": "OmniSVG1.1_4B",
                                 "tooltip": "OmniSVG1.1_4B: ~7.7 GB download, about 10-14 GB of VRAM. OmniSVG1.1_8B: ~17.2 GB download, about 18-22 GB of VRAM, richer drawings."}),
        "max_tokens": ("INT", {"default": LIMITS["max_tokens"][2], "min": LIMITS["max_tokens"][0], "max": LIMITS["max_tokens"][1],
                               "step": 64, "tooltip": "Longest SVG the model may write (tokens). Complex pictures need more; the model stops by itself when done."}),
        "temperature": ("FLOAT", {"default": temperature, "min": LIMITS["temperature"][0], "max": LIMITS["temperature"][1], "step": 0.05,
                                  "tooltip": "Lower = tidier and more repeatable, higher = more varied (and more broken drawings)."}),
        "top_p": ("FLOAT", {"default": LIMITS["top_p"][2], "min": LIMITS["top_p"][0], "max": LIMITS["top_p"][1], "step": 0.01}),
        "top_k": ("INT", {"default": LIMITS["top_k"][2], "min": LIMITS["top_k"][0], "max": LIMITS["top_k"][1]}),
        "repetition_penalty": ("FLOAT", {"default": LIMITS["repetition_penalty"][2], "min": LIMITS["repetition_penalty"][0],
                                         "max": LIMITS["repetition_penalty"][1], "step": 0.01}),
        "candidates": ("INT", {"default": LIMITS["candidates"][2], "min": LIMITS["candidates"][0], "max": LIMITS["candidates"][1],
                               "tooltip": "Drawings sampled in one go; the first usable one is kept."}),
        "seed": ("INT", {"default": 0, "min": 0, "max": LIMITS["seed"][1], "control_after_generate": True}),
    }


class OmniSVGImageToSVG:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), **_sampling_inputs(0.3)}}

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("SVG_String", "preview")
    FUNCTION = "run"
    CATEGORY = "comfyui_workflows/svg"
    DESCRIPTION = ("OmniSVG: redraws a picture as an SVG of semantic paths. Transparent parts become white and the picture is "
                   "fitted into a 448 px square first. Weights are read from models/omnisvg only (nothing is downloaded).")

    def run(self, image, model, max_tokens, temperature, top_p, top_k, repetition_penalty, candidates, seed):
        arr = image[0].detach().cpu().numpy().astype(np.float32)
        svg, _, preview = generate("image", model, image=arr, max_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=top_k,
                                   repetition_penalty=repetition_penalty, candidates=candidates, seed=seed)
        return _result(svg, preview)


class OmniSVGTextToSVG:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"multiline": True, "default": "a golden key icon, flat colours",
                                  "tooltip": "What the SVG should show. Short subjects work best (an icon, a logo, a simple scene)."}),
            **_sampling_inputs(0.5)}}

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("SVG_String", "preview")
    FUNCTION = "run"
    CATEGORY = "comfyui_workflows/svg"
    DESCRIPTION = "OmniSVG: writes an SVG of semantic paths from a text description. Weights are read from models/omnisvg only."

    def run(self, prompt, model, max_tokens, temperature, top_p, top_k, repetition_penalty, candidates, seed):
        svg, _, preview = generate("text", model, prompt=prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=top_k,
                                   repetition_penalty=repetition_penalty, candidates=candidates, seed=seed)
        return _result(svg, preview)


def _result(svg, preview=None):
    import torch
    if preview is None:
        preview = render_preview(svg)
    return (svg, torch.from_numpy(preview if preview is not None else placeholder_preview()))
