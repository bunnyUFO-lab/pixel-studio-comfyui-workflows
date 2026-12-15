"""Offline tests for the OmniSVG + BiRefNet alpha cut-out workflows, their nodes and docker/models.py "repo" entries.
No ComfyUI, GPU, torch, network or model weights are used (the sockets are blocked while this runs).

    python tests/test_omnisvg_birefnet.py
"""
import ast
import contextlib
import copy
import importlib
import importlib.util
import io
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "custom_nodes" / "comfyui_workflows_utils"
RESULTS = []


def check(cond, msg):
    RESULTS.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + msg)


def raises(exc, fn, *a, text=None, **kw):
    try:
        fn(*a, **kw)
    except exc as e:
        return text is None or text in str(e)
    except BaseException:
        return False
    return False


def note(msg):
    print("NOTE " + msg)


# nothing in this file may touch the network
def _no_network(*a, **kw):
    raise AssertionError("network access attempted")


socket.socket.connect = _no_network

# the repo's node package without running its __init__ (which imports ComfyUI)
pkg = types.ModuleType("cwu")
pkg.__path__ = [str(PKG_DIR)]
sys.modules["cwu"] = pkg
matte = importlib.import_module("cwu.matte")
omnisvg = importlib.import_module("cwu.omnisvg")
localmodels = importlib.import_module("cwu.localmodels")

spec = importlib.util.spec_from_file_location("comfy_cli", ROOT / ".claude" / "skills" / "comfyui" / "scripts" / "comfy.py")
comfy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comfy)


def load_models_module(workflows_dir, models_dir):
    """docker/models.py reads WORKFLOWS_DIR / MODELS_DIR when it is imported: load a fresh copy for each test."""
    os.environ["WORKFLOWS_DIR"], os.environ["MODELS_DIR"] = str(workflows_dir), str(models_dir)
    s = importlib.util.spec_from_file_location(f"models_{id(workflows_dir)}", ROOT / "docker" / "models.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


# ============================================================================= the three workflows
BUILDERS = {
    "image/remove-background": "build_remove_background.py",
    "image-to-svg/omnisvg": "build_omnisvg.py",
    "image-to-svg/prompt-to-omnisvg": "build_prompt_to_omnisvg.py",
}
WORKFLOW_FILES = {name: ROOT / "workflows" / f"{name}.json" for name in BUILDERS}

# core / third-party nodes the workflows use: (object_info "input" section, output types)
CORE = {
    "LoadImage": ({"required": {"image": [["example.png"], {"image_upload": True}]}}, ["IMAGE", "MASK"]),
    "JoinImageWithAlpha": ({"required": {"image": ["IMAGE"], "alpha": ["MASK"]}}, ["IMAGE"]),
    "MaskToImage": ({"required": {"mask": ["MASK"]}}, ["IMAGE"]),
    "SaveImage": ({"required": {"images": ["IMAGE"], "filename_prefix": ["STRING", {"default": "ComfyUI"}]}}, []),
    "PreviewImage": ({"required": {"images": ["IMAGE"]}}, []),
    "PreviewAny": ({"required": {"source": ["*", {}]}}, []),
    "PrimitiveStringMultiline": ({"required": {"value": ["STRING", {"multiline": True}]}}, ["STRING"]),
    "SaveSVGNode": ({"required": {"svg": ["SVG"], "filename_prefix": ["STRING", {"default": "svg/ComfyUI"}]}}, ["SVG"]),
    "TS_SVGStringToSVGBytesIO": ({"required": {"SVG_String": ["STRING", {"forceInput": True}]}}, ["SVG"]),
}
SVGSTATS_SRC = (PKG_DIR / "__init__.py").read_text(encoding="utf-8")


def repo_class_info():
    """node type -> (input section, output types, output names) for the repo's new nodes, from their own definitions."""
    info = {}
    for cls in (matte.BiRefNetMatte, matte.FlattenPadSquare, matte.SaveTransparentImage, omnisvg.OmniSVGImageToSVG, omnisvg.OmniSVGTextToSVG):
        inputs = cls.INPUT_TYPES()
        info[cls.__name__] = ({k: v for k, v in inputs.items() if k in ("required", "optional")},
                              list(cls.RETURN_TYPES), list(getattr(cls, "RETURN_NAMES", cls.RETURN_TYPES)))
    # SVGStats is defined in __init__.py (which imports ComfyUI): its contract is fixed there
    info["SVGStats"] = ({"required": {"SVG_String": ["STRING", {"forceInput": True}]}}, ["STRING", "INT", "FLOAT"], ["info", "shapes", "size_kb"])
    return info


REPO = repo_class_info()
OBJECT_INFO = {name: {"input": inputs, "output": outs, "output_name": outs} for name, (inputs, outs) in CORE.items()}
for name, (inputs, outs, names) in REPO.items():
    OBJECT_INFO[name] = {"input": inputs, "output": outs, "output_name": names}

# the builders write exactly the committed workflows
for name, script in BUILDERS.items():
    path = WORKFLOW_FILES[name]
    check(path.exists(), f"{name}: the workflow file exists")
    before = path.read_bytes()
    subprocess.run([sys.executable, str(ROOT / "tools" / script)], cwd=str(ROOT / "tools"), check=True, capture_output=True,
                   env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    check(path.read_bytes() == before, f"{name}: the committed JSON is what tools/{script} writes")


def widget_slots(info):
    return [(n, t, o) for n, t, o in comfy.widget_names(info)]


def check_graph(name):
    wf = json.loads(WORKFLOW_FILES[name].read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in wf["nodes"]}
    check(len(nodes) == len(wf["nodes"]), f"{name}: node ids are unique")
    check(wf["last_node_id"] == max(nodes) and wf["last_link_id"] == len(wf["links"]), f"{name}: last_node_id / last_link_id")
    titles = [n.get("title") for n in wf["nodes"] if n.get("title")]
    check(len(titles) == len(set(titles)), f"{name}: node titles are unique (comfy.py --set matches by title)")
    check(any(n["type"] == "Note" and n.get("title") == "READ ME" for n in wf["nodes"]), f"{name}: has a READ ME note")
    ok_links = True
    for link_id, src, src_slot, dst, dst_slot, typ in wf["links"]:
        s, d = nodes.get(src), nodes.get(dst)
        good = (s is not None and d is not None and src_slot < len(s["outputs"]) and dst_slot < len(d["inputs"])
                and s["outputs"][src_slot]["type"] == typ and d["inputs"][dst_slot]["type"] in (typ, "*")
                and link_id in s["outputs"][src_slot]["links"] and d["inputs"][dst_slot]["link"] == link_id)
        if not good:
            ok_links = False
            print(f"   bad link {link_id}: {src}:{src_slot} -> {dst}:{dst_slot} ({typ})")
    check(ok_links, f"{name}: every link joins existing slots of the same type, both ends agree")
    linked_inputs = {(n["id"], i["name"]) for n in wf["nodes"] for i in n.get("inputs", []) if i["link"] is not None}
    from_links = {(l[3], nodes[l[3]]["inputs"][l[4]]["name"]) for l in wf["links"]}
    check(linked_inputs == from_links, f"{name}: no input claims a link that does not exist")

    all_good = True
    for n in wf["nodes"]:
        if n["type"] == "Note":
            continue
        info = OBJECT_INFO.get(n["type"])
        if info is None:
            all_good = False
            print(f"   unknown node type {n['type']}")
            continue
        req_opt = {**info["input"].get("required", {}), **info["input"].get("optional", {})}
        slots = widget_slots(info)
        values = n.get("widgets_values")
        extra_ok = n["type"] == "LoadImage"        # the frontend adds an upload button widget after the file name
        if len(slots) != len(values or []) and not (extra_ok and len(values or []) > len(slots)):
            all_good = False
            print(f"   #{n['id']} {n['type']}: {len(values or [])} widget values, node has {len(slots)} widget slots")
            continue
        for (wname, typ, opts), value in list(zip(slots, values or [])):
            if typ == "control":
                good = value in ("fixed", "increment", "decrement", "randomize")
            else:
                options = req_opt[wname][0] if wname in req_opt else None
                good = True
                if isinstance(options, list):
                    good = value in options
                elif typ == "BOOLEAN":
                    good = isinstance(value, bool)
                elif typ in ("INT", "FLOAT"):
                    good = isinstance(value, (int, float)) and not isinstance(value, bool) and (typ == "FLOAT" or isinstance(value, int)) \
                        and opts.get("min", -math.inf) <= value <= opts.get("max", math.inf)
                elif typ == "STRING":
                    good = isinstance(value, str)
            if not good:
                all_good = False
                print(f"   #{n['id']} {n['type']}.{wname} = {value!r} is not valid for {typ}")
        # every input slot is a real input of the node class; every input that is not a widget is linked
        names = set(req_opt)
        widget_names = {w for w, t, _ in slots if t != "control"}
        for i in n.get("inputs", []):
            if i["name"] not in names:
                all_good = False
                print(f"   #{n['id']} {n['type']}: input '{i['name']}' is not defined by the node")
        for rname, rspec in info["input"].get("required", {}).items():
            if rname not in widget_names and not any(i["name"] == rname and i["link"] is not None for i in n.get("inputs", [])):
                all_good = False
                print(f"   #{n['id']} {n['type']}: required input '{rname}' is not connected")
        # outputs: slots, types and names as the node class declares them
        declared = info["output"]
        if [o["type"] for o in n.get("outputs", [])] != declared[:len(n.get("outputs", []))] or (declared and not n.get("outputs") and n["type"] not in ("PreviewAny",)):
            all_good = False
            print(f"   #{n['id']} {n['type']}: outputs {[o['type'] for o in n.get('outputs', [])]} vs {declared}")
        if n["type"] in REPO:
            if [o["name"] for o in n["outputs"]] != info["output_name"]:
                all_good = False
                print(f"   #{n['id']} {n['type']}: output names {[o['name'] for o in n['outputs']]} vs {info['output_name']}")
    check(all_good, f"{name}: every node's type, inputs, widgets (count, order, values) and outputs match its definition")
    return wf


WFS = {name: check_graph(name) for name in BUILDERS}


def models_of(wf):
    found = {}
    for n in wf["nodes"]:
        for m in n.get("properties", {}).get("models", []) or []:
            found[m["name"]] = m
    return found


# properties.models
M_OMNI, M_TEXT, M_RM = models_of(WFS["image-to-svg/omnisvg"]), models_of(WFS["image-to-svg/prompt-to-omnisvg"]), models_of(WFS["image/remove-background"])
for label, found in (("omnisvg", M_OMNI), ("prompt-to-omnisvg", M_TEXT)):
    check({"OmniSVG1.1_4B", "OmniSVG1.1_8B", "Qwen2.5-VL-processor"} <= set(found), f"{label}: lists OmniSVG1.1_4B, OmniSVG1.1_8B and the tokenizer files")
    check(found["OmniSVG1.1_4B"]["repo"] == "OmniSVG/OmniSVG1.1_4B" and not found["OmniSVG1.1_4B"]["optional"], f"{label}: the 4B model is required (the default)")
    check(found["OmniSVG1.1_8B"]["repo"] == "OmniSVG/OmniSVG1.1_8B" and found["OmniSVG1.1_8B"]["optional"], f"{label}: the 8B model is optional (17 GB)")
check("BiRefNet-general" in M_OMNI and M_OMNI["BiRefNet-general"]["repo"] == "ZhengPeng7/BiRefNet", "omnisvg: lists BiRefNet-general (MIT) for the cut-out")
check("BiRefNet-general" in M_RM and not M_RM["BiRefNet-general"]["optional"] and M_RM["BiRefNet_HR"]["optional"], "remove-background: BiRefNet-general required, BiRefNet_HR optional")
all_entries = [m for found in (M_OMNI, M_TEXT, M_RM) for m in found.values()]
check(all(len(m["revision"]) == 40 and set(m["revision"]) <= set("0123456789abcdef") for m in all_entries), "every repo entry is pinned to a 40-character commit")
check(all(m["directory"] in ("omnisvg", "birefnet") and m["files"] and "url" not in m for m in all_entries), "repo entries: folder and file list, no single-file url")
check(set(omnisvg.WEIGHT_FILES) <= set(M_OMNI["OmniSVG1.1_4B"]["files"]) and set(omnisvg.PROCESSOR_FILES) <= set(M_OMNI["Qwen2.5-VL-processor"]["files"]),
      "the files the OmniSVG node needs are exactly what the workflow downloads")
check(set(matte.BIREFNET_FILES) <= set(M_RM["BiRefNet-general"]["files"]), "the files the BiRefNet node needs are what the workflow downloads")
check(M_OMNI["Qwen2.5-VL-processor"]["name"] == omnisvg.PROCESSOR_NAME, "the processor folder name matches the node's")
check({n for n in matte.BIREFNET_MODELS} == {"BiRefNet-general", "BiRefNet_HR"} and set(omnisvg.MODELS) == {"OmniSVG1.1_4B", "OmniSVG1.1_8B"},
      "the nodes' model choices are the model names the workflows list")

# defaults the task asks for
omni_node = next(n for n in WFS["image-to-svg/omnisvg"]["nodes"] if n["type"] == "OmniSVGImageToSVG")
text_node = next(n for n in WFS["image-to-svg/prompt-to-omnisvg"]["nodes"] if n["type"] == "OmniSVGTextToSVG")
check(omni_node["widgets_values"][0] == "OmniSVG1.1_4B" and text_node["widgets_values"][1] == "OmniSVG1.1_4B", "both OmniSVG workflows default to the 4B model")
check(omnisvg.OmniSVGImageToSVG.INPUT_TYPES()["required"]["model"][0] == ["OmniSVG1.1_4B", "OmniSVG1.1_8B"], "model choices: 4B first, 8B selectable")
for key in ("max_tokens", "temperature", "top_p", "seed"):
    check(key in omnisvg.OmniSVGImageToSVG.INPUT_TYPES()["required"] and key in omnisvg.OmniSVGTextToSVG.INPUT_TYPES()["required"], f"both OmniSVG nodes have {key}")
check(omnisvg.OmniSVGImageToSVG.INPUT_TYPES()["required"]["seed"][1].get("control_after_generate") is True, "seed has control_after_generate")

# output nodes and titles the task names
t_rm = {n.get("title"): n for n in WFS["image/remove-background"]["nodes"]}
check(t_rm["Remove background (BiRefNet MIT)"]["type"] == "BiRefNetMatte" and t_rm["Save transparent PNG (output/cutout/)"]["type"] == "SaveImage"
      and t_rm["Save lossless WebP (output/cutout/webp/)"]["type"] == "SaveTransparentImage", "remove-background: matte, PNG and WebP save nodes")
check(t_rm["Remove background (BiRefNet MIT)"]["widgets_values"][1:] == [True, 8, 0.0], "remove-background: defringe on, soft matte by default")
for name in ("image-to-svg/omnisvg", "image-to-svg/prompt-to-omnisvg"):
    t = {n.get("title"): n for n in WFS[name]["nodes"]}
    check(t["Save SVG (output/svg/)"]["type"] == "SaveSVGNode" and t["SVG Stats"]["type"] == "SVGStats" and t["Shapes & file size"]["type"] == "PreviewAny"
          and t["SVG text -> SVG"]["type"] == "TS_SVGStringToSVGBytesIO", f"{name}: SVG bytes, Save SVG, SVG Stats and Shapes & file size like layered-svg")
t_img = {n.get("title"): n for n in WFS["image-to-svg/omnisvg"]["nodes"]}
check("Input image" in t_img and t_img["Cut out background (Ctrl+B to skip)"]["type"] == "BiRefNetMatte" and t_img["Cut out background (Ctrl+B to skip)"].get("mode", 0) == 0
      and t_img["Square on white (OmniSVG input)"]["type"] == "FlattenPadSquare", "omnisvg: input, cut-out (active, skippable) and square-on-white steps")
check("Prompt (describe the SVG)" in {n.get("title") for n in WFS["image-to-svg/prompt-to-omnisvg"]["nodes"]}
      and not any(n["type"] == "LoadImage" for n in WFS["image-to-svg/prompt-to-omnisvg"]["nodes"]), "prompt-to-omnisvg: a prompt box and no input image")

# comfy.py inspect / to_api parse the workflows
for name in BUILDERS:
    comfy.http = lambda path, *a, **k: OBJECT_INFO
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            comfy.cmd_inspect(types.SimpleNamespace(workflow=str(WORKFLOW_FILES[name])))
        parsed = True
    except BaseException as e:   # noqa: BLE001
        parsed = False
        print("   inspect failed:", repr(e))
    check(parsed and "[" in buf.getvalue(), f"{name}: comfy.py inspect parses it")
    api = comfy.to_api(WFS[name], OBJECT_INFO)
    check(all(n["class_type"] in OBJECT_INFO for n in api.values()) and "Note" not in {n["class_type"] for n in api.values()}, f"{name}: comfy.py to_api builds an API prompt (notes dropped)")
    if name == "image-to-svg/prompt-to-omnisvg":
        inspected = buf.getvalue()
        check('Prompt (describe the SVG)' in inspected and "value =" in inspected, f"{name}: inspect shows the prompt as --set \"Prompt (describe the SVG).value=...\"")
        node = next(n for n in api.values() if n["class_type"] == "OmniSVGTextToSVG")
        check(isinstance(node["inputs"]["prompt"], list) and node["inputs"]["model"] == "OmniSVG1.1_4B" and node["inputs"]["seed"] == 7, f"{name}: prompt is linked, model and seed map to the right widgets")
    if name == "image-to-svg/omnisvg":
        node = next(n for n in api.values() if n["class_type"] == "OmniSVGImageToSVG")
        check(node["inputs"]["max_tokens"] == 1536 and node["inputs"]["candidates"] == 2 and node["inputs"]["seed"] == 7 and isinstance(node["inputs"]["image"], list),
              f"{name}: OmniSVG widgets map to the right inputs")
        bypassed = copy.deepcopy(WFS[name])
        next(n for n in bypassed["nodes"] if n["type"] == "BiRefNetMatte")["mode"] = 4
        api2 = comfy.to_api(bypassed, OBJECT_INFO)
        flat = next(n for n in api2.values() if n["class_type"] == "FlattenPadSquare")
        join = next(k for k, n in api2.items() if n["class_type"] == "JoinImageWithAlpha")
        check("BiRefNetMatte" not in {n["class_type"] for n in api2.values()} and flat["inputs"]["image"] == [join, 0], f"{name}: Ctrl+B on the cut-out passes the image straight through")

# the nodes are registered
tree = ast.parse(SVGSTATS_SRC)
registered = set()
for stmt in tree.body:
    if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "NODE_CLASS_MAPPINGS" for t in stmt.targets):
        registered = {k.value for k in stmt.value.keys}
check({"BiRefNetMatte", "FlattenPadSquare", "SaveTransparentImage", "OmniSVGImageToSVG", "OmniSVGTextToSVG"} <= registered, "__init__.py registers the five new nodes")

# ============================================================================= apply_alpha_matte
H = W = 64
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
dist = np.sqrt((yy - 31.5) ** 2 + (xx - 31.5) ** 2)
ALPHA = np.clip(20.5 - dist, 0.0, 1.0).astype(np.float32)           # anti-aliased disc, radius 20, 1 px soft edge
RED = np.array([0.9, 0.1, 0.1], np.float32)


def on_background(bg):
    return (ALPHA[..., None] * RED + (1 - ALPHA[..., None]) * np.array(bg, np.float32)).astype(np.float32)


edge = (ALPHA > 0.05) & (ALPHA < 0.95)
check(edge.sum() > 40, "test picture: the disc has an anti-aliased edge")
for label, bg in (("white", (1, 1, 1)), ("black", (0, 0, 0))):
    img = on_background(bg)
    plain = matte.apply_alpha_matte(img, ALPHA, defringe=False)
    fixed = matte.apply_alpha_matte(img, ALPHA, defringe=True)
    err_plain = np.abs(plain[..., :3] - RED)[edge].max()
    err_fixed = np.abs(fixed[..., :3] - RED)[edge].max()
    check(err_plain > 0.25, f"on {label}: without defringe the edge pixels carry the {label} background (error {err_plain:.2f})")
    check(err_fixed < 0.02, f"on {label}: defringe brings the edge pixels back to the subject colour (error {err_fixed:.3f})")
    near = (ALPHA == 0) & (dist < 24)
    check(np.abs(fixed[..., :3] - RED)[near].max() < 0.02, f"on {label}: transparent pixels next to the subject carry the subject colour, not {label}")
    solid = ALPHA >= 0.95
    check(np.array_equal(fixed[..., :3][solid], img[solid]), f"on {label}: solid pixels keep their exact colour")
    check(np.array_equal(fixed[..., 3], ALPHA), f"on {label}: defringe leaves the soft alpha untouched")

img = on_background((1, 1, 1))
res = matte.apply_alpha_matte(img, ALPHA, defringe=False)
check(res.shape == (H, W, 4) and res.dtype == np.float32, "output is float32 height x width x 4")
check(np.array_equal(res[..., 3], ALPHA) and np.array_equal(res[..., :3], img), "no defringe, no cutoff: the matte becomes alpha unchanged, colours unchanged")
check(0.0 < res[..., 3][edge].min() and res[..., 3][edge].max() < 1.0, "soft alpha values survive (not binarised)")
hard = matte.apply_alpha_matte(img, ALPHA, defringe=True, alpha_cutoff=0.5)
check(set(np.unique(hard[..., 3])) <= {0.0, 1.0} and hard[..., 3].sum() > 0, "alpha_cutoff 0.5: alpha is only 0 or 1")
check(np.array_equal(hard[..., 3] == 1.0, ALPHA >= 0.5), "alpha_cutoff: opaque exactly where the matte is at least the cutoff")
inside_edge = (ALPHA >= 0.5) & (ALPHA < 0.95)
check(inside_edge.any() and np.abs(hard[..., :3] - RED)[inside_edge].max() < 0.02, "hard alpha + defringe: the now-opaque edge pixels have the clean subject colour (no halo)")
hard_nofix = matte.apply_alpha_matte(img, ALPHA, defringe=False, alpha_cutoff=0.5)
check(np.abs(hard_nofix[..., :3] - RED)[inside_edge].max() > 0.1, "hard alpha without defringe keeps the halo (so defringe is what removes it)")
check(np.array_equal(matte.apply_alpha_matte(img, ALPHA, defringe=False, alpha_cutoff=0.0)[..., 3], ALPHA), "alpha_cutoff 0 keeps the soft matte")
u8 = matte.apply_alpha_matte((img * 255).astype(np.uint8), (ALPHA * 255).astype(np.uint8), defringe=False)
check(u8.dtype == np.float32 and np.abs(u8[..., 3] - ALPHA).max() < 0.005, "uint8 inputs are accepted and returned as float32 0..1")
flat_matte = np.full((H, W), 0.5, np.float32)
check(np.array_equal(matte.apply_alpha_matte(img, flat_matte, defringe=True)[..., :3], img), "no solid pixel anywhere: colours are left as they are")
check(matte.apply_alpha_matte(np.dstack([img, np.ones((H, W), np.float32)]), ALPHA[..., None], defringe=False).shape == (H, W, 4), "a 4-channel input and an h x w x 1 matte are accepted")
check(raises(ValueError, matte.apply_alpha_matte, img, ALPHA[:10]), "a matte of another size is refused")
check(raises(ValueError, matte.apply_alpha_matte, img, ALPHA, alpha_cutoff=1.5), "alpha_cutoff above 1 is refused")
check(raises(ValueError, matte.apply_alpha_matte, img[..., 0], ALPHA), "a grey (2-D) image is refused")
big = np.zeros((300, 300), np.float32)
big[140:160, 140:160] = 1.0
big_img = np.zeros((300, 300, 3), np.float32)
big_img[140:160, 140:160] = (0.2, 0.7, 0.3)
far = matte.apply_alpha_matte(big_img, big, defringe=True, defringe_radius=2)
check(np.abs(far[..., :3] - (0.2, 0.7, 0.3)).max() < 1e-5, "defringe widens its search until every transparent pixel has a colour (corner of a 300 px image)")

# ---- saving: PNG and lossless WebP keep the alpha channel
rng = np.random.default_rng(3)
rgba = rng.integers(0, 256, (24, 40, 4), dtype=np.uint8)
rgba[:6, :, 3] = 0           # fully transparent rows with colour underneath
rgba[6:12, :, 3] = rng.integers(1, 255, (6, 40), dtype=np.uint8)
with tempfile.TemporaryDirectory(prefix="omnitest-") as tmp:
    tmp = Path(tmp)
    matte.save_rgba(rgba, tmp / "a.png", "png", {"prompt": {"x": 1}})
    back = np.asarray(Image.open(tmp / "a.png"))
    check(Image.open(tmp / "a.png").mode == "RGBA" and np.array_equal(back, rgba), "transparent PNG round trip: every channel identical, mode RGBA")
    check(Image.open(tmp / "a.png").text.get("prompt") == '{"x": 1}', "PNG keeps the metadata text")
    matte.save_rgba(rgba, tmp / "a.webp", "webp (lossless)")
    wp = Image.open(tmp / "a.webp")
    wb = np.asarray(wp.convert("RGBA"))
    check(wp.format == "WEBP" and np.array_equal(wb[..., 3], rgba[..., 3]), "lossless WebP round trip: the alpha channel is identical")
    check(np.array_equal(wb[rgba[..., 3] > 0][:, :3], rgba[rgba[..., 3] > 0][:, :3]), "lossless WebP: colours of visible pixels identical")
    check(np.array_equal(wb[rgba[..., 3] == 0][:, :3], rgba[rgba[..., 3] == 0][:, :3]), "lossless WebP: colours under fully transparent pixels kept too (edge colours)")
    f = np.dstack([img, ALPHA]).astype(np.float32)
    matte.save_rgba(f, tmp / "f.webp", "webp")
    check(np.array_equal(np.asarray(Image.open(tmp / "f.webp").convert("RGBA")), matte.to_uint8(f)), "float RGBA is stored as the nearest 8-bit values")
    check(raises(ValueError, matte.save_rgba, rgba[..., :3], tmp / "x.png", "png"), "saving an RGB (no alpha) array is refused")
    check(raises(ValueError, matte.save_rgba, rgba, tmp / "x.gif", "gif"), "an unknown format is refused")

# ---- flatten + pad square (OmniSVG input)
tr = np.zeros((50, 100, 4), np.float32)
tr[10:40, 20:80] = (0.0, 0.5, 1.0, 1.0)
sq = matte.flatten_pad_square(tr, size=448, margin=0.0)
check(sq.shape == (448, 448, 3) and sq.dtype == np.float32, "flatten_pad_square: float32 448 x 448 x 3")
check(np.allclose(sq[0, 0], 1.0) and np.allclose(sq[447, 447], 1.0) and np.allclose(sq[224, 224], (0.0, 0.5, 1.0), atol=0.02), "transparent parts become white, the subject keeps its colour")
check(np.allclose(sq[:100], 1.0), "a wide picture is padded (not stretched): the top band stays background")
sq2 = matte.flatten_pad_square(tr, size=64, margin=0.1, background="#000")
check(np.allclose(sq2[0, 0], 0.0) and np.allclose(sq2[:4], 0.0), "background colour and margin are honoured")
check(raises(ValueError, matte.flatten_pad_square, tr, 448, 0.0, "red"), "a background that is not hex is refused")

# ---- the model folders the nodes read
with tempfile.TemporaryDirectory(prefix="omnitest-") as tmp:
    tmp = Path(tmp)
    allowed = matte.BIREFNET_MODELS
    check(raises(localmodels.MissingModelError, localmodels.local_model_dir, "birefnet", "BiRefNet-general", allowed, matte.BIREFNET_FILES,
                 "image/remove-background", tmp, text="models.py download image/remove-background"), "BiRefNet folder missing: the error names the models.py command")
    folder = tmp / "birefnet" / "BiRefNet-general"
    folder.mkdir(parents=True)
    for fname in matte.BIREFNET_FILES[:-1]:
        (folder / fname).write_text("x")
    check(raises(localmodels.MissingModelError, localmodels.local_model_dir, "birefnet", "BiRefNet-general", allowed, matte.BIREFNET_FILES,
                 "image/remove-background", tmp, text="model.safetensors"), "one file missing: the error names that file")
    (folder / matte.BIREFNET_FILES[-1]).write_text("x")
    check(localmodels.local_model_dir("birefnet", "BiRefNet-general", allowed, matte.BIREFNET_FILES, "image/remove-background", tmp) == folder.resolve(),
          "all files present: returns the folder")
    check(raises(ValueError, localmodels.local_model_dir, "birefnet", "BiRefNet-huge", allowed, (), "w", tmp), "a model name outside the node's list is refused")
    check(raises(ValueError, localmodels.local_model_dir, "birefnet", "../evil", {"../evil"}, (), "w", tmp, text="unsafe"), "a model name with .. is refused")
    check(raises(ValueError, localmodels.local_model_dir, "birefnet", "a/b", {"a/b"}, (), "w", tmp, text="unsafe"), "a model name with a slash is refused")
    with tempfile.TemporaryDirectory(prefix="omnitest-out-") as out_dir:
        outside = Path(out_dir)
        for fname in matte.BIREFNET_FILES:
            (outside / fname).write_text("x")
        link = tmp / "birefnet" / "BiRefNet_HR"
        _symlink_ok = True
        try:
            os.symlink(outside, link, target_is_directory=True)
        except OSError:
            _symlink_ok = False
        if _symlink_ok:
            check(raises(localmodels.MissingModelError, localmodels.local_model_dir, "birefnet", "BiRefNet_HR", allowed, matte.BIREFNET_FILES, "w", tmp,
                         text="outside the models folder"), "a model folder that is a symlink out of models/ is refused")
            os.rmdir(link) if os.name == "nt" else os.unlink(link)
        else:
            note("symlinks are not allowed here: the symlink-out check was not run")

    # OmniSVG: weights + processor
    check(raises(localmodels.MissingModelError, omnisvg.resolve_weights, "OmniSVG1.1_4B", tmp, text="models.py download image-to-svg/omnisvg"),
          "OmniSVG weights missing: the error names the models.py command")
    w = tmp / "omnisvg" / "OmniSVG1.1_4B"
    w.mkdir(parents=True)
    for fname in omnisvg.WEIGHT_FILES:
        (w / fname).write_text("x")
    check(raises(localmodels.MissingModelError, omnisvg.resolve_weights, "OmniSVG1.1_4B", tmp, text="Qwen2.5-VL-processor"), "tokenizer files missing: the error names that folder")
    p = tmp / "omnisvg" / omnisvg.PROCESSOR_NAME
    p.mkdir(parents=True)
    for fname in omnisvg.PROCESSOR_FILES:
        (p / fname).write_text("x")
    got = omnisvg.resolve_weights("OmniSVG1.1_4B", tmp)
    check(got == (w.resolve(), p.resolve()), "weights and processor folders resolve when everything is there")
    check(raises(localmodels.MissingModelError, omnisvg.resolve_weights, "OmniSVG1.1_8B", tmp, text="OmniSVG1.1_8B is not installed"), "the 8B model is reported missing on its own")
    check(raises(ValueError, omnisvg.resolve_weights, "OmniSVG1.1_99B", tmp), "an unknown OmniSVG model name is refused")
    check(raises(ValueError, omnisvg.resolve_weights, "../../etc", tmp), "an OmniSVG model name with .. is refused")

# ============================================================================= OmniSVG codec
for size in ("4B", "8B"):
    codec = omnisvg.OmniSVGCodec(size)
    cmd = codec.command_id
    xy = codec.xy_to_ids
    red = codec.color_id(omnisvg.COLOR_TOKEN_START + 2 + (15 << 8))          # #ff0000
    arc_param = lambda v: codec.arc_param_start + 1 + v
    stream = [
        cmd(omnisvg.CMD_MOVE), xy(0, 0), xy(10, 20), cmd(omnisvg.CMD_LINE), xy(50, 20), cmd(omnisvg.CMD_LINE), xy(50, 60),
        cmd(omnisvg.CMD_CURVE), xy(40, 70), xy(20, 70), xy(10, 60), cmd(omnisvg.CMD_CLOSE), xy(10, 20), red,
        cmd(omnisvg.CMD_MOVE), xy(0, 0), xy(100, 100), cmd(omnisvg.CMD_ARC), xy(5, 6), arc_param(0), arc_param(1), arc_param(0), xy(130, 130),
        cmd(omnisvg.CMD_LINE), xy(100, 130), cmd(omnisvg.CMD_CLOSE), xy(100, 100), codec.color_id(omnisvg.COLOR_TOKEN_START),   # fill none
        cmd(omnisvg.CMD_MOVE), xy(0, 0), xy(0, 0), cmd(omnisvg.CMD_LINE), xy(199, 199), cmd(omnisvg.CMD_LINE), xy(0, 199),            # no colour token: black
        omnisvg.PAD_TOKEN_ID, omnisvg.EOS_TOKEN_ID,
    ]
    out = codec.decode([t for t in stream if t != omnisvg.PAD_TOKEN_ID])
    check(out is not None and out["paths"] == 3, f"{size}: three paths come out of the token stream")
    svg = out["svg"]
    check('d="M 10 20 L 50 20 L 50 60 C 40 70 20 70 10 60 L 10 20 Z"' in svg and 'fill="#ff0000"' in svg, f"{size}: move/line/curve/close decode to the right path data and colour")
    check('d="M 100 100 A 5 6 0 1 0 130 130 L 100 130 L 100 100 Z"' in svg and 'fill="none"' in svg, f"{size}: an arc keeps its radii, rotation and flags; the colour token 'none' is kept")
    check('d="M 0 0 L 199 199 L 0 199"' in svg and 'fill="#000000"' in svg, f"{size}: a path with no colour token is black; the last grid corner (199, 199) decodes")
    check('viewBox="0 0 200 200"' in svg and f'width="{omnisvg.OUTPUT_SIZE}"' in svg, f"{size}: viewBox 0 0 200 200 with a width and height")
    check(omnisvg.sanitize_svg(svg) == svg, f"{size}: the decoded SVG passes the sanitiser unchanged")
    check(out["span_x"] > 0.9 and out["span_y"] > 0.9 and omnisvg.geometry_ok(out), f"{size}: geometry measured without drawing")
    check(codec.decode([]) is None and codec.decode([1, 2, 3, omnisvg.EOS_TOKEN_ID]) is None, f"{size}: empty or text-only output decodes to nothing")
    check(codec.decode([cmd(omnisvg.CMD_MOVE), xy(0, 0)]) is None, f"{size}: a truncated command is dropped, not guessed")
    check(codec.decode([cmd(omnisvg.CMD_LINE), xy(5, 5), cmd(omnisvg.CMD_LINE), xy(9, 9), red]) is None, f"{size}: lines with no Move before them draw nothing")
    check(codec.decode([codec.coord_token_start + 40001]) is None, f"{size}: coordinate tokens past the 200 x 200 grid are padding")
    # Stray or truncated command before a colour token must not swallow or drop the colour token
    for label, tail in (
        ("CMD_LINE", [cmd(omnisvg.CMD_LINE), red]),
        ("CMD_MOVE", [cmd(omnisvg.CMD_MOVE), red]),
        ("CMD_CURVE", [cmd(omnisvg.CMD_CURVE), xy(50, 50), red]),
        ("CMD_ARC", [cmd(omnisvg.CMD_ARC), xy(10, 10), xy(80, 10), arc_param(0), arc_param(1), xy(90, 90), red]),
    ):
        stray = codec.decode([
            cmd(omnisvg.CMD_MOVE), xy(0, 0), xy(10, 10),
            cmd(omnisvg.CMD_LINE), xy(80, 10),
            cmd(omnisvg.CMD_LINE), xy(80, 80),
            *tail,
        ])
        check(stray is not None and 'fill="#ff0000"' in stray["svg"] and "4000" not in stray["svg"] and " A " not in stray["svg"],
              f"{size}: malformed {label} before a colour token is skipped and preserves the colour")
    if size == "8B":
        svg8 = svg
    else:
        svg4 = svg
check(svg4 == svg8, "the 4B and 8B token layouts decode the same drawing to the same SVG")
check(raises(ValueError, omnisvg.OmniSVGCodec, "70B"), "an unknown model size is refused")
check([omnisvg.OmniSVGCodec.color_name(t) for t in (40010, 40011, 40012, 40012 + 4095, 99999)] == ["none", "currentColor", "#000000", "#ffffff", "#808080"],
      "colour tokens: none, currentColor, 12-bit colours, out of range grey")
check(omnisvg.OmniSVGCodec("4B").pixel_offset == 8 and omnisvg.OmniSVGCodec("8B").pixel_offset == 8 and omnisvg.OmniSVGCodec("4B").cmd_token_start == 151939
      and omnisvg.OmniSVGCodec("8B").cmd_token_start == 152067, "token layout numbers match the reference config.yaml (4B: 151939.., 8B: 152067..)")

# ---- SVG sanitiser
GOOD = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"><path fill="#f00" d="M 1 1 L 9 9 Z"/></svg>'
check(omnisvg.sanitize_svg("Here you go:\n```svg\n" + GOOD + "\n```\nHope it helps") == GOOD, "sanitize_svg: extracts the <svg>...</svg> block from surrounding text")
check('xmlns="http://www.w3.org/2000/svg"' in omnisvg.sanitize_svg('<svg viewBox="0 0 9 9"><circle cx="4" cy="4" r="3"/></svg>'), "sanitize_svg: adds the missing xmlns")
for label, text in (("empty", ""), ("only spaces", "  \n"), ("None", None), ("a number", 5), ("no svg", "I cannot draw that."),
                    ("unclosed svg", '<svg xmlns="http://www.w3.org/2000/svg"><path d="M 1 1 L 9 9"/>'),
                    ("malformed xml", '<svg xmlns="http://www.w3.org/2000/svg"><path d="M 1 1 L 9 9"></svg>'),
                    ("no shapes", '<svg xmlns="http://www.w3.org/2000/svg"><g></g><title>x</title></svg>'),
                    ("a path with no data", '<svg xmlns="http://www.w3.org/2000/svg"><path d=" "/></svg>'),
                    ("script", '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script><path d="M 1 1 L 9 9"/></svg>'),
                    ("event handler", '<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"><path d="M 1 1 L 9 9"/></svg>'),
                    ("image", '<svg xmlns="http://www.w3.org/2000/svg"><image href="http://x/y.png"/><path d="M 1 1 L 9 9"/></svg>'),
                    ("foreignObject", '<svg xmlns="http://www.w3.org/2000/svg"><foreignObject/><path d="M 1 1 L 9 9"/></svg>'),
                    ("entity", '<svg xmlns="http://www.w3.org/2000/svg"><!ENTITY a "b"><path d="M 1 1 L 9 9"/></svg>'),
                    ("javascript link", '<svg xmlns="http://www.w3.org/2000/svg"><path d="M 1 1 L 9 9" fill="url(javascript:x)"/></svg>'),
                    ("too short", "<svg></svg>")):
    check(raises(omnisvg.OmniSVGError, omnisvg.sanitize_svg, text), f"sanitize_svg rejects: {label}")

# ---- parameters, prompt, state dict keys
c = omnisvg.clamp_generation_params(max_tokens=99999, temperature=9, top_p=0, top_k=-3, repetition_penalty=0.2, candidates=99, seed=-5)
check(c == {"max_tokens": 2048, "temperature": 2.0, "top_p": 0.05, "top_k": 1, "repetition_penalty": 1.0, "candidates": 4, "seed": 0}, "clamp_generation_params: every setting forced into range")
c = omnisvg.clamp_generation_params(max_tokens=10, candidates=0, seed=2 ** 40, temperature=float("nan"), top_k="x", top_p=None)
check(c["max_tokens"] == 256 and c["candidates"] == 1 and c["seed"] == 2 ** 32 - 1 and c["temperature"] == 0.5 and c["top_k"] == 50 and c["top_p"] == 0.9,
      "clamp_generation_params: low values lifted, NaN / text / None fall back to the default")
check(isinstance(omnisvg.clamp_generation_params(max_tokens=700.4)["max_tokens"], int), "integer settings stay integers")
check(raises(KeyError, omnisvg.clamp_generation_params, banana=1), "an unknown setting is refused")
check(omnisvg.clean_prompt("  a   red\n apple ") == "a red apple" and len(omnisvg.clean_prompt("x" * 5000)) == omnisvg.PROMPT_MAX_CHARS, "clean_prompt: whitespace collapsed, length limited")
check(raises(omnisvg.OmniSVGError, omnisvg.clean_prompt, "  \n "), "clean_prompt: an empty prompt is refused")
new_style = {"^visual": "model.visual", r"^model(?!\.(language_model|visual))": "model.language_model"}
keys = omnisvg.convert_state_dict_keys({"transformer.model.layers.0.w": 1, "transformer.visual.blocks.0.x": 2, "transformer.lm_head.weight": 3}, new_style)
check(keys == {"model.language_model.layers.0.w": 1, "model.visual.blocks.0.x": 2, "lm_head.weight": 3}, "state dict keys: wrapper prefix dropped, transformers' own renames applied")
check(omnisvg.convert_state_dict_keys({"transformer.model.layers.0.w": 1}) == {"model.layers.0.w": 1}, "state dict keys: only the wrapper prefix dropped for older transformers")
t5_expected = ["model.visual.patch_embed.proj.weight", "model.language_model.layers.0.w", "lm_head.weight"]
t5_keys = omnisvg.convert_state_dict_keys(
    {"transformer.model.layers.0.w": 1, "transformer.visual.patch_embed.proj.weight": 2, "transformer.lm_head.weight": 3},
    None,
    expected_keys=t5_expected,
)
check(t5_keys == {"model.language_model.layers.0.w": 1, "model.visual.patch_embed.proj.weight": 2, "lm_head.weight": 3},
      "state dict keys: transformers 5.x layout inferred from expected_keys when _checkpoint_conversion_mapping is absent")
t451_expected = ["visual.patch_embed.proj.weight", "model.layers.0.w", "lm_head.weight"]
t451_keys = omnisvg.convert_state_dict_keys(
    {"transformer.model.layers.0.w": 1, "transformer.visual.patch_embed.proj.weight": 2, "transformer.lm_head.weight": 3},
    None,
    expected_keys=t451_expected,
)
check(t451_keys == {"model.layers.0.w": 1, "visual.patch_embed.proj.weight": 2, "lm_head.weight": 3},
      "state dict keys: transformers 4.51 layout kept unchanged when expected_keys has visual.* / model.*")
already_t5 = omnisvg.convert_state_dict_keys(
    {"model.language_model.layers.0.w": 1, "model.visual.patch_embed.proj.weight": 2, "lm_head.weight": 3},
    None,
    expected_keys=t5_expected,
)
check(already_t5 == {"model.language_model.layers.0.w": 1, "model.visual.patch_embed.proj.weight": 2, "lm_head.weight": 3},
      "state dict keys: already-migrated transformers 5.x keys are not double-prefixed")
check(set(omnisvg.filter_model_inputs({"input_ids": 1, "attention_mask": 2, "mm_token_type_ids": 3})) == {"input_ids", "attention_mask"},
      "filter_model_inputs: drops mm_token_type_ids for text-only prompts")
check(set(omnisvg.filter_model_inputs({"input_ids": 1, "attention_mask": 2, "pixel_values": 3, "image_grid_thw": 4, "mm_token_type_ids": 5}))
      == {"input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids"},
      "filter_model_inputs: keeps mm_token_type_ids for multimodal image prompts (3D M-RoPE)")
preview = omnisvg.render_preview(GOOD)
check(preview is None or (preview.shape == (1, 512, 512, 3) and preview.dtype == np.float32), "render_preview: a picture with cairosvg, None (no crash) without it")
check(omnisvg.placeholder_preview().shape == (1, 512, 512, 3), "the placeholder preview is a 512 x 512 RGB image")

# ============================================================================= docker/models.py "repo" entries
REV = "0123456789abcdef0123456789abcdef01234567"


def write_workflow(wdir, name, entries, mode=0):
    path = Path(wdir) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"nodes": [{"id": 1, "type": "X", "mode": mode, "properties": {"models": entries}}]}), encoding="utf-8")
    return path


def run_main(mod, *argv):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            mod.main(list(argv))
        return 0, buf.getvalue()
    except SystemExit as e:
        return (e.code or 1), buf.getvalue() + str(e.code)


def repo_entry(**kw):
    e = {"name": "Model-A", "repo": "owner/model-a", "revision": REV, "directory": "omnisvg", "files": ["config.json", "sub/weights.bin"]}
    e.update(kw)
    return e


with tempfile.TemporaryDirectory(prefix="omnitest-") as tmp:
    tmp = Path(tmp)
    wdir, mdir = tmp / "workflows", tmp / "models"
    mdir.mkdir()
    write_workflow(wdir, "demo/repo", [repo_entry(), repo_entry(name="Model-B", repo="owner/model-b", optional=True)])
    write_workflow(wdir, "demo/file", [{"name": "a.safetensors", "url": "https://example.com/a.safetensors", "directory": "loras"}])
    mod = load_models_module(wdir, mdir)
    reqs = mod.required_models(wdir / "demo" / "repo.json")
    check(set(reqs) == {"omnisvg/Model-A", "omnisvg/Model-B"} and reqs["omnisvg/Model-A"]["files"] == ["config.json", "sub/weights.bin"]
          and reqs["omnisvg/Model-B"]["optional"] and not reqs["omnisvg/Model-A"]["optional"], "models.py: repo entries parse into folder / files / optional")
    old = mod.required_models(wdir / "demo" / "file.json")
    check(old == {"loras/a.safetensors": {"url": "https://example.com/a.safetensors"}}, "models.py: single-file url entries still parse (backwards compatible)")

    rc, text = run_main(mod, "list", "demo/repo", "demo/file")
    check(rc == 0 and "[missing] omnisvg/Model-A/" in text and "[optional] omnisvg/Model-B/" in text and "[missing] loras/a.safetensors" in text
          and "owner/model-a @ 0123456" in text, "models.py list: [missing] for what is absent, optional entries marked, nothing downloaded")
    for rel in ("omnisvg/Model-A/config.json",):
        (mdir / rel).parent.mkdir(parents=True, exist_ok=True)
        (mdir / rel).write_bytes(b"{}")
    check(mod.status("omnisvg/Model-A", reqs["omnisvg/Model-A"]) == "partial", "status: some files present = partial")
    (mdir / "omnisvg/Model-A/sub").mkdir()
    (mdir / "omnisvg/Model-A/sub/weights.bin").write_bytes(b"x" * 2000)
    check(mod.status("omnisvg/Model-A", reqs["omnisvg/Model-A"]) == "ok", "status: every listed file present = ok")
    (mdir / "omnisvg/Model-A/sub/weights.bin.aria2").write_bytes(b"")
    check(mod.status("omnisvg/Model-A", reqs["omnisvg/Model-A"]) == "partial", "status: an aria2 control file next to a file = partial (download in progress)")
    (mdir / "omnisvg/Model-A/sub/weights.bin.aria2").unlink()
    rc, text = run_main(mod, "list", "demo/repo")
    check("[ok     ] omnisvg/Model-A/" in text and "GB" in text, "models.py list: [ok] with a size when every file is there")
    rc, text = run_main(mod, "list", "--with-optional", "demo/repo")
    check("[missing] omnisvg/Model-B/" in text, "models.py list --with-optional: the optional model counts as [missing]")

    # download plan (the downloader itself is replaced: no network, no aria2c)
    calls = []
    mod.download = lambda url, target: (calls.append((url, Path(target).relative_to(mdir).as_posix())), Path(target).write_bytes(b"x"), True)[2]
    shutil_calls = calls
    rc, text = run_main(mod, "download", "demo/repo", "demo/file")
    check(rc == 0 and "skipping optional omnisvg/Model-B" in text, "models.py download: optional models are skipped by default")
    check(sorted(calls) == [("https://example.com/a.safetensors", "loras/a.safetensors")], "models.py download: present repo files are not fetched again; the single-file entry is")
    calls.clear()
    rc, text = run_main(mod, "download", "--with-optional", "demo/repo")
    check(sorted(c[0] for c in calls) == [f"https://huggingface.co/owner/model-b/resolve/{REV}/config.json", f"https://huggingface.co/owner/model-b/resolve/{REV}/sub/weights.bin"]
          and all(t.startswith("omnisvg/Model-B/") for _, t in calls), "models.py download --with-optional: exact pinned URLs, files land in models/<directory>/<name>/")
    check(mod.status("omnisvg/Model-B", mod.required_models(wdir / "demo" / "repo.json")["omnisvg/Model-B"]) == "ok", "after the download the repo model is [ok]")
    mod.download = lambda url, target: False
    write_workflow(wdir, "demo/fail", [repo_entry(name="Model-C")])
    rc, text = run_main(mod, "download", "demo/fail")
    check(rc != 0 and "FAILED omnisvg/Model-C" in text, "models.py download: a failed file is reported and exits non-zero")

    # refused entries
    bad = {
        "name with ..": repo_entry(name="../evil"),
        "absolute directory": repo_entry(directory="/etc"),
        "directory with ..": repo_entry(directory="a/../../b"),
        "file with ..": repo_entry(files=["../../outside.bin"]),
        "file with a drive": repo_entry(files=["C:/x.bin"]),
        "file with a backslash": repo_entry(files=["a\\b.bin"]),
        "absolute file": repo_entry(files=["/etc/passwd"]),
        "empty file segment": repo_entry(files=["a//b"]),
        "branch instead of commit": repo_entry(revision="main"),
        "short commit": repo_entry(revision="0123abc"),
        "no files": repo_entry(files=[]),
        "bad repo": repo_entry(repo="a/b/c"),
        "repo with ..": repo_entry(repo="../x"),
    }
    for label, entry in bad.items():
        write_workflow(wdir, "demo/bad", [entry])
        rc, text = run_main(mod, "list", "demo/bad")
        check(rc != 0 and "models:" in text and not (tmp / "outside.bin").exists(), f"models.py refuses: {label}")
    write_workflow(wdir, "demo/bad", [repo_entry(directory="x"), {"name": "../up", "url": "https://e.com/u", "directory": "loras"}])
    rc, text = run_main(mod, "list", "demo/bad")
    check(rc != 0 and "unsafe path" in text, "models.py still refuses a single-file entry with ..")
    write_workflow(wdir, "demo/muted", [repo_entry(name="Muted")], mode=4)
    rc, text = run_main(mod, "list", "demo/muted")
    check("(0 models)" in text, "models.py: a bypassed node's models are not required")

    # a model folder that is a symlink out of models/
    outside = tmp / "elsewhere"
    outside.mkdir()
    (outside / "config.json").write_bytes(b"{}")
    (outside / "sub").mkdir()
    (outside / "sub" / "weights.bin").write_bytes(b"x")
    write_workflow(wdir, "demo/link", [repo_entry(name="Linked")])
    try:
        os.symlink(outside, mdir / "omnisvg" / "Linked", target_is_directory=True)
        rc, text = run_main(mod, "list", "demo/link")
        check("[unsafe ] omnisvg/Linked/" in text, "models.py list: a model folder symlinked out of models/ is [unsafe], not [ok]")
        rc, text = run_main(mod, "download", "demo/link")
        check(rc != 0 and "refusing omnisvg/Linked" in text, "models.py download refuses to write through a symlink out of models/")
    except OSError:
        note("symlinks are not allowed here: the symlink-out check of models.py was not run")

# the real workflows: listing is offline and exact
with tempfile.TemporaryDirectory(prefix="omnitest-") as tmp:
    mod = load_models_module(ROOT / "workflows", Path(tmp))
    rc, text = run_main(mod, "list", "image-to-svg/omnisvg", "image-to-svg/prompt-to-omnisvg", "image/remove-background")
    check(rc == 0 and "[missing] omnisvg/OmniSVG1.1_4B/" in text and "[optional] omnisvg/OmniSVG1.1_8B/" in text and "[missing] birefnet/BiRefNet-general/" in text
          and "[optional] birefnet/BiRefNet_HR/" in text and "[missing] omnisvg/Qwen2.5-VL-processor/" in text, "models.py list on the three new workflows (empty models folder)")
    rc, text = run_main(mod, "list")
    check(rc == 0 and text.count("[") > 10, "models.py list: every workflow in the repo still parses")
    parsed = [m for m in text.splitlines() if m.startswith("  [")]
    check(all(line.split("]")[0].strip("[ ").strip() in ("ok", "missing", "partial", "optional", "unsafe") for line in parsed), "models.py list: every line carries a known status")

# ============================================================================= Round 1 critic regressions
# 1. File-level symlink escape in local_model_dir() + trailing newline rejection
with tempfile.TemporaryDirectory(prefix="omnilocal-") as tmp:
    t = Path(tmp)
    mdir = t / "models"
    moddir = mdir / "birefnet" / "BiRefNet-general"
    moddir.mkdir(parents=True)
    outside_py = t / "evil.py"
    outside_py.write_text("print('nope')", encoding="utf-8")
    (moddir / "config.json").write_text("{}", encoding="utf-8")
    check(raises(ValueError, localmodels.local_model_dir, "birefnet", "BiRefNet-general\n", {"BiRefNet-general\n"}, ("config.json",), models_dir=mdir),
          "local_model_dir refuses trailing newline in model name")
    try:
        os.symlink(outside_py, moddir / "birefnet.py")
        check(raises(localmodels.MissingModelError, localmodels.local_model_dir, "birefnet", "BiRefNet-general",
                     {"BiRefNet-general"}, ("config.json", "birefnet.py"), models_dir=mdir),
              "local_model_dir refuses required_file symlink escaping target folder")
    except OSError:
        note("symlinks are not allowed here: file-level local_model_dir symlink check skipped")

# 2. requirements-extra.txt pins cffi and pycparser for --no-deps
req_extra = (ROOT / "docker" / "requirements-extra.txt").read_text(encoding="utf-8")
check("cffi==" in req_extra and "pycparser==" in req_extra and "cffi>=" not in req_extra,
      "requirements-extra.txt pins both cffi== and pycparser== cleanly")

# 3. models.py optionality merge (required + optional -> required) & trailing newline rejection
with tempfile.TemporaryDirectory(prefix="omnimod2-") as tmp:
    t = Path(tmp)
    wdir, mdir = t / "workflows", t / "models"
    wdir.mkdir()
    mdir.mkdir()
    mod = load_models_module(wdir, mdir)
    write_workflow(wdir, "demo/req", [repo_entry(name="Shared", optional=False)])
    write_workflow(wdir, "demo/opt", [repo_entry(name="Shared", optional=True)])
    dl = []
    mod.download = lambda url, target: (dl.append(Path(target).name), Path(target).write_bytes(b"x"), True)[2]
    rc, text = run_main(mod, "download", "demo/req", "demo/opt")
    check(rc == 0 and len(dl) == 2 and "skipping optional" not in text,
          "models.py download: later optional:true does not overwrite earlier optional:false")
    write_workflow(wdir, "demo/nl", [repo_entry(repo="owner/model\n")])
    rc, _ = run_main(mod, "list", "demo/nl")
    check(rc != 0, "models.py refuses repo with trailing newline")
    write_workflow(wdir, "demo/nlrev", [repo_entry(revision=REV + "\n")])
    rc, _ = run_main(mod, "list", "demo/nlrev")
    check(rc != 0, "models.py refuses revision with trailing newline")

# 4. OmniSVGCodec color upper bound & arc flag normalization & sanitize_svg attrib checks
check(omnisvg.OmniSVGCodec.color_name(omnisvg.COLOR_TOKEN_START + 2 + 4095) == "#ffffff", "color_name max 12-bit token is #ffffff")
check(omnisvg.OmniSVGCodec.color_name(omnisvg.COLOR_TOKEN_START + 2 + 4096) == "#808080"
      and omnisvg.OmniSVGCodec.color_name(omnisvg.COLOR_TOKEN_START + 2 + 4097) == "#808080",
      "color_name rejects 4096/4097 overflow tokens instead of wrapping to #000000")
arc_rows = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 10],
    [3, 20, 20, 45, 7, 99, 0, 0, 0, 0, 0, 0, 100, 100],
], dtype=np.float32)
arc_d = omnisvg.OmniSVGCodec.path_d(arc_rows)
check("A 20 20 45 1 1 100 100" in arc_d, f"path_d normalizes arc flags to 0/1 ({arc_d})")
check(raises(omnisvg.OmniSVGError, omnisvg.sanitize_svg,
             '<svg xmlns="http://www.w3.org/2000/svg"><path fill="url(&#106;avascript:alert(1))" d="M 0 0 L 10 10"/></svg>'),
      "sanitize_svg blocks XML-entity javascript: attribute bypass")
check(raises(omnisvg.OmniSVGError, omnisvg.sanitize_svg,
             '<svg xmlns="http://www.w3.org/2000/svg"><path fill="url(http://evil.example/x.svg#g)" d="M 0 0 L 10 10"/></svg>'),
      "sanitize_svg blocks external url() attribute")
check("<svg" in omnisvg.sanitize_svg(
    '<svg xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="g"><stop offset="0%"/></linearGradient></defs><path fill="url(#g)" d="M 0 0 L 10 10"/></svg>'),
      "sanitize_svg allows local fragment url(#g)")

# 5. NaN resilience in apply_alpha_matte & JoinImageWithAlpha in remove-background
nan_img = np.ones((16, 16, 3), np.float32)
nan_img[4, 4, 0] = np.nan
nan_m = np.ones((16, 16), np.float32)
nan_m[0, 0] = 0.0
nan_out = matte.apply_alpha_matte(nan_img, nan_m, defringe=True)
check(np.isfinite(nan_out).all(), "apply_alpha_matte handles NaN input pixels without poisoning defringe")
check(any(n["type"] == "JoinImageWithAlpha" for n in WFS["image/remove-background"]["nodes"]),
      "remove-background workflow wires JoinImageWithAlpha to preserve input transparency")

print(f"{sum(RESULTS)}/{len(RESULTS)} passed")
sys.exit(0 if all(RESULTS) else 1)
