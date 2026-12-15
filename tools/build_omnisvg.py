"""Generates workflows/image-to-svg/omnisvg.json.

Edit the constants below and re-run:  python tools/build_omnisvg.py

Image -> SVG of semantic paths with OmniSVG 1.1 (the repo's OmniSVGImageToSVG node, custom_nodes/comfyui_workflows_utils/
omnisvg.py). The model writes the SVG as shapes with colours instead of tracing pixels, so the result has few, clean,
editable paths. The picture is cut out first (BiRefNetMatte, optional) and put on white in a 448 px square, the input
OmniSVG was trained on.
"""
from comfy_workflow import (BIREFNET_GENERAL, BLUE, GREEN, OMNISVG_4B, OMNISVG_8B, OMNISVG_PROCESSOR, WORKFLOWS, YELLOW,
                            Graph, inp, out)

OUT = WORKFLOWS / "image-to-svg" / "omnisvg.json"

SAVE_PREFIX = "svg/omnisvg"      # under output/; subfolders allowed
MODEL = "OmniSVG1.1_4B"
# model, max_tokens, temperature, top_p, top_k, repetition_penalty, candidates, seed, control_after_generate
OMNISVG = [MODEL, 1536, 0.3, 0.9, 50, 1.05, 2, 7, "randomize"]
SQUARE = [448, 0.04, "#ffffff"]  # size, margin, background

NOTE = f"""OmniSVG - image to SVG of semantic paths

Pipeline: image -> (optional) BiRefNet cut-out -> square 448 px on white -> OmniSVG -> SVG.
Saved to output/{SAVE_PREFIX}_NNNNN_.svg; "Shapes & file size" shows the shape count and file size, the preview shows the
SVG drawn on white (needs cairosvg; without it the preview is a grey square and the SVG is fine).

When to use it: OmniSVG redraws the picture the way a designer would: a few clean closed shapes with flat colours, easy to
edit. Best for icons, logos, mascots, stickers and simple illustrations. For a faithful trace of a detailed picture use
image-to-svg/layered-svg (layers: flats, shadows, highlights, ink) or image-to-svg/vtracer-svg (every colour patch).
OmniSVG invents; it does not copy pixels: the shapes follow the picture's content, not its exact outlines, and it can miss
small details. Draw several seeds (candidates sets how many are sampled per run) and keep the best.

Models (nothing is downloaded while ComfyUI runs; get them once):
  docker compose exec comfyui python /usr/local/bin/models.py download image-to-svg/omnisvg
  OmniSVG1.1_4B (default): 7.7 GB download, about 10-14 GB of VRAM on an RTX 4090.
  OmniSVG1.1_8B (optional): 17.2 GB download, about 18-22 GB of VRAM, richer drawings; add --with-optional to the command,
  then set model = OmniSVG1.1_8B. Both are Apache-2.0 (OmniSVG). BiRefNet-general (MIT, 0.44 GB) does the cut-out.
  The tokenizer/processor files (11 MB, Qwen2.5-VL, Apache-2.0) come with the download. The GPU is freed after each run.

Settings (yellow node):
- temperature: 0.3 for tidy results, up to 0.6 for variety (broken drawings become more likely).
- max_tokens: the longest SVG the model may write. Complex pictures need 1536-2048; it stops by itself when finished.
- candidates: SVGs sampled per run; the first usable one is kept. More = slower, more VRAM, fewer failures.
- seed: another seed = another drawing.
Cut-out (Ctrl+B to skip): keeps only the subject, which helps a lot for pictures with a busy background. Skip it for
pictures that are already cut out or flat (logos, icons); transparent PNGs keep their transparency (shown as white)."""


def models(type_, *entries):
    return {"Node name for S&R": type_, "models": list(entries)}


g = Graph()
node, link = g.node, g.link

node(1, "LoadImage", [0, 0], [400, 420], outputs=[out("IMAGE", "IMAGE"), out("MASK", "MASK")],
     widgets=["example.png", "image"], title="Input image", color=BLUE)
node(2, "JoinImageWithAlpha", [440, 0], [320, 46], inputs=[inp("image", "IMAGE"), inp("alpha", "MASK")],
     outputs=[out("IMAGE", "IMAGE")], title="Keep input transparency")
node(3, "BiRefNetMatte", [440, 100], [320, 180], inputs=[inp("image", "IMAGE")],
     outputs=[out("image", "IMAGE"), out("mask", "MASK")], widgets=["BiRefNet-general", True, 8, 0.5],
     title="Cut out background (Ctrl+B to skip)", color=YELLOW, props=models("BiRefNetMatte", BIREFNET_GENERAL))
node(4, "FlattenPadSquare", [440, 330], [320, 106], inputs=[inp("image", "IMAGE")], outputs=[out("image", "IMAGE")],
     widgets=SQUARE, title="Square on white (OmniSVG input)")
node(5, "PreviewImage", [440, 480], [320, 300], inputs=[inp("images", "IMAGE")], title="Input sent to OmniSVG")

node(6, "OmniSVGImageToSVG", [800, 0], [380, 330], inputs=[inp("image", "IMAGE")],
     outputs=[out("SVG_String", "STRING"), out("preview", "IMAGE")], widgets=OMNISVG, title="OmniSVG Image to SVG", color=YELLOW,
     props=models("OmniSVGImageToSVG", OMNISVG_4B, OMNISVG_8B, OMNISVG_PROCESSOR))
node(7, "TS_SVGStringToSVGBytesIO", [1220, 0], [300, 26], inputs=[inp("SVG_String", "STRING")],
     outputs=[out("SVG", "SVG")], title="SVG text -> SVG")
node(8, "SaveSVGNode", [1220, 80], [420, 520], inputs=[inp("svg", "SVG")], outputs=[out("svg", "SVG")],
     widgets=[SAVE_PREFIX], title="Save SVG (output/svg/)", color=GREEN)
node(9, "SVGStats", [1680, 0], [300, 70], inputs=[inp("SVG_String", "STRING")],
     outputs=[out("info", "STRING"), out("shapes", "INT"), out("size_kb", "FLOAT")], title="SVG Stats")
node(10, "PreviewAny", [1680, 110], [340, 200], inputs=[inp("source", "*")], title="Shapes & file size")
node(11, "PreviewImage", [1680, 350], [340, 300], inputs=[inp("images", "IMAGE")], title="OmniSVG preview (drawn SVG)")
node(12, "Note", [0, 470], [460, 900], widgets=[NOTE], title="READ ME", props={})

link(1, 0, 2, 0)
link(1, 1, 2, 1)
link(2, 0, 3, 0)
link(3, 0, 4, 0)
link(4, 0, 5, 0)
link(4, 0, 6, 0)
link(6, 0, 7, 0)
link(7, 0, 8, 0)
link(6, 0, 9, 0)
link(9, 0, 10, 0)
link(6, 1, 11, 0)

g.save(OUT, "image-to-svg-omnisvg", groups=[("Prepare the picture", [420, -60, 360, 860], "#444")],
       scale=0.75, offset=(40, 60))
