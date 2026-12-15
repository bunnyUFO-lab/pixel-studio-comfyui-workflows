"""Generates workflows/image-to-svg/prompt-to-omnisvg.json.

Edit the constants below and re-run:  python tools/build_prompt_to_omnisvg.py

Text -> SVG of semantic paths with OmniSVG 1.1 (the repo's OmniSVGTextToSVG node). No input picture and no image model: the
model writes the SVG directly. Run it with:
  python comfy.py run image-to-svg/prompt-to-omnisvg --set "Prompt (describe the SVG).value=a red apple icon"
"""
from comfy_workflow import GREEN, OMNISVG_4B, OMNISVG_8B, OMNISVG_PROCESSOR, WORKFLOWS, YELLOW, Graph, inp, out

OUT = WORKFLOWS / "image-to-svg" / "prompt-to-omnisvg.json"

SAVE_PREFIX = "svg/prompt_to_omnisvg"      # under output/; subfolders allowed
PROMPT = "a golden key icon, flat colours"
# prompt (the linked text above is used), model, max_tokens, temperature, top_p, top_k, repetition_penalty, candidates, seed, control
OMNISVG = [PROMPT, "OmniSVG1.1_4B", 1536, 0.5, 0.88, 50, 1.05, 2, 7, "randomize"]

NOTE = f"""OmniSVG - text to SVG of semantic paths

Type what the SVG should show in the green box and run. OmniSVG writes the SVG directly (no image model, no tracing):
a few closed shapes with flat colours, easy to edit. Saved to output/{SAVE_PREFIX}_NNNNN_.svg; "Shapes & file size" shows
the shape count and file size, the preview shows the SVG drawn on white (needs cairosvg; without it the preview is a grey
square and the SVG is fine).

Prompts: short subjects work best: "a red apple icon", "a cute cat sitting, flat illustration", "a shield emblem with a
sword". Words like icon, logo, symbol give simple results; scenes and characters give illustrations (try temperature 0.6,
top_p 0.9, top_k 60 for those). Chinese works too.
When to use it vs the other SVG workflows: image-to-svg/prompt-to-svg draws a picture with an image model and traces it into
layers (more detail, many shapes); this one writes clean editable paths straight away (fewer, simpler shapes, can miss
details). image-to-svg/omnisvg does the same from a picture.

Models (nothing is downloaded while ComfyUI runs; get them once):
  docker compose exec comfyui python /usr/local/bin/models.py download image-to-svg/prompt-to-omnisvg
  OmniSVG1.1_4B (default): 7.7 GB download, about 10-14 GB of VRAM on an RTX 4090.
  OmniSVG1.1_8B (optional): 17.2 GB download, about 18-22 GB of VRAM, richer drawings; add --with-optional to the command,
  then set model = OmniSVG1.1_8B. Both are Apache-2.0 (OmniSVG). The tokenizer files (11 MB, Qwen2.5-VL, Apache-2.0) come
  with the download. The GPU is freed after each run.

Settings (yellow node): temperature (0.5 tidy, up to 0.7 varied), max_tokens (longest SVG; the model stops by itself),
candidates (SVGs sampled per run; the first usable one is kept), seed (another seed = another drawing)."""


def models(type_, *entries):
    return {"Node name for S&R": type_, "models": list(entries)}


g = Graph()
node, link = g.node, g.link

node(1, "PrimitiveStringMultiline", [0, 0], [420, 200], outputs=[out("STRING", "STRING")], widgets=[PROMPT],
     title="Prompt (describe the SVG)", color=GREEN)
node(2, "OmniSVGTextToSVG", [460, 0], [380, 360], inputs=[inp("prompt", "STRING", "prompt")],
     outputs=[out("SVG_String", "STRING"), out("preview", "IMAGE")], widgets=OMNISVG, title="OmniSVG Text to SVG", color=YELLOW,
     props=models("OmniSVGTextToSVG", OMNISVG_4B, OMNISVG_8B, OMNISVG_PROCESSOR))
node(3, "TS_SVGStringToSVGBytesIO", [880, 0], [300, 26], inputs=[inp("SVG_String", "STRING")],
     outputs=[out("SVG", "SVG")], title="SVG text -> SVG")
node(4, "SaveSVGNode", [880, 80], [420, 520], inputs=[inp("svg", "SVG")], outputs=[out("svg", "SVG")],
     widgets=[SAVE_PREFIX], title="Save SVG (output/svg/)", color=GREEN)
node(5, "SVGStats", [1340, 0], [300, 70], inputs=[inp("SVG_String", "STRING")],
     outputs=[out("info", "STRING"), out("shapes", "INT"), out("size_kb", "FLOAT")], title="SVG Stats")
node(6, "PreviewAny", [1340, 110], [340, 200], inputs=[inp("source", "*")], title="Shapes & file size")
node(7, "PreviewImage", [1340, 350], [340, 300], inputs=[inp("images", "IMAGE")], title="OmniSVG preview (drawn SVG)")
node(8, "Note", [0, 250], [420, 760], widgets=[NOTE], title="READ ME", props={})

link(1, 0, 2, 0)
link(2, 0, 3, 0)
link(3, 0, 4, 0)
link(2, 0, 5, 0)
link(5, 0, 6, 0)
link(2, 1, 7, 0)

g.save(OUT, "image-to-svg-prompt-to-omnisvg", scale=0.75, offset=(40, 60))
