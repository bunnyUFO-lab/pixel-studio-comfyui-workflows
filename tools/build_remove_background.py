"""Generates workflows/image/remove-background.json.

Edit the constants below and re-run:  python tools/build_remove_background.py

Image -> the same image with a real alpha channel. The repo's BiRefNetMatte node (BiRefNet by ZhengPeng7, MIT) predicts a
soft matte; with edge defringe on, the colour of edge pixels and of the transparent pixels around the subject is replaced by
the nearest solid colour of the subject, so the cut-out shows no white or dark halo on another background (a DrawCraft
board, a game scene). Saved as a transparent PNG and as a lossless WebP that keeps the alpha channel exactly.
"""
from comfy_workflow import BIREFNET_GENERAL, BIREFNET_HR, BLUE, GREEN, WORKFLOWS, YELLOW, Graph, inp, out

OUT = WORKFLOWS / "image" / "remove-background.json"

MODEL, DEFRINGE, DEFRINGE_RADIUS, ALPHA_CUTOFF = "BiRefNet-general", True, 8, 0.0
PNG_PREFIX, WEBP_PREFIX = "cutout/cutout", "cutout/webp/cutout"     # under output/

NOTE = f"""Remove background (alpha cut-out, BiRefNet MIT)

Input image -> the same picture with a true alpha channel. Saved twice:
  output/{PNG_PREFIX}_NNNNN_.png         transparent PNG
  output/{WEBP_PREFIX}_NNNNN_.webp       lossless transparent WebP (smaller, same alpha)
Use the cut-out on a DrawCraft board (or any layer): no solid background box. It also works as a first step before
image-to-svg/omnisvg (that workflow has the same node, switched on).

Model: BiRefNet by ZhengPeng7, MIT licence, loaded only from models/birefnet/ (0.44 GB). Nothing is downloaded while
ComfyUI runs. Get it once with:
  docker compose exec comfyui python /usr/local/bin/models.py download image/remove-background
BiRefNet_HR (2048 px, same size, more VRAM and time, finer hair/fur/lines) is optional:
  ... models.py download --with-optional image/remove-background     then pick model = BiRefNet_HR.

Settings (yellow node):
- defringe: replaces the colour of edge pixels (and of the transparent pixels around the subject) with the nearest solid
  colour of the subject. This removes the white or dark halo a plain cut-out shows on another background. Turn it off for
  glass, smoke or ghosts, whose soft parts are meant to show the background.
- defringe_radius: how far (px) the first colour search reaches; it widens by itself where nothing solid is that close.
  Raise it (16-32) for big images with wide soft edges.
- alpha_cutoff: 0 keeps the soft matte (smooth edges). Above 0 the alpha becomes hard: opaque where the matte is at least
  this value, transparent elsewhere. 0.5 gives crisp edges for pixel-art or vector use; a lower value keeps more of the
  edge, a higher one eats into it.
- model: BiRefNet-general (1024 px) for most pictures, BiRefNet_HR (2048 px) for big images with fine edges.
The mask preview shows the matte (white = kept). Needs a GPU with about 3 GB free (HR: about 8 GB)."""


def models(*entries):
    return {"Node name for S&R": "BiRefNetMatte", "models": list(entries)}


g = Graph()
node, link = g.node, g.link

node(1, "LoadImage", [0, 0], [400, 420], outputs=[out("IMAGE", "IMAGE"), out("MASK", "MASK")],
     widgets=["example.png", "image"], title="Input image", color=BLUE)
node(8, "JoinImageWithAlpha", [440, 0], [360, 46], inputs=[inp("image", "IMAGE"), inp("alpha", "MASK")],
     outputs=[out("IMAGE", "IMAGE")], title="Keep input transparency")
node(2, "BiRefNetMatte", [440, 90], [360, 180], inputs=[inp("image", "IMAGE")],
     outputs=[out("image", "IMAGE"), out("mask", "MASK")], widgets=[MODEL, DEFRINGE, DEFRINGE_RADIUS, ALPHA_CUTOFF],
     title="Remove background (BiRefNet MIT)", color=YELLOW, props=models(BIREFNET_GENERAL, BIREFNET_HR))
node(3, "SaveImage", [840, 0], [420, 460], inputs=[inp("images", "IMAGE")], widgets=[PNG_PREFIX],
     title="Save transparent PNG (output/cutout/)", color=GREEN)
node(4, "SaveTransparentImage", [1300, 0], [320, 120], inputs=[inp("images", "IMAGE")],
     widgets=[WEBP_PREFIX, "webp (lossless)"], title="Save lossless WebP (output/cutout/webp/)", color=GREEN)
node(5, "MaskToImage", [440, 310], [360, 26], inputs=[inp("mask", "MASK")], outputs=[out("IMAGE", "IMAGE")])
node(6, "PreviewImage", [440, 370], [360, 300], inputs=[inp("images", "IMAGE")], title="Matte (white = kept)")
node(7, "Note", [0, 470], [460, 700], widgets=[NOTE], title="READ ME", props={})

link(1, 0, 8, 0)
link(1, 1, 8, 1)
link(8, 0, 2, 0)
link(2, 0, 3, 0)
link(2, 0, 4, 0)
link(2, 1, 5, 0)
link(5, 0, 6, 0)

g.save(OUT, "image-remove-background", scale=0.8, offset=(40, 60))
