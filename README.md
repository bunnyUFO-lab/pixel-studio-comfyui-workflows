# Pixel Studio ComfyUI workflows

ComfyUI workflows and custom nodes for Pixel Studio, with a Docker setup that runs ComfyUI and downloads the models
each workflow needs. They also work on their own, from ComfyUI's UI or its API.

Pixel Studio will have a public release later, with the option to use this repository to set up ComfyUI, self-host
these workflows and connect Pixel Studio to them.

## Workflows

### Pixel art

How these workflows get real pixel art out of a diffusion model, step by step, before and after the model:
[docs/pixel-pipeline.md](docs/pixel-pipeline.md).

| Workflow | What it does |
|---|---|
| [`pixel-art/image-to-pixel`](workflows/pixel-art/image-to-pixel.json) | Turns any image into true pixel art at its native size, with a limited palette and clean transparency. |
| [`pixel-art/prompt-to-pixel`](workflows/pixel-art/prompt-to-pixel.json) | Makes a pixel-art sprite from a text prompt. |
| [`pixel-art/prompt-to-pixel-krea2`](workflows/pixel-art/prompt-to-pixel-krea2.json) | The same with the Krea 2 model (experimental). |
| [`pixel-art/prompt-to-pixel-klein`](workflows/pixel-art/prompt-to-pixel-klein.json) | The same with Flux 2 Klein 4B (Apache-2.0, 4 steps, ~2 s a picture) and our own pixel-art LoRA on a magenta background (the LoRA file is not published yet). |
| [`pixel-art/image-to-directions`](workflows/pixel-art/image-to-directions.json) | Turns one character image into an 8-direction sprite set. |
| [`pixel-art/image-to-directions-2511`](workflows/pixel-art/image-to-directions-2511.json) | The same with Qwen-Image-Edit-2511 at 4 steps (Apache 2.0); won the blind picks for directions. Needs ComfyUI 0.41. |
| [`pixel-art/sprite-edit`](workflows/pixel-art/sprite-edit.json) | Edits a sprite (or animation frames) from a prompt, keeping its size, grid and palette. `sprite-edit-ref` / `sprite-edit-refs` also take reference images. |
| [`pixel-art/sprite-edit-2511`](workflows/pixel-art/sprite-edit-2511.json) | `sprite-edit` with Qwen-Image-Edit-2511 at 4 steps (Apache 2.0); won the blind picks for recolours and directions. Needs ComfyUI 0.41. |
| [`pixel-art/sprite-from-prompt`](workflows/pixel-art/sprite-from-prompt.json) | Animates a sprite from a motion prompt into a looping sprite sheet. |
| [`pixel-art/sprite-from-prompt-ltx25`](workflows/pixel-art/sprite-from-prompt-ltx25.json) | Animates a sprite from a motion prompt with LTX-2.5 (about twice as fast as Wan 2.2 Remix, simpler game-like motion); first = last frame, so it loops. Needs ComfyUI 0.41. |
| [`pixel-art/sprite-from-prompt-h3`](workflows/pixel-art/sprite-from-prompt-h3.json) | Animates a sprite from a description of the action with MiniMax H3 (the sprite's whole canvas enlarged x8, 39 frames, about 90 s a clip, 42 to 89 s on a warm cloud GPU); x8 is the default because x4 smears interior detail (first frame 75% correct at x4, 98.7% at x8); x4 stays available (set `factor` to 4) and takes about half the time; 13 frames out, effects kept as their own colours, cleaned up with x8-v3 (the clean-up node's `follow_hold` and `feet_band` inputs: colours follow a moving part, stray effect splats at the feet go; both off by default in the node). About 36 GB of models, MiniMax H3 licence. Needs ComfyUI 0.41. |
| [`pixel-art/h3-caption`](workflows/pixel-art/h3-caption.json) | The model half of our MiniMax H3 prompt fixer: a short ask plus the sprite (on white, x4) in, the action caption H3 responds to out, written twice with seeds 7 and 8 by Qwen3-VL 8B (Apache 2.0) through `TextGenerate`. No video model; about 25 to 60 s and 2 to 5 cents on the cloud worker. The word checks and repairs are code in the app. Needs ComfyUI 0.41. |
| [`pixel-art/sprite-from-video`](workflows/pixel-art/sprite-from-video.json) | Animates a sprite by copying the motion of a video. |
| [`pixel-art/sprite-inbetween`](workflows/pixel-art/sprite-inbetween.json) | Draws the frames between key frames of an animation. |
| [`pixel-art/environment-master`](workflows/pixel-art/environment-master.json) | Draws an opaque full-bleed background and a shared native pixel palette (Z-Image Turbo). |
| [`pixel-art/environment-master-detailed`](workflows/pixel-art/environment-master-detailed.json) | Draws a painterly opaque background with softer silhouettes and a wider colour range, on the same native grid. |
| [`pixel-art/environment-prop`](workflows/pixel-art/environment-prop.json) | Draws a matching transparent prop from the actual master reference (Qwen-Image-Edit-2511). |
| [`pixel-art/environment-material`](workflows/pixel-art/environment-material.json) | Draws a matching repeating ground material from the master. See the [environment recipe](docs/pixel-environment.md) for an editable two-material Tiled map. |
| [`pixel-art/environment-material-detailed`](workflows/pixel-art/environment-material-detailed.json) | Draws a low-contrast, painterly ground material. Inspect the 3×3 repeat before using the native tile. |
| [`pixel-art/prompt-to-tile`](workflows/pixel-art/prompt-to-tile.json) | Makes a seamless terrain tile from a prompt. |
| [`pixel-art/prompt-to-setpiece`](workflows/pixel-art/prompt-to-setpiece.json) | Makes a large scenery object (a tree, a cliff, a tower) from a prompt. |
| [`pixel-art/prompt-to-scenery-layer`](workflows/pixel-art/prompt-to-scenery-layer.json) | Makes a repeating parallax background layer from a prompt. |

Every pixel-art workflow ends with a **Pixel Art Check** that reports whether the result is game-ready.

### Images, vectors and video

| Workflow | What it does |
|---|---|
| [`image/prompt-to-image`](workflows/image/prompt-to-image.json) | Makes a batch of concept drafts from a prompt. |
| [`image-edit/qwen-edit`](workflows/image-edit/qwen-edit.json) | Edits an image from a prompt; paint a mask to change only part of it. |
| [`image-to-svg/vtracer-svg`](workflows/image-to-svg/vtracer-svg.json) | Traces an image into an SVG. |
| [`image-to-svg/layered-svg`](workflows/image-to-svg/layered-svg.json) | Traces an image into an SVG with editable layers (flat colours, shadows, highlights, ink). |
| [`image-to-svg/layered-svg-ai`](workflows/image-to-svg/layered-svg-ai.json) | Redraws the image as flat art first, then makes the layered SVG. |
| [`image-to-svg/prompt-to-svg`](workflows/image-to-svg/prompt-to-svg.json) | Makes a layered SVG (logo, icon, sticker, game item) from a prompt. |
| [`image-to-svg/omnisvg`](workflows/image-to-svg/omnisvg.json) | Redraws an image as an SVG of clean, editable semantic paths with OmniSVG 1.1 (optional BiRefNet cut-out first). |
| [`image-to-svg/prompt-to-omnisvg`](workflows/image-to-svg/prompt-to-omnisvg.json) | Writes an SVG of semantic paths straight from a text prompt with OmniSVG 1.1 (no image model). |
| [`image/remove-background`](workflows/image/remove-background.json) | Cuts the background out with BiRefNet and saves a transparent PNG and a lossless WebP, with edge defringe (no halo on boards or game scenes). |
| [`image-to-video/wan22-remix`](workflows/image-to-video/wan22-remix.json) | Turns an image into a short video. |
| [`video-to-video/wan22-svi-extend`](workflows/video-to-video/wan22-svi-extend.json) | Makes a video longer, segment by segment, from prompts. |
| [`pose/extract-pose`](workflows/pose/extract-pose.json) | Finds the pose skeletons in a picture or clip. |

Most workflows need an NVIDIA GPU with 24 GB of memory (for example an RTX 4090).

### OmniSVG and the alpha cut-out

Three workflows use models that a node loads from a folder, not from one file. Their weights are listed in the workflow
(`properties.models`, a Hugging Face repo pinned to one commit and the exact files) and fetched by `docker/models.py`. The
nodes (`custom_nodes/comfyui_workflows_utils/omnisvg.py`, `matte.py`) read them from `models/` only and never download
while ComfyUI runs; a missing file gives an error with the command to run.

| Model | Download | VRAM (RTX 4090, estimate) | Licence | Used by |
|---|---|---|---|---|
| OmniSVG1.1_4B (default) | 7.7 GB | about 10-14 GB | Apache-2.0 (OmniSVG; fine-tuned from Qwen2.5-VL-3B, see below) | `omnisvg`, `prompt-to-omnisvg` |
| OmniSVG1.1_8B (optional) | 17.2 GB | about 18-22 GB | Apache-2.0 (OmniSVG; fine-tuned from Qwen2.5-VL-7B, Apache-2.0) | the same, `model = OmniSVG1.1_8B` |
| Qwen2.5-VL tokenizer files | 11 MB | none | Apache-2.0 (from the 7B repo; identical in the 3B repo) | `omnisvg`, `prompt-to-omnisvg` |
| BiRefNet-general (default) | 0.44 GB | about 3 GB | MIT (ZhengPeng7/BiRefNet) | `remove-background`, `omnisvg` |
| BiRefNet_HR (optional) | 0.44 GB | about 8 GB | MIT (ZhengPeng7/BiRefNet_HR) | `remove-background`, `model = BiRefNet_HR` |

The OmniSVG authors publish the 4B weights as Apache-2.0, but they come from Qwen2.5-VL-3B, which Qwen publishes under the
Qwen Research Licence (non-commercial). Check that before shipping SVGs made with the 4B model in a commercial product; the 8B
model comes from the Apache-2.0 7B. OmniSVG needs the OmniSVG token layout and so ships its own decoder here instead of the
reference DeepSVG code; `cairosvg` (LGPL-3.0, installed separately, needs `libcairo2`) only draws the preview.

```bash
# download (optional models only with --with-optional); nothing is fetched by a running ComfyUI
docker compose exec comfyui python /usr/local/bin/models.py download image-to-svg/omnisvg
docker compose exec comfyui python /usr/local/bin/models.py download --with-optional image-to-svg/prompt-to-omnisvg
docker compose exec comfyui python /usr/local/bin/models.py list image-to-svg/omnisvg image/remove-background   # offline

# run (with the comfyui skill: tools/comfy.py)
python comfy.py run image-to-svg/prompt-to-omnisvg --set "Prompt (describe the SVG).value=a red apple icon"
python comfy.py run image-to-svg/omnisvg --input "Input image=logo.png" --set "OmniSVG Image to SVG.temperature=0.4"
python comfy.py run image-to-svg/omnisvg --input "Input image=art.png" --set "OmniSVG Image to SVG.model=OmniSVG1.1_8B"
python comfy.py run image/remove-background --input "Input image=concept.png" --set "Remove background (BiRefNet MIT).alpha_cutoff=0.5"
```

When to pick which SVG workflow: `omnisvg` and `prompt-to-omnisvg` write a few clean closed shapes with flat colours (icons,
logos, mascots; they invent shapes and can miss small details); `layered-svg` traces a detailed picture into layers faithfully;
`vtracer-svg` traces every colour patch. `remove-background` keeps a real alpha channel: `MASK` out is the subject (1 = kept),
`defringe` replaces the colour of edge pixels with the nearest solid colour of the subject (no white or dark halo on another
background), and `alpha_cutoff` above 0 makes the edge hard.

## Quick start

With Docker and an NVIDIA GPU:

```bash
cp env/pixel.env .env       # pick which workflows to set up (see env/)
docker compose up -d        # builds the image and downloads the models on the first run
```

Then open <http://localhost:8188>; the workflows are in the sidebar under **Workflows**. See
[docs/setup.md](docs/setup.md) for the full setup, a [cloud GPU option](cloud/README.md), [ComfyUI on Google Colab](cloud/colab/README.md) and the optional
[style trainer](trainer/README.md).

## License

[MIT](LICENSE). The models the workflows download have their own licences.
