# ComfyUI on Google Colab

Runs this repository's ComfyUI on a Google Colab GPU for Sprite Studio. It is for generation only, not training.

Sprite Studio does it all from **Settings → Compute → Google Colab → Start Colab**, with Google's own `google-colab-cli`:

1. `colab new` asks for a runtime.
2. `colab exec` clones this repository at a pinned commit and runs `setup.py`.
3. Each job goes there with `colab exec` too, and runs through [`../job_runner.py`](../job_runner.py), as on RunPod and Modal.

ComfyUI listens on 127.0.0.1 only. There is no tunnel, gateway or token: Google's Colab terms ban tunnels and proxies.

`setup.py` installs ComfyUI at the tag the Docker image uses, keeps Colab's CUDA build of torch, clones the custom nodes
pinned in `docker/custom_nodes.txt`, installs `docker/requirements-extra.txt`, copies this repo's nodes and workflows,
points `ComfyUI/models` at the models folder and downloads one model set with `docker/models.py`. Run it again and it only
does what is missing.

## Model sets

| Set | Workflows | Download |
|---|---|---|
| `sprite` (default) | `pixel-art/prompt-to-pixel-krea2`: Krea 2 Turbo int8, its Qwen3-VL 4B encoder, the VAE, the k2-pixel LoRAs and BiRefNet | about 19 GB |
| `starter` | `sprite` plus Modal's starter set: `image-to-pixel`, `prompt-to-pixel` (Z-Image Turbo), `sprite-edit`, `sprite-edit-ref`, `sprite-edit-refs`, `image-edit/qwen-edit` | about 50 GB |
| `all` | `starter` plus `pixel-art/sprite-from-prompt-h3`: MiniMax H3 first-last-frame w6a8, Qwen3-VL 32B nvfp4_awq encoder, video VAE and 8-step Turbo LoRA (needs an L4 or A100) | about 86 GB |
| `pixel` | every workflow in `env/pixel.env` | far more than a Colab disk holds |

`--models` also takes workflow names, comma separated.

## GPU

A T4 (15 GB) is enough for the sprite and starter sets. Krea 2 took 118 s for the first sprite and 54 s for the next one (22 Dec 2026).
The `all` set needs an L4 (22.5 GB, 53 GB RAM) or A100: a T4 has no bf16 (ComfyUI falls back to fp32 for MiniMax H3) and too little memory. An L4 or A100 is faster, but Google often has none free.

## Changing the pinned commit

Sprite Studio checks out `WORKFLOWS_REF` in its `webapp/app/colab_remote.py`. After a change here to `setup.py` or
`job_runner.py`, move that ref in a Sprite Studio PR.

## Tests

`python tests/test_colab.py` checks the setup script's pure parts. It needs no Colab and no network.
