# ComfyUI on Google Colab

Runs this repository's ComfyUI on a Google Colab GPU, so Sprite Studio can send it generation jobs. It is for
generation only, not training.

Sprite Studio serves the notebook that drives it (**Settings → Compute → Colab → Download notebook**). The notebook only
clones this repository at a pinned ref and runs the two scripts here; nothing secret is written into it.

## What runs on the runtime

| File | What it does |
|---|---|
| `setup.py` | Installs ComfyUI at the tag the Docker image uses, keeps Colab's CUDA build of torch, clones the custom nodes pinned in `docker/custom_nodes.txt`, installs `docker/requirements-extra.txt`, copies this repo's nodes and workflows, points `ComfyUI/models` at the models folder and downloads one model set with `docker/models.py`. Run it again and it only does what is missing. |
| `run.py` | Starts ComfyUI on `127.0.0.1:8188`, the gateway on `127.0.0.1:8189` and a tunnel to the gateway, then prints the connection line. It runs until stopped, and stops all three together. |
| `gateway.py` | A small token gateway (aiohttp, which ComfyUI installs). No valid `Authorization: Bearer <token>`: **401**, checked in constant time. A valid token on a path Sprite Studio does not use: **404**. Everything else is proxied to ComfyUI, with bodies streamed both ways and the WebSocket passed through. The token is never passed on to ComfyUI. |
| `tunnel.py` | Opens a [cloudflared quick tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/) (the default, no account) or ngrok (needs a Colab secret `NGROK_AUTHTOKEN`), and reads its public address from its log. |

The gateway passes these paths, each also under `/api`: `/prompt`, `/history`, `/history/*`, `/view`, `/upload/image`,
`/object_info`, `/object_info/*`, `/ws`, `/queue`, `/interrupt`, `/system_stats`, `/free`, `/models`, `/models/*`,
`/spritestudio/*`, and `/userdata` and `/userdata/*` for reading only (GET). Everything else, such as the ComfyUI page,
the Manager and settings, is 404.

## The connection line

```
https://<name>.trycloudflare.com#token=<session token>
```

Paste it into **Settings → Compute → Colab**. Sprite Studio checks the address (https, a known tunnel domain, a public
address) and keeps it, so a restart of the app reconnects. The part after `#` is never sent by a browser. The token is
made fresh in each runtime with `secrets.token_urlsafe(32)`, unless you add a Colab secret named
`SPRITE_STUDIO_COLAB_TOKEN`. A quick tunnel gets a new address every runtime, so paste the new line each time. The line
stops working when the runtime ends.

## Model sets

| Set | Workflows | Download |
|---|---|---|
| `sprite` (default) | `pixel-art/prompt-to-pixel-krea2`: Krea 2 Turbo int8, its Qwen3-VL 4B encoder, the VAE, the k2-pixel LoRAs and BiRefNet | about 19 GB |
| `starter` | `sprite` plus Modal's starter set: `image-to-pixel`, `prompt-to-pixel` (Z-Image Turbo), `sprite-edit`, `sprite-edit-ref`, `sprite-edit-refs`, `image-edit/qwen-edit` | about 50 GB |
| `pixel` | every workflow in `env/pixel.env` | far more than a Colab disk holds |

`--models` also takes workflow names, comma separated. Use an L4 or A100 runtime: Krea 2 needs about 20 GB of GPU memory.
With `USE_DRIVE = True` in the notebook the models are kept in `My Drive/sprite-studio-colab/models`, so the next runtime
skips the download. That needs as much free Drive space as the set.

## Tests

`python tests/test_colab.py` runs the gateway against a fake ComfyUI on `127.0.0.1` (tokens, the allow list, a 12 MB
upload and download, the WebSocket), the tunnel log parsers and the setup script's pure parts. It needs no Colab, no
tunnel and no network.
