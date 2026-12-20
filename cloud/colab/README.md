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
| `gateway.py` | A small token gateway (aiohttp, which ComfyUI installs). No valid `Authorization: Bearer <token>`: **401**, checked in constant time. A valid token on a path Sprite Studio does not use: **404**. ComfyUI down: **502** (for the WebSocket too, before any upgrade). Everything else is proxied to ComfyUI, with bodies streamed both ways and the WebSocket passed through. The token, the hop-by-hop headers and any header named in `Connection` are not passed on. |
| `tunnel.py` | Opens a [cloudflared quick tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/) (no account) and reads its public address from its log. cloudflared is pinned to one release and its SHA-256 is checked before it is made executable (below). |

The gateway passes these paths, each also under `/api`: `/prompt`, `/history`, `/history/*`, `/view`, `/upload/image`,
`/object_info`, `/object_info/*`, `/ws`, `/queue`, `/interrupt`, `/system_stats`, `/free`, `/models`, `/models/*` and
`/spritestudio/*`, each only with the methods Sprite Studio uses. Everything else, such as the ComfyUI page, the
Manager, settings and the user files under `/userdata`, is 404. A path with `..`, `//`, a backslash or a control
character, as sent or after any round of %-decoding (`%252e%252e` included), is 404 too.

## cloudflared, pinned

`tunnel.py` downloads `cloudflared-linux-amd64` from release `2026.12.2` and accepts it only with SHA-256
`758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2`. That value is the one Cloudflare publishes in the
SHA256 list of the [2026.12.2 release notes](https://github.com/cloudflare/cloudflared/releases/tag/2026.12.2), and the
asset digest GitHub reports for that file matches it. A wrong hash deletes the download and stops. To use another build,
set `PSC_CLOUDFLARED_URL` (https) together with `PSC_CLOUDFLARED_SHA256`, its expected SHA-256. ngrok is not offered:
it publishes no checksum this kit could pin.

## The connection line

```
https://<name>.trycloudflare.com#token=<session token>
```

Paste it into **Settings → Compute → Colab**. Sprite Studio checks the address (https, a known tunnel domain, a public
address) and keeps it, so a restart of the app reconnects. The part after `#` is never sent by a browser. The token is
made fresh in each runtime with `secrets.token_urlsafe(32)`, unless you add a Colab secret named
`SPRITE_STUDIO_COLAB_TOKEN`. A quick tunnel gets a new address every runtime, so paste the new line each time. The line
stops working when the runtime ends.

With a fresh token per runtime, a saved copy of the notebook's output is harmless once the runtime is gone. If you use a
reusable `SPRITE_STUDIO_COLAB_TOKEN` secret, do not save or share the notebook with its output (Edit → Clear all
outputs first): the printed line holds that token until you change the secret.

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
