"""Tests for the Colab kit (cloud/colab): the token gateway against a fake ComfyUI on 127.0.0.1, the tunnel log parsers,
the connection line, and the setup script's pure parts. No Colab, no tunnel, no network beyond 127.0.0.1.

    python tests/test_colab.py      (needs aiohttp, which ComfyUI installs; without it the gateway part is skipped)
"""
import asyncio
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "cloud", "colab"))
sys.path.insert(0, os.path.join(ROOT, "docker"))

RESULTS = []


def check(cond, msg):
    RESULTS.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + msg)


import setup as colab_setup  # noqa: E402
import tunnel  # noqa: E402

# ----------------------------------------------------------------------------- setup.py
with open(os.path.join(ROOT, "docker", "custom_nodes.txt"), encoding="utf-8") as f:
    nodes = colab_setup.parse_custom_nodes(f.read())
check(nodes and all(u.startswith("https://") and re.fullmatch(r"[0-9a-f]{40}", c) for u, c in nodes),
      f"custom_nodes.txt parses into {len(nodes)} pinned (url, commit) pairs")
try:
    colab_setup.parse_custom_nodes("https://github.com/x/y main\n")
    check(False, "a node pinned to a branch is refused")
except ValueError:
    check(True, "a node pinned to a branch is refused")
kept = colab_setup.keep_colab_torch(["torch", "torchvision>=0.20", "torchaudio ; sys_platform=='linux'", "torchsde",
                                     "numpy>=1.25.0", "Torch==2.5"])
check(kept == ["torchsde", "numpy>=1.25.0"], f"keep_colab_torch drops torch/torchvision/torchaudio only ({kept})")
check(colab_setup.node_dir("https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite") == "ComfyUI-VideoHelperSuite"
      and colab_setup.node_dir("https://example.org/a/b.git") == "b", "node_dir: the clone folder name")

with open(os.path.join(ROOT, "cloud", "modal_comfy.py"), encoding="utf-8") as f:
    modal_src = f.read()
starter = re.findall(r'"([a-z0-9-]+/[a-z0-9-]+)"', modal_src[modal_src.index("STARTER = "):modal_src.index("])", modal_src.index("STARTER = "))])
check(starter == colab_setup.MODAL_STARTER, "MODAL_STARTER is cloud/modal_comfy.py's STARTER")
with open(os.path.join(ROOT, "docker", "Dockerfile"), encoding="utf-8") as f:
    check(f"COMFYUI_REF={colab_setup.COMFYUI_REF}" in f.read(), f"COMFYUI_REF {colab_setup.COMFYUI_REF} matches the Dockerfile")
for name in colab_setup.MODEL_SETS:
    wfs = colab_setup.workflows_for(name)
    check(all(os.path.isfile(os.path.join(ROOT, "workflows", w + ".json")) for w in wfs), f"model set {name}: every workflow exists")
check(colab_setup.workflows_for("pixel") and "pixel-art/prompt-to-pixel-krea2" in colab_setup.workflows_for("pixel"),
      "pixel: env/pixel.env's list")
check(colab_setup.workflows_for("pixel-art/image-to-pixel, pixel-art/prompt-to-pixel") == ["pixel-art/image-to-pixel", "pixel-art/prompt-to-pixel"],
      "a comma list of workflow names")
try:
    colab_setup.workflows_for("nope/none")
    check(False, "an unknown set or workflow is refused")
except ValueError:
    check(True, "an unknown set or workflow is refused")

os.environ["WORKFLOWS_DIR"] = os.path.join(ROOT, "workflows")
import models  # noqa: E402
need = set()
for w in colab_setup.MODEL_SETS["sprite"]:
    need |= set(models.required_models(models.select([w])[0]))
check({"diffusion_models/krea2_turbo_int8_convrot.safetensors", "text_encoders/qwen3vl_4b_int8_convrot.safetensors",
       "background_removal/birefnet.safetensors"} <= need, f"the sprite set downloads Krea 2, its encoder and BiRefNet ({len(need)} files)")

# ----------------------------------------------------------------------------- tunnel.py
check(tunnel.find_cloudflared_url("2026-12-19T10:00:00Z INF |  https://quiet-river-sun.trycloudflare.com  |")
      == "https://quiet-river-sun.trycloudflare.com", "cloudflared: the quick tunnel address is found")
check(tunnel.find_cloudflared_url("INF Requesting new quick Tunnel on trycloudflare.com...") is None
      and tunnel.find_cloudflared_url("ERR https://api.trycloudflare.com/tunnel 500") is None, "cloudflared: other lines give nothing")
check(tunnel.find_ngrok_url('{"lvl":"info","msg":"started tunnel","url":"https://ab12.ngrok-free.app"}') == "https://ab12.ngrok-free.app"
      and tunnel.find_ngrok_url('{"url":"tcp://x"}') is None and tunnel.find_ngrok_url("not json") is None, "ngrok: the https address from its JSON log")
check(tunnel.tunnel_command("cloudflared", 8189, "/b/cf") == ["/b/cf", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8189"],
      "cloudflared points at the gateway on 127.0.0.1")
try:
    tunnel.open_tunnel("ngrok", 8189, env={})
    check(False, "ngrok without NGROK_AUTHTOKEN is refused before anything is downloaded")
except RuntimeError:
    check(True, "ngrok without NGROK_AUTHTOKEN is refused before anything is downloaded")

# ----------------------------------------------------------------------------- the gateway
try:
    import aiohttp  # noqa: F401
    from aiohttp import WSMsgType, web
except ImportError:
    print("SKIP: aiohttp is not installed (ComfyUI installs it); the gateway checks did not run")
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
    sys.exit(0 if all(RESULTS) else 1)

import gateway  # noqa: E402
import run as colab_run  # noqa: E402

TOKEN = "T0k-" + "x" * 40
BIG = os.urandom(12 * 1024 * 1024)
SEEN = []


def fake_comfy():
    app = web.Application(client_max_size=64 * 1024 * 1024)

    async def any_route(request):
        body = await request.read()
        SEEN.append((request.method, request.path_qs, request.headers.get("Authorization"), len(body)))
        if request.path == "/view":
            return web.Response(body=BIG, content_type="image/png")
        return web.json_response({"path": request.path_qs, "method": request.method, "got": len(body)})

    async def ws(request):
        sock = web.WebSocketResponse(max_msg_size=0)
        await sock.prepare(request)
        await sock.send_str('{"type": "status", "client": "%s"}' % request.query.get("clientId", ""))
        async for msg in sock:
            if msg.type == WSMsgType.TEXT:
                await sock.send_str("echo:" + msg.data)
            elif msg.type == WSMsgType.BINARY:
                await sock.send_bytes(msg.data[::-1])
        return sock

    app.router.add_get("/ws", ws)
    app.router.add_get("/api/ws", ws)
    app.router.add_route("*", "/{tail:.*}", any_route)
    return app


async def main():
    up = web.AppRunner(fake_comfy())
    await up.setup()
    site = web.TCPSite(up, "127.0.0.1", 0)
    await site.start()
    up_port = site._server.sockets[0].getsockname()[1]
    gw = web.AppRunner(gateway.make_app(TOKEN, f"http://127.0.0.1:{up_port}"))
    await gw.setup()
    gsite = web.TCPSite(gw, "127.0.0.1", 0)
    await gsite.start()
    base = f"http://127.0.0.1:{gsite._server.sockets[0].getsockname()[1]}"
    auth = {"Authorization": f"Bearer {TOKEN}"}
    async with aiohttp.ClientSession() as s:
        async def status(method, path, headers=None, data=None):
            async with s.request(method, base + path, headers=headers, data=data) as r:
                await r.read()
                return r.status

        n0 = len(SEEN)
        check(await status("GET", "/system_stats") == 401, "no token: 401")
        check(await status("GET", "/system_stats", {"Authorization": "Bearer wrong-token-0000000000"}) == 401, "a wrong token: 401")
        check(await status("GET", "/system_stats", {"Authorization": TOKEN}) == 401, "the token without 'Bearer': 401")
        check(await status("GET", "/manager/queue", {"Authorization": "Bearer nope"}) == 401, "no token on a blocked path: 401 first, not 404")
        check(len(SEEN) == n0, "  none of them reached ComfyUI")
        for path in ("/", "/manager/queue/start", "/api/manager/x", "/settings", "/internal/logs", "/extensions",
                     "/upload/mask", "/history/../settings", "/api/userdata/../x", "/spritestudio/"):
            check(await status("GET", path, auth) == 404, f"token, but {path} is not one Sprite Studio uses: 404")
        check(await status("POST", "/api/userdata/workflows%2Fx.json", auth, b"{}") == 404, "userdata is read only: a POST is 404")
        check(await status("DELETE", "/userdata/workflows%2Fx.json", auth) == 404, "  and so is a DELETE")
        check(len(SEEN) == n0, "  none of the refused requests reached ComfyUI")
        for method, path in (("GET", "/system_stats"), ("GET", "/api/system_stats"), ("POST", "/prompt"), ("GET", "/history/abc"),
                             ("GET", "/object_info"), ("GET", "/object_info/KSampler"), ("GET", "/queue"), ("POST", "/interrupt"),
                             ("POST", "/free"), ("GET", "/models"), ("GET", "/models/diffusion_models"), ("GET", "/api/models/loras"),
                             ("POST", "/spritestudio/forget"), ("GET", "/spritestudio/loaded_models"),
                             ("GET", "/api/userdata?dir=workflows&recurse=true"), ("GET", "/api/userdata/workflows%2Fpixel-art%2Fx.json")):
            check(await status(method, path, auth, b"{}" if method == "POST" else None) == 200, f"{method} {path}: passed to ComfyUI")
        check(all(a is None for _, _, a, _ in SEEN), "the Authorization header never reaches ComfyUI")
        check(any(p == "/api/userdata/workflows%2Fpixel-art%2Fx.json" for _, p, _, _ in SEEN), "the path is passed on as it was encoded")

        async with s.post(base + "/upload/image", headers=auth, data=BIG) as r:
            got = await r.json()
        check(r.status == 200 and got["got"] == len(BIG), f"a 12 MB upload arrives whole ({got.get('got')})")
        async with s.get(base + "/view?filename=a.png&type=output", headers=auth) as r:
            body = await r.read()
        check(r.status == 200 and body == BIG and r.headers.get("Content-Type") == "image/png", "a 12 MB download streams back intact")

        try:
            async with s.ws_connect(base + "/ws?clientId=abc") as ws:
                check(False, "the WebSocket without a token is refused")
        except aiohttp.WSServerHandshakeError as e:
            check(e.status == 401, "the WebSocket without a token is refused (401)")
        async with s.ws_connect(base + "/ws?clientId=abc", headers=auth) as ws:
            first = await ws.receive_str(timeout=5)
            await ws.send_str("hi")
            echo = await ws.receive_str(timeout=5)
            await ws.send_bytes(b"\x01\x02\x03")
            back = await ws.receive_bytes(timeout=5)
        check('"client": "abc"' in first and echo == "echo:hi" and back == b"\x03\x02\x01",
              "the WebSocket carries text and binary both ways, query string included")

    await gw.cleanup()
    await up.cleanup()

    try:
        gateway.make_app("short")
        check(False, "a short token is refused")
    except ValueError:
        check(True, "a short token is refused")
    check(gateway.allowed("GET", "/api/history") and not gateway.allowed("GET", "/api") and not gateway.allowed("GET", "/historyx"),
          "allowed(): /api twins, no bare /api, no prefix tricks")


asyncio.run(main())

line = colab_run.connection_string("https://quiet-river-sun.trycloudflare.com/", TOKEN)
check(line == f"https://quiet-river-sun.trycloudflare.com#token={TOKEN}", f"the connection line ({line[:50]}...)")
try:
    colab_run.connection_string("https://x.trycloudflare.com", "bad token")
    check(False, "a token with a space is refused")
except ValueError:
    check(True, "a token with a space is refused")

print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
sys.exit(0 if all(RESULTS) else 1)
