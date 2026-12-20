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
check(tunnel.tunnel_command(8189, "/b/cf") == ["/b/cf", "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8189"],
      "cloudflared points at the gateway on 127.0.0.1")
check(tunnel.KINDS == ("cloudflared",) and not hasattr(tunnel, "NGROK_URL"), "only the pinned, verified cloudflared tunnel is offered")
check(re.fullmatch(r"[0-9a-f]{64}", tunnel.CLOUDFLARED_SHA256) and f"/download/{tunnel.CLOUDFLARED_VERSION}/" in tunnel.CLOUDFLARED_URL
      and "latest" not in tunnel.CLOUDFLARED_URL, f"cloudflared is pinned to {tunnel.CLOUDFLARED_VERSION} with a SHA-256")
check(tunnel.source({}) == (tunnel.CLOUDFLARED_URL, tunnel.CLOUDFLARED_SHA256), "no override: the pinned release")
for env, what in (({"PSC_CLOUDFLARED_URL": "https://example.org/cf"}, "an override URL without its hash"),
                  ({"PSC_CLOUDFLARED_URL": "http://example.org/cf", "PSC_CLOUDFLARED_SHA256": "a" * 64}, "an http override")):
    try:
        tunnel.source(env)
        check(False, f"{what} is refused")
    except tunnel.VerifyError:
        check(True, f"{what} is refused")
check(tunnel.source({"PSC_CLOUDFLARED_URL": "https://example.org/cf", "PSC_CLOUDFLARED_SHA256": "B" * 64}) == ("https://example.org/cf", "b" * 64),
      "an override comes with its own hash")
import hashlib  # noqa: E402
import pathlib  # noqa: E402
import stat as _stat  # noqa: E402
import tempfile  # noqa: E402
with tempfile.TemporaryDirectory() as d:
    target = pathlib.Path(d) / "cloudflared"
    good = b"pretend binary"
    try:
        tunnel.install(target, lambda p: p.write_bytes(b"tampered"), hashlib.sha256(good).hexdigest())
        check(False, "a download with the wrong SHA-256 is refused")
    except tunnel.VerifyError:
        check(not target.exists() and not target.with_name("cloudflared.part").exists(),
              "a download with the wrong SHA-256 is refused and deleted, never made executable")
    def interrupted(p):
        p.write_bytes(b"half a bin")
        raise OSError("connection reset mid-download")

    try:
        tunnel.install(target, interrupted, hashlib.sha256(good).hexdigest())
        check(False, "an interrupted download is refused")
    except OSError:
        check(not target.exists() and not target.with_name("cloudflared.part").exists(),
              "an interrupted download leaves no .part file and no binary")
    tunnel.install(target, lambda p: p.write_bytes(good), hashlib.sha256(good).hexdigest())
    check(target.read_bytes() == good and (os.name == "nt" or target.stat().st_mode & _stat.S_IXUSR),
          "a download with the right SHA-256 is installed and made executable")

# ----------------------------------------------------------------------------- the gateway
try:
    import aiohttp  # noqa: F401
    from aiohttp import WSMsgType, web
except ImportError:
    print("SKIP: aiohttp is not installed (ComfyUI installs it); the gateway checks did not run")
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
    sys.exit(0 if all(RESULTS) else 1)

import multidict  # noqa: E402
import yarl  # noqa: E402

import gateway  # noqa: E402
import run as colab_run  # noqa: E402

TOKEN = "T0k-" + "x" * 40
BIG = os.urandom(12 * 1024 * 1024)
SEEN, HEADERS = [], []


def fake_comfy():
    app = web.Application(client_max_size=64 * 1024 * 1024)

    async def any_route(request):
        body = await request.read()
        SEEN.append((request.method, request.raw_path, request.headers.get("Authorization"), len(body)))
        HEADERS.append(request.headers.copy())
        if request.path == "/history/drop":                # promises 1 MB, sends a little, then hangs up
            resp = web.StreamResponse(headers={"Content-Length": str(1 << 20)})
            await resp.prepare(request)
            await resp.write(b"x" * 1000)
            request.transport.close()
            return resp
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
                     "/upload/mask", "/spritestudio/", "/userdata", "/api/userdata?dir=workflows",
                     "/api/userdata/workflows%2Fx.json", "/userdata/comfy.settings.json"):
            check(await status("GET", path, auth) == 404, f"token, but {path} is not one Sprite Studio uses: 404")
        for raw in ("/history/%2e%2e/settings", "/history/%252e%252e/settings", "/history/%25252e%25252e/x",
                    "/view%5c..%5cx", "/history/a%2f%2fb", "/history/a%00b", "/history/a%0d%0aX-Evil:1", "/object_info/.",
                    "/spritestudio/%2e%2e/%2e%2e/manager"):
            async with s.get(yarl.URL(base + raw, encoded=True), headers=auth) as r:
                await r.read()
            check(r.status in (400, 404), f"a traversal or control character in any decoding is refused: {raw} ({r.status})")
        deep = "/history/%" + "25" * 6 + "2e"            # %252525...2e: still changes after the last decoding round
        check(not gateway.path_safe(deep) and not gateway.path_safe("/history/%25252525252e") and gateway.path_safe("/history/a%2520b"),
              "path_safe(): a path still changing after the last decoding round is refused; ordinary encoding is fine")
        check(not gateway.allowed("GET", "/history/x", "/history/%252e%252e") and gateway.allowed("GET", "/history/x", "/history/x"),
              "allowed(): the raw path is checked too, every round of decoding")
        check(len(SEEN) == n0, "  none of the refused requests reached ComfyUI")
        for method, path in (("GET", "/system_stats"), ("GET", "/api/system_stats"), ("POST", "/prompt"), ("GET", "/history/abc"),
                             ("GET", "/object_info"), ("GET", "/object_info/KSampler"), ("GET", "/queue"), ("POST", "/interrupt"),
                             ("POST", "/free"), ("GET", "/models"), ("GET", "/models/diffusion_models"), ("GET", "/api/models/loras"),
                             ("POST", "/spritestudio/forget"), ("GET", "/spritestudio/loaded_models"),
                             ("GET", "/view?filename=a%20b.png&subfolder=&type=output")):
            check(await status(method, path, auth, b"{}" if method == "POST" else None) == 200, f"{method} {path}: passed to ComfyUI")
        check(all(a is None for _, _, a, _ in SEEN), "the Authorization header never reaches ComfyUI")
        check(any(p == "/view?filename=a%20b.png&subfolder=&type=output" for _, p, _, _ in SEEN),
              "the path and query are passed on as they were encoded")
        async with s.get(base + "/system_stats", headers={**auth, "Connection": "keep-alive, X-Secret-Hop", "X-Secret-Hop": "1"}) as r:
            await r.read()
        hdrs = HEADERS[-1]
        check("X-Secret-Hop" not in hdrs and "Authorization" not in hdrs, "a header named in Connection is not passed on")
        async with s.get(base + "/system_stats", headers=multidict.CIMultiDict([("Authorization", f"Bearer {TOKEN}"),
                                                                                ("X-Many", "a"), ("X-Many", "b")])) as r:
            await r.read()
        check(HEADERS[-1].getall("X-Many", []) == ["a", "b"], "repeated headers are all passed on")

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

        async with s.get(base + "/history/drop", headers=auth) as r:
            try:
                await r.read()
                cut = False
            except aiohttp.ClientPayloadError:
                cut = True
        check(r.status == 200 and cut, "ComfyUI dropping mid-answer: the client sees a cut answer, not a whole one")

        await up.cleanup()                                 # ComfyUI goes away
        check(await status("GET", "/system_stats", auth) == 502, "ComfyUI down: 502")
        try:
            async with s.ws_connect(base + "/ws?clientId=abc", headers=auth):
                check(False, "ComfyUI down: the WebSocket gets a 502, not a 101 then a close")
        except aiohttp.WSServerHandshakeError as e:
            check(e.status == 502, f"ComfyUI down: the WebSocket gets a 502, not a 101 then a close ({e.status})")

    await gw.cleanup()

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
