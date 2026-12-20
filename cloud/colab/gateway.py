"""A small bearer-token gateway in front of a ComfyUI that listens on 127.0.0.1 (Google Colab; see README.md).

    PSC_COLAB_TOKEN=<token> python cloud/colab/gateway.py [--port 8189] [--upstream http://127.0.0.1:8188]

The tunnel points at this gateway, never at ComfyUI. The order is the contract, as in docker/Caddyfile:
  no valid "Authorization: Bearer <token>"            -> 401 (checked in constant time)
  a valid token, but a path Sprite Studio does not use -> 404 (the ComfyUI page, the Manager, settings, user files, ...)
  else                                                -> proxied to ComfyUI, bodies streamed both ways, the WebSocket too
  ComfyUI down or failing before an answer started   -> 502

The path is checked as sent (raw) and after every round of %-decoding: "..", "//", a backslash or a control character in
any form is refused. Every allowed path is also allowed under /api, which ComfyUI serves as well. The Authorization
header, the hop-by-hop headers and any header named in Connection are not passed on; repeated headers are kept.
Needs aiohttp, which ComfyUI itself installs.
"""
import argparse
import asyncio
import hmac
import os
import re
import sys
from urllib.parse import unquote

from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web
from multidict import CIMultiDict

TOKEN_ENV = "PSC_COLAB_TOKEN"
TOKEN_RE = re.compile(r"^[A-Za-z0-9_\-]{16,256}$")
CHUNK = 256 * 1024

# Path -> the methods allowed on it. A path ending in "/" is a prefix (anything below it). Exactly what Sprite Studio's
# ComfyUI client calls (webapp/app/comfy_client.py, ops.py): no /userdata, no /manager, no /settings, no page.
ALLOW = {
    "/prompt": ("GET", "POST"),
    "/history": ("GET", "POST"),
    "/history/": ("GET",),
    "/view": ("GET", "HEAD"),
    "/upload/image": ("POST",),
    "/object_info": ("GET",),
    "/object_info/": ("GET",),
    "/ws": ("GET",),
    "/queue": ("GET", "POST"),
    "/interrupt": ("POST",),
    "/system_stats": ("GET",),
    "/free": ("POST",),
    "/models": ("GET",),
    "/models/": ("GET",),
    "/spritestudio/": ("GET", "POST"),
}
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection", "te", "trailer",
       "transfer-encoding", "upgrade", "host", "authorization", "content-length"}
BAD = re.compile(r"[\x00-\x1f\x7f\\]")


def token_ok(header, token):
    """Is header exactly 'Bearer <token>'? Constant time; False for an empty token."""
    if not token or not header:
        return False
    scheme, _, got = str(header).partition(" ")
    return scheme.lower() == "bearer" and hmac.compare_digest(got.strip().encode(), token.encode())


def forms(raw_path, rounds=5):
    """(the raw path and each %-decoding of it, True when decoding stopped changing it within rounds). %252e%252e is seen
    as .. in the third form."""
    out, cur = [raw_path], raw_path
    for _ in range(rounds):
        nxt = unquote(cur)
        if nxt == cur:
            return out, True
        out.append(nxt)
        cur = nxt
    return out, unquote(cur) == cur


def path_safe(raw_path):
    found, settled = forms(raw_path)
    if not settled:                              # still changing after the last round: refuse rather than guess
        return False
    for p in found:
        if BAD.search(p) or "//" in p or any(seg in ("..", ".") for seg in p.split("/")):
            return False
    return True


def allowed(method, path, raw_path=None):
    """Is this request one Sprite Studio makes? path: decoded, without the query string; raw_path: as sent."""
    if not path_safe(raw_path if raw_path is not None else path) or not path_safe(path):
        return False
    if path == "/api" or path.startswith("/api/"):
        path = path[4:] or "/"
    method = method.upper()
    for rule, methods in ALLOW.items():
        if (path == rule if not rule.endswith("/") else path.startswith(rule) and len(path) > len(rule)):
            return method in methods
    return False


def forward_headers(headers):
    """The headers to pass on: no hop-by-hop ones, none named in Connection, no Authorization; repeats kept."""
    named = {h.strip().lower() for v in headers.getall("Connection", []) for h in v.split(",") if h.strip()}
    out = CIMultiDict()
    for k, v in headers.items():
        if k.lower() not in HOP and k.lower() not in named:
            out.add(k, v)
    return out


def make_app(token, upstream="http://127.0.0.1:8188"):
    if not TOKEN_RE.match(token or ""):
        raise ValueError(f"the token must be 16 to 256 characters of A-Z a-z 0-9 _ - (set {TOKEN_ENV})")
    upstream = upstream.rstrip("/")
    app = web.Application(client_max_size=0)

    async def session_ctx(app):
        app["session"] = ClientSession(timeout=ClientTimeout(total=None, sock_connect=15), auto_decompress=False)
        yield
        await app["session"].close()

    app.cleanup_ctx.append(session_ctx)

    async def handle(request):
        if not token_ok(request.headers.get("Authorization", ""), token):
            return web.Response(status=401, text="unauthorized", headers={"WWW-Authenticate": "Bearer"})
        if not allowed(request.method, request.rel_url.path, request.rel_url.raw_path):
            return web.Response(status=404, text="not found")
        target = upstream + request.rel_url.raw_path_qs
        if request.rel_url.path in ("/ws", "/api/ws") and request.headers.get("Upgrade", "").lower() == "websocket":
            return await _websocket(request, app["session"], target)
        return await _http(request, app["session"], target)

    app.router.add_route("*", "/{tail:.*}", handle)
    return app


async def _http(request, session, target):
    headers = forward_headers(request.headers)
    data = None
    if request.body_exists:
        if request.content_length is not None:
            headers["Content-Length"] = str(request.content_length)
        data = request.content.iter_chunked(CHUNK)
    resp = None
    try:
        async with session.request(request.method, target, headers=headers, data=data, allow_redirects=False) as up:
            resp = web.StreamResponse(status=up.status, reason=up.reason, headers=forward_headers(up.headers))
            if up.content_length is not None:
                resp.content_length = up.content_length
            await resp.prepare(request)
            async for chunk in up.content.iter_chunked(CHUNK):
                await resp.write(chunk)
            await resp.write_eof()
            return resp
    except (ClientError, OSError, asyncio.TimeoutError) as e:
        if resp is None or not resp.prepared:
            return web.Response(status=502, text=f"ComfyUI did not answer: {type(e).__name__}")
        if request.transport is not None:       # mid-answer: cut the connection, never pretend the answer ended well
            request.transport.close()
        return resp


async def _websocket(request, session, target):
    try:                                        # upstream first: a dead ComfyUI gives a 502, not a 101 then a close
        ws_up = await session.ws_connect(target.replace("http", "ws", 1), max_msg_size=0)
    except (ClientError, OSError, asyncio.TimeoutError) as e:
        return web.Response(status=502, text=f"ComfyUI did not answer: {type(e).__name__}")
    ws_in = web.WebSocketResponse(max_msg_size=0, autoping=True)
    try:
        await ws_in.prepare(request)

        async def pump(src, dst):
            async for msg in src:
                if msg.type == WSMsgType.TEXT:
                    await dst.send_str(msg.data)
                elif msg.type == WSMsgType.BINARY:
                    await dst.send_bytes(msg.data)
                elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR):
                    break

        tasks = [asyncio.ensure_future(pump(ws_in, ws_up)), asyncio.ensure_future(pump(ws_up, ws_in))]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    except (ClientError, OSError, asyncio.TimeoutError):
        pass
    finally:
        await ws_up.close()
        await ws_in.close()
    return ws_in


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8189)
    ap.add_argument("--host", default="127.0.0.1", help="where the gateway listens (the tunnel runs on the same machine)")
    ap.add_argument("--upstream", default="http://127.0.0.1:8188", help="ComfyUI")
    a = ap.parse_args(argv)
    try:
        app = make_app(os.environ.get(TOKEN_ENV, ""), a.upstream)
    except ValueError as e:
        sys.exit(f"gateway: {e}")
    web.run_app(app, host=a.host, port=a.port, print=lambda *_: print(f"gateway: listening on {a.host}:{a.port}", flush=True),
                access_log=None)


if __name__ == "__main__":
    main()
