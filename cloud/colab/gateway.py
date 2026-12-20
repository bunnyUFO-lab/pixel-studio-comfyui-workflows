"""A small bearer-token gateway in front of a ComfyUI that listens on 127.0.0.1 (Google Colab; see README.md).

    PSC_COLAB_TOKEN=<token> python cloud/colab/gateway.py [--port 8189] [--upstream http://127.0.0.1:8188]

The tunnel points at this gateway, never at ComfyUI. The order is the contract, as in docker/Caddyfile:
  no valid "Authorization: Bearer <token>"            -> 401 (checked in constant time)
  a valid token, but a path Pixel Studio does not use -> 404 (the ComfyUI page, the Manager, settings, ...)
  else                                                -> proxied to ComfyUI, bodies streamed both ways, the WebSocket too

Every allowed path is also allowed under /api, which ComfyUI serves as well. The Authorization header is not passed on.
Needs aiohttp, which ComfyUI itself installs.
"""
import argparse
import asyncio
import hmac
import os
import re
import sys

from aiohttp import ClientSession, ClientTimeout, WSMsgType, web

TOKEN_ENV = "PSC_COLAB_TOKEN"
TOKEN_RE = re.compile(r"^[A-Za-z0-9_\-]{16,256}$")
CHUNK = 256 * 1024

# Path -> the methods allowed on it. A path ending in "/" is a prefix (anything below it).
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
    "/userdata": ("GET",),          # read only: listing and reading saved workflows
    "/userdata/": ("GET",),
}
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding",
       "upgrade", "host", "authorization", "content-length"}


def token_ok(header, token):
    """Is header exactly 'Bearer <token>'? Constant time; False for an empty token."""
    if not token or not header:
        return False
    scheme, _, got = str(header).partition(" ")
    return scheme.lower() == "bearer" and hmac.compare_digest(got.strip().encode(), token.encode())


def allowed(method, path):
    """Is this request one Pixel Studio makes? path without the query string."""
    if ".." in path or "//" in path or "\\" in path:
        return False
    if path == "/api" or path.startswith("/api/"):
        path = path[4:] or "/"
    method = method.upper()
    for rule, methods in ALLOW.items():
        if (path == rule if not rule.endswith("/") else path.startswith(rule) and len(path) > len(rule)):
            return method in methods
    return False


def _forward_headers(headers):
    return {k: v for k, v in headers.items() if k.lower() not in HOP}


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
        path = request.rel_url.path
        if not allowed(request.method, path):
            return web.Response(status=404, text="not found")
        target = upstream + request.rel_url.raw_path_qs
        if path in ("/ws", "/api/ws") and request.headers.get("Upgrade", "").lower() == "websocket":
            return await _websocket(request, app["session"], target)
        return await _http(request, app["session"], target)

    app.router.add_route("*", "/{tail:.*}", handle)
    return app


async def _http(request, session, target):
    headers = _forward_headers(request.headers)
    data = None
    if request.body_exists:
        if request.content_length is not None:
            headers["Content-Length"] = str(request.content_length)
        data = request.content.iter_chunked(CHUNK)
    try:
        async with session.request(request.method, target, headers=headers, data=data, allow_redirects=False) as up:
            resp = web.StreamResponse(status=up.status, reason=up.reason, headers=_forward_headers(up.headers))
            if up.content_length is not None:
                resp.content_length = up.content_length
            await resp.prepare(request)
            async for chunk in up.content.iter_chunked(CHUNK):
                await resp.write(chunk)
            await resp.write_eof()
            return resp
    except (OSError, asyncio.TimeoutError) as e:
        return web.Response(status=502, text=f"ComfyUI did not answer: {type(e).__name__}")


async def _websocket(request, session, target):
    ws_in = web.WebSocketResponse(max_msg_size=0, autoping=True)
    await ws_in.prepare(request)
    try:
        async with session.ws_connect(target.replace("http", "ws", 1), max_msg_size=0) as ws_up:
            async def pump(src, dst):
                async for msg in src:
                    if msg.type == WSMsgType.TEXT:
                        await dst.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await dst.send_bytes(msg.data)
                    elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR):
                        break
            tasks = [asyncio.ensure_future(pump(ws_in, ws_up)), asyncio.ensure_future(pump(ws_up, ws_in))]
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in tasks:
                t.cancel()
    except (OSError, asyncio.TimeoutError):
        pass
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
