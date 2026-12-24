"""/spritestudio/gpu_use: the Windows program that needs the GPU now, a game for one.

POST {"program": "Game"}, or "" for none: tools/windows-memory-watchdog posts it every 10 seconds, since a container
can't see Windows programs.
GET -> {"program": "Game", "age": 4.2}: age is the seconds since that post. {"program": "", "age": null} before the first.
Sprite Studio reads it, and stops using this GPU meanwhile. ComfyUI itself does nothing with it.
"""
import logging
import time


class GpuUse:
    def __init__(self, clock=time.monotonic):
        self.clock, self.program, self.at = clock, "", None

    def post(self, body):
        """-> was it understood?"""
        program = body.get("program") if isinstance(body, dict) else None
        if not isinstance(program, str):
            return False
        self.program, self.at = "".join(c for c in program if c.isprintable()).strip()[:60], self.clock()
        return True

    def get(self):
        return {"program": self.program, "age": None if self.at is None else round(self.clock() - self.at, 1)}


try:                                         # inside ComfyUI only; the module stays importable (and testable) without it
    from aiohttp import web
    from server import PromptServer

    _use = GpuUse()

    @PromptServer.instance.routes.get("/spritestudio/gpu_use")
    async def _get_gpu_use(request):
        return web.json_response(_use.get())

    @PromptServer.instance.routes.post("/spritestudio/gpu_use")
    async def _post_gpu_use(request):
        try:
            ok = _use.post(await request.json())
        except ValueError:
            ok = False
        return web.json_response({"ok": ok}, status=200 if ok else 400)
except Exception as e:                       # noqa: BLE001 - not running inside ComfyUI
    logging.debug("comfyui_workflows_utils.gpu_use: route not registered (%s)", e)
