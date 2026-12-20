"""Start ComfyUI, the token gateway and a tunnel on a Colab runtime, and print the line to paste into Pixel Studio.

    PSC_COLAB_TOKEN=<token> python cloud/colab/run.py [--comfy /content/ComfyUI]

ComfyUI listens on 127.0.0.1 only; the gateway (gateway.py) on 127.0.0.1 too, and the tunnel (tunnel.py) is the only
way in. The connection line is

    https://<name>.trycloudflare.com#token=<PSC_COLAB_TOKEN>

(see connection_string). It runs until stopped (Ctrl+C, SIGTERM, or the notebook cell stopped) and then stops all
three; it also stops when one of them exits. ComfyUI's log goes to <comfy>/../comfyui.log and is shown here.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gateway  # noqa: E402
import tunnel  # noqa: E402


def connection_string(url, token):
    """The one line Pixel Studio's Settings > Compute > Colab takes."""
    if not gateway.TOKEN_RE.match(token or ""):
        raise ValueError("bad token")
    return f"{url.rstrip('/')}#token={token}"


def wait_http(url, timeout, headers=None, proc=None):
    """Poll url until it answers 200; False after timeout s or when proc exits."""
    end = time.time() + timeout
    while time.time() < end:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=5) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2)
    return False


def box(line):
    bar = "=" * min(len(line), 100)
    return f"\n{bar}\nPaste this into Sprite Studio: Settings > Compute > Colab > Connect\n\n{line}\n\n{bar}\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--comfy", default="/content/ComfyUI")
    ap.add_argument("--tunnel", default="cloudflared", choices=tunnel.KINDS, help="cloudflared (the only one: it is pinned and verified)")
    ap.add_argument("--comfy-port", type=int, default=8188)
    ap.add_argument("--gateway-port", type=int, default=8189)
    ap.add_argument("--start-timeout", type=float, default=900, help="s to wait for ComfyUI to load its nodes")
    a = ap.parse_args(argv)
    token = os.environ.get(gateway.TOKEN_ENV, "")
    if not gateway.TOKEN_RE.match(token):
        sys.exit(f"run: set {gateway.TOKEN_ENV} to 16 to 256 characters of A-Z a-z 0-9 _ -")

    comfy = Path(a.comfy)
    log_path = comfy.parent / "comfyui.log"
    procs, log = [], None

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        child_env = {k: v for k, v in os.environ.items() if k != gateway.TOKEN_ENV}
        log = open(log_path, "a", encoding="utf-8")
        print(f"run: starting ComfyUI (log: {log_path})", flush=True)
        procs.append(subprocess.Popen([sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(a.comfy_port)],
                                      cwd=comfy, stdout=log, stderr=subprocess.STDOUT, env=child_env))
        if not wait_http(f"http://127.0.0.1:{a.comfy_port}/system_stats", a.start_timeout, proc=procs[0]):
            sys.exit(f"run: ComfyUI did not start; see {log_path}")
        print("run: ComfyUI is up; starting the gateway", flush=True)
        procs.append(subprocess.Popen([sys.executable, str(HERE / "gateway.py"), "--port", str(a.gateway_port),
                                       "--upstream", f"http://127.0.0.1:{a.comfy_port}"], env=dict(os.environ)))
        auth = {"Authorization": f"Bearer {token}"}
        if not wait_http(f"http://127.0.0.1:{a.gateway_port}/system_stats", 60, headers=auth, proc=procs[1]):
            sys.exit("run: the gateway did not start")
        print(f"run: opening a {a.tunnel} tunnel", flush=True)
        tproc, url = tunnel.open_tunnel(a.gateway_port, env=child_env)
        procs.append(tproc)
        if not wait_http(f"{url}/system_stats", 90, headers=auth, proc=tproc):
            print("run: warning: the tunnel did not answer yet; it usually does within a minute", flush=True)
        print(box(connection_string(url, token)), flush=True)
        with open(log_path, encoding="utf-8", errors="replace") as tail:
            tail.seek(0, os.SEEK_END)
            while all(p.poll() is None for p in procs):
                line = tail.readline()
                if line:
                    print(line, end="", flush=True)
                else:
                    time.sleep(1)
        dead = next(p for p in procs if p.poll() is not None)
        print(f"run: {dead.args[1] if len(dead.args) > 1 else dead.args[0]} stopped (exit {dead.returncode}); stopping", flush=True)
        return 1
    except KeyboardInterrupt:
        print("run: stopping", flush=True)
        return 0
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
        if log is not None:
            log.close()


if __name__ == "__main__":
    sys.exit(main())
