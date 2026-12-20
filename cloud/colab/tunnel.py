"""Open a public HTTPS tunnel to the gateway on a Colab runtime: a cloudflared quick tunnel (the default, no account)
or ngrok (needs NGROK_AUTHTOKEN). Used by run.py; see README.md.

    open_tunnel("cloudflared", 8189) -> (process, "https://<name>.trycloudflare.com")

The binaries are downloaded into BIN_DIR the first time. Their output is read on a background thread for as long as
they run, so the pipe never fills up.
"""
import json
import os
import re
import stat
import subprocess
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

BIN_DIR = Path(os.environ.get("PSC_COLAB_BIN", "/content/bin"))
CLOUDFLARED_URL = os.environ.get("PSC_CLOUDFLARED_URL",
                                 "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64")
NGROK_URL = os.environ.get("PSC_NGROK_URL", "https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz")
KINDS = ("cloudflared", "ngrok")
QUICK_URL = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com\b")


def find_cloudflared_url(line):
    """The quick tunnel's address in one line of cloudflared's log, or None."""
    m = QUICK_URL.search(line or "")
    return m.group(0) if m else None


def find_ngrok_url(line):
    """The public https address in one line of ngrok's JSON log (--log-format json), or None."""
    try:
        rec = json.loads(line)
    except (TypeError, ValueError):
        return None
    url = rec.get("url") if isinstance(rec, dict) else None
    return url if isinstance(url, str) and url.startswith("https://") else None


def tunnel_command(kind, port, binary):
    if kind == "cloudflared":
        return [str(binary), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{int(port)}"]
    if kind == "ngrok":
        return [str(binary), "http", f"127.0.0.1:{int(port)}", "--log", "stdout", "--log-format", "json"]
    raise ValueError(f"unknown tunnel {kind!r} (use {' or '.join(KINDS)})")


def _download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(target)


def ensure_binary(kind):
    """-> the path of cloudflared or ngrok, downloading it the first time."""
    target = BIN_DIR / kind
    if target.is_file():
        return target
    print(f"tunnel: downloading {kind}", flush=True)
    if kind == "cloudflared":
        _download(CLOUDFLARED_URL, target)
    else:
        archive = BIN_DIR / "ngrok.tgz"
        _download(NGROK_URL, archive)
        with tarfile.open(archive) as t:
            member = t.getmember("ngrok")
            if not member.isfile():
                raise RuntimeError("the ngrok archive does not hold a plain ngrok file")
            with t.extractfile(member) as src, open(target, "wb") as dst:
                dst.write(src.read())
        archive.unlink()
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return target


def open_tunnel(kind, port, timeout=90, binary=None, env=None):
    """Start the tunnel; -> (process, public https URL). RuntimeError when no address shows up within timeout s."""
    if kind == "ngrok" and not (env or os.environ).get("NGROK_AUTHTOKEN"):
        raise RuntimeError("ngrok needs a Colab secret NGROK_AUTHTOKEN (or use the cloudflared tunnel)")
    binary = binary or ensure_binary(kind)
    find = find_cloudflared_url if kind == "cloudflared" else find_ngrok_url
    proc = subprocess.Popen(tunnel_command(kind, port, binary), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env)
    found, seen = [], []
    ready = threading.Event()

    def drain():
        for line in proc.stdout:
            seen.append(line.rstrip())
            del seen[:-20]
            if not found:
                url = find(line)
                if url:
                    found.append(url)
                    ready.set()
        ready.set()

    threading.Thread(target=drain, daemon=True, name=f"{kind}-log").start()
    deadline = time.time() + timeout
    while not ready.wait(0.5):
        if time.time() > deadline:
            break
    if not found:
        proc.terminate()
        raise RuntimeError(f"{kind} printed no address within {timeout} s. Its last lines:\n" + "\n".join(seen))
    return proc, found[0]
