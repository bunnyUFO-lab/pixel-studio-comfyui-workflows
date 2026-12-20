"""Open a public HTTPS tunnel to the gateway on a Colab runtime: a cloudflared quick tunnel (no account). Used by run.py;
see README.md.

    open_tunnel(8189) -> (process, "https://<name>.trycloudflare.com")

cloudflared is downloaded into BIN_DIR the first time, at a pinned release, and its SHA-256 is checked against the value
below before it is made executable; a mismatch deletes the file and stops. The pin comes from Cloudflare's published
checksums for release CLOUDFLARED_VERSION (the SHA256 list in the release notes on
https://github.com/cloudflare/cloudflared/releases, which matches the asset digest GitHub reports for it).

PSC_CLOUDFLARED_URL may point at another build only together with PSC_CLOUDFLARED_SHA256, its expected SHA-256.

cloudflared's output is read on a background thread for as long as it runs, so the pipe never fills up.
"""
import hashlib
import hmac
import os
import re
import stat
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

BIN_DIR = Path(os.environ.get("PSC_COLAB_BIN", "/content/bin"))
CLOUDFLARED_VERSION = "2026.12.2"
CLOUDFLARED_URL = f"https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/cloudflared-linux-amd64"
CLOUDFLARED_SHA256 = "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2"
KINDS = ("cloudflared",)
QUICK_URL = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com\b")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class VerifyError(RuntimeError):
    pass


def find_cloudflared_url(line):
    """The quick tunnel's address in one line of cloudflared's log, or None."""
    m = QUICK_URL.search(line or "")
    return m.group(0) if m else None


def tunnel_command(port, binary):
    return [str(binary), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{int(port)}"]


def source(env=None):
    """-> (url, expected sha256): the pinned release, or PSC_CLOUDFLARED_URL with its own PSC_CLOUDFLARED_SHA256."""
    env = os.environ if env is None else env
    url = (env.get("PSC_CLOUDFLARED_URL") or "").strip()
    if not url:
        return CLOUDFLARED_URL, CLOUDFLARED_SHA256
    sha = (env.get("PSC_CLOUDFLARED_SHA256") or "").strip().lower()
    if not SHA_RE.match(sha):
        raise VerifyError("PSC_CLOUDFLARED_URL needs PSC_CLOUDFLARED_SHA256, the build's 64-character SHA-256")
    if not url.startswith("https://"):
        raise VerifyError("PSC_CLOUDFLARED_URL must be https://")
    return url, sha


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install(target, fetch, expected):
    """fetch(tmp path) writes the download; it is checked against expected before it is moved into place and made
    executable. -> target. VerifyError (the file removed) on a mismatch."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    tmp.unlink(missing_ok=True)
    try:
        fetch(tmp)
        got = sha256_of(tmp)
    except BaseException:                       # an interrupted download (or Ctrl+C) leaves no partial file behind
        tmp.unlink(missing_ok=True)
        raise
    if not hmac.compare_digest(got, expected):
        tmp.unlink(missing_ok=True)
        raise VerifyError(f"cloudflared download has SHA-256 {got}, expected {expected}: not used")
    tmp.replace(target)
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return target


def _fetch(url):
    def write(path):
        with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    return write


def ensure_binary(env=None):
    """-> the path of a verified cloudflared, downloading it the first time (and again if the file on disk differs)."""
    url, expected = source(env)
    target = BIN_DIR / "cloudflared"
    if target.is_file() and hmac.compare_digest(sha256_of(target), expected):
        return target
    print(f"tunnel: downloading cloudflared {CLOUDFLARED_VERSION if url == CLOUDFLARED_URL else '(custom build)'}", flush=True)
    return install(target, _fetch(url), expected)


def open_tunnel(port, timeout=90, binary=None, env=None):
    """Start the quick tunnel; -> (process, public https URL). RuntimeError when no address shows up within timeout s."""
    binary = binary or ensure_binary(env)
    proc = subprocess.Popen(tunnel_command(port, binary), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env)
    found, seen = [], []
    ready = threading.Event()

    def drain():
        for line in proc.stdout:
            seen.append(line.rstrip())
            del seen[:-20]
            if not found:
                url = find_cloudflared_url(line)
                if url:
                    found.append(url)
                    ready.set()
        ready.set()

    threading.Thread(target=drain, daemon=True, name="cloudflared-log").start()
    deadline = time.time() + timeout
    while not ready.wait(0.5):
        if time.time() > deadline:
            break
    if not found:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        raise RuntimeError(f"cloudflared printed no address within {timeout} s. Its last lines:\n" + "\n".join(seen))
    return proc, found[0]
