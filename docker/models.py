"""List and download the models that workflows need.

Model requirements are read from the workflow JSON files themselves: each loader node
carries a `properties.models` list (the same metadata ComfyUI's "missing models" dialog uses).
An entry is either one file:

    {"name": "x.safetensors", "url": "https://...", "directory": "loras"}

or a folder of files from a Hugging Face repo, pinned to one commit (for models a node loads
from a folder, such as OmniSVG and BiRefNet; stored in models/<directory>/<name>/):

    {"name": "BiRefNet-general", "repo": "ZhengPeng7/BiRefNet", "revision": "<40-char commit>",
     "directory": "birefnet", "files": ["config.json", "model.safetensors", ...], "optional": false}

Only the listed files are fetched, from https://huggingface.co/<repo>/resolve/<revision>/<file>. An `optional`
entry (a bigger alternative to the default) is listed but only downloaded with --with-optional.

    models [list] [WORKFLOW...]   show required models and whether they are present (offline)
    models download [--with-optional] [WORKFLOW...]  download missing models (resumes partial files)

WORKFLOW is a path under workflows/ without ".json" (e.g. image-to-video/wan22-remix),
a bare file name, or "all". With no WORKFLOW, the MODELS env var is used (comma separated).
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote, urlparse

WORKFLOWS = Path(os.environ.get("WORKFLOWS_DIR", "/opt/ComfyUI/user/default/workflows"))
MODELS = Path(os.environ.get("MODELS_DIR", "/opt/ComfyUI/models"))

REPO_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
REVISION = re.compile(r"^[0-9a-f]{40}$")


def all_workflows():
    return sorted(p for p in WORKFLOWS.rglob("*.json") if not p.name.startswith("."))


def workflow_name(path):
    return path.relative_to(WORKFLOWS).with_suffix("").as_posix()


def select(names):
    if not names or names == ["all"]:
        return all_workflows()
    found = []
    for name in names:
        name = name.strip().removesuffix(".json")
        matches = [p for p in all_workflows() if workflow_name(p) == name or p.stem == name]
        if not matches:
            sys.exit(f"models: no workflow named '{name}' under workflows/")
        found += matches
    return found


def iter_nodes(wf):
    yield from wf.get("nodes", [])
    for sub in wf.get("definitions", {}).get("subgraphs", []):
        yield from sub.get("nodes", [])


def safe_rel(value, what, where):
    """A relative path made only of plain segments: no "..", no ".", no backslash, drive letter or leading slash."""
    if not isinstance(value, str) or not value or value.startswith("/") or "\\" in value or ":" in value:
        sys.exit(f"models: unsafe {what} '{value}' in {where}")
    if any(part in ("", ".", "..") for part in value.split("/")):
        sys.exit(f"models: unsafe {what} '{value}' in {where}")
    return value


def repo_spec(m, where):
    """Validate a {"repo", "revision", "files", ...} entry; returns the spec stored for it."""
    if not REPO_NAME.fullmatch(str(m["repo"])):
        sys.exit(f"models: bad repo '{m['repo']}' in {where} (expected owner/name)")
    if not REVISION.fullmatch(str(m.get("revision", ""))):
        sys.exit(f"models: '{m['name']}' in {where} must pin a 40-character commit in 'revision' (not a branch)")
    files = m.get("files")
    if not isinstance(files, list) or not files:
        sys.exit(f"models: '{m['name']}' in {where} needs a non-empty 'files' list")
    return {"repo": m["repo"], "revision": m["revision"], "optional": bool(m.get("optional")),
            "files": [safe_rel(f, "file name", where) for f in files]}


def required_models(path):
    """{relative path under models/: spec}. spec is {"url": ...} for one file, or {"repo", "revision", "files", "optional"}
    for a folder of files (the relative path is then the folder: <directory>/<name>)."""
    wf = json.loads(path.read_text(encoding="utf-8"))
    seen = {}
    for node in iter_nodes(wf):
        if node.get("mode") in (2, 4):  # muted / bypassed nodes don't need their models
            continue
        for m in node.get("properties", {}).get("models", []) or []:
            if not (m.get("name") and m.get("directory") and (m.get("url") or m.get("repo"))):
                continue
            if m.get("repo"):
                rel = safe_rel(m["directory"], "directory", path.name) + "/" + safe_rel(m["name"], "name", path.name)
                seen[rel] = repo_spec(m, path.name)
                continue
            rel = Path(m["directory"]) / m["name"]
            if rel.is_absolute() or ".." in rel.parts:
                sys.exit(f"models: unsafe path '{rel}' in {path.name}")
            seen[rel.as_posix()] = {"url": m["url"]}
    return seen


def inside(base, target):
    """True when `target`, with symlinks followed, is `base` or below it."""
    base, target = Path(base).resolve(), Path(target).resolve()
    return target == base or base in target.parents


def repo_files(rel, spec):
    return [(name, MODELS / rel / name) for name in spec["files"]]


def partial_marker(target):
    return target.with_name(target.name + ".aria2").exists() or target.with_name(target.name + ".part").exists()


def status(rel, spec=None):
    """ok / missing / partial, or unsafe when a repo entry's folder or file resolves outside the models folder."""
    if spec and "repo" in spec:
        base = MODELS / rel
        files = [p for _, p in repo_files(rel, spec)]
        if not inside(MODELS, base) or any(not inside(base, p) for p in files):
            return "unsafe"
        have = [p for p in files if p.is_file()]
        if len(have) == len(files) and not any(partial_marker(p) for p in files):
            return "ok"
        return "partial" if have or any(partial_marker(p) for p in files) else "missing"
    target = MODELS / rel
    if partial_marker(target):
        return "partial"
    return "ok" if target.exists() else "missing"


def size_of(rel, spec):
    if "repo" in spec:
        return sum(p.stat().st_size for _, p in repo_files(rel, spec) if p.is_file())
    return (MODELS / rel).stat().st_size


def cmd_list(paths, with_optional=False):
    for path in paths:
        reqs = required_models(path)
        print(f"{workflow_name(path)}  ({len(reqs)} models)")
        if not reqs:
            print("  (no downloadable models listed - fine if it needs none; otherwise add properties.models to its loader nodes)")
        for rel, spec in reqs.items():
            st = status(rel, spec)
            optional = bool(spec.get("optional"))
            label = "optional" if st == "missing" and optional and not with_optional else st   # not counted as missing
            size = f"{size_of(rel, spec) / 1e9:6.2f} GB" if st == "ok" else ""
            shown = rel + "/" if "repo" in spec else rel
            extra = f"  ({spec['repo']} @ {spec['revision'][:7]}{', optional' if optional else ''})" if "repo" in spec else ""
            print(f"  [{label:7}] {shown} {size}{extra}")


def cmd_download(paths, with_optional=False):
    todo = {}
    for path in paths:
        for rel, spec in required_models(path).items():
            if rel in todo:
                merged = dict(spec)
                if "optional" in todo[rel] or "optional" in spec:
                    merged["optional"] = bool(todo[rel].get("optional")) and bool(spec.get("optional"))
                todo[rel] = merged
            else:
                todo[rel] = dict(spec)
    skipped = [rel for rel, spec in todo.items() if spec.get("optional") and not with_optional and status(rel, spec) != "ok"]
    todo = {rel: spec for rel, spec in todo.items() if rel not in skipped}
    missing = {rel: spec for rel, spec in todo.items() if status(rel, spec) != "ok"}
    print(f"models: {len(todo) - len(missing)}/{len(todo)} present, {len(missing)} to download")
    if skipped:
        print(f"models: skipping optional {', '.join(skipped)} (add --with-optional to download)")
    failed = []
    for rel, spec in missing.items():
        if status(rel, spec) == "unsafe":
            sys.exit(f"models: refusing {rel}: it leaves the models folder (symlink or bad path)")
        print(f"models: downloading {rel}", flush=True)
        if "repo" in spec:
            ok = True
            for name, target in repo_files(rel, spec):
                if target.is_file() and not partial_marker(target):
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{quote(name)}"
                ok = download(url, target) and ok
        else:
            target = MODELS / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            ok = download(spec["url"], target)
        if not ok:
            print(f"models: FAILED {rel}", flush=True)
            failed.append(rel)
    if failed:
        sys.exit(f"models: {len(failed)} download(s) failed: {', '.join(failed)}")
    print("models: all present")


def download(url, target):
    host = urlparse(url).hostname or ""
    if host.endswith("civitai.com"):
        # Civitai needs an API key and redirects to a signed storage URL, so the key goes in the query
        # string (an auth header would be forwarded to the storage host). curl doesn't echo URLs on errors,
        # which keeps the key out of the logs.
        token = os.environ.get("CIVITAI_TOKEN")
        if not token:
            print("models: Civitai downloads need an API key - set CIVITAI_TOKEN in .secrets.env "
                  "(civitai.com > Account settings > API Keys)", flush=True)
            return False
        sep = "&" if "?" in url else "?"
        part = target.with_name(target.name + ".part")
        ok = subprocess.call(["curl", "-fL", "-sS", "-C", "-", "-o", str(part), f"{url}{sep}token={token}"]) == 0
        if ok:
            part.rename(target)
        return ok
    args = ["aria2c", "--console-log-level=warn", "--summary-interval=30", "-x", "8", "-s", "8", "-c",
            "-d", str(target.parent), "-o", target.name]
    token = os.environ.get("HF_TOKEN")
    if token and host in ("huggingface.co", "hf.co"):
        args.append(f"--header=Authorization: Bearer {token}")
    return subprocess.call(args + [url]) == 0


def main(argv):
    with_optional = "--with-optional" in argv
    argv = [a for a in argv if a != "--with-optional"]
    cmd = argv[0] if argv and argv[0] in ("list", "download") else "list"
    names = argv[1:] if argv and argv[0] == cmd else argv
    if not names:
        names = [n for n in os.environ.get("MODELS", "").split(",") if n.strip()] or ["all"]
    paths = select(names)
    (cmd_download if cmd == "download" else cmd_list)(paths, with_optional)


if __name__ == "__main__":
    main(sys.argv[1:])
