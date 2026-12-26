"""Set up ComfyUI for Pixel Studio on a Google Colab GPU runtime (Pixel Studio runs this there; README.md).

    python cloud/colab/setup.py [--comfy /content/ComfyUI] [--models sprite|starter|animate|pixel|<workflow,...>]
                                [--models-dir /content/models] [--comfyui-ref v0.41.3]

The same recipe as docker/Dockerfile and cloud/modal_comfy.py, on the runtime's own Python:
  1. aria2 (for docker/models.py) when missing
  2. ComfyUI at COMFYUI_REF and its requirements, keeping Colab's CUDA build of torch / torchvision / torchaudio
  3. the custom nodes pinned in docker/custom_nodes.txt, each at its commit, with their requirements
  4. docker/requirements-extra.txt with --no-deps
  5. this repository's own nodes (custom_nodes/comfyui_workflows_utils) and workflows (user/default/workflows)
  6. ComfyUI's models/ pointed at --models-dir (local disk, or a Google Drive folder kept between runtimes), and the
     models of the chosen set downloaded there by docker/models.py (files already there are skipped)
Run it again on the same runtime and it only does what is missing.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
COMFYUI_REF = "v0.41.3"          # keep in step with docker/Dockerfile and cloud/modal_comfy.py
COLAB_TORCH = ("torch", "torchvision", "torchaudio")
SPRITE = ["pixel-art/prompt-to-pixel-krea2"]
# cloud/modal_comfy.py STARTER: Z-Image sprites, pixelize and the Qwen sprite edits (a test keeps the two in step)
MODAL_STARTER = ["pixel-art/image-to-pixel", "pixel-art/prompt-to-pixel", "pixel-art/sprite-edit", "pixel-art/sprite-edit-ref",
                 "pixel-art/sprite-edit-refs", "image-edit/qwen-edit"]
ANIMATE = ["pixel-art/sprite-from-prompt-h3"]
MODEL_SETS = {
    "sprite": SPRITE,                       # ~19 GB: Krea 2 int8 + Qwen3-VL 4B encoder + VAE + k2-pixel LoRAs + BiRefNet
    "starter": SPRITE + MODAL_STARTER,      # ~50 GB
    "animate": ANIMATE,                     # ~36 GB: MiniMax H3 FL2VA w6a8 + Qwen3-VL 32B nvfp4 + VAE + 8-step turbo LoRA (L4/A100)
}


def pixel_env_workflows(repo=REPO):
    """The MODELS list of env/pixel.env: every workflow Pixel Studio uses (far more than a Colab disk holds)."""
    for line in (repo / "env" / "pixel.env").read_text(encoding="utf-8").splitlines():
        if line.startswith("MODELS="):
            return [w.strip() for w in line.split("=", 1)[1].split(",") if w.strip()]
    return []


def workflows_for(choice, repo=REPO):
    """A model set name, "pixel", or a comma-separated list of workflow names -> the workflow names."""
    if choice in MODEL_SETS:
        return list(MODEL_SETS[choice])
    if choice == "pixel":
        return pixel_env_workflows(repo)
    names = [w.strip() for w in str(choice).split(",") if w.strip()]
    missing = [n for n in names if not (repo / "workflows" / f"{n}.json").is_file()]
    if not names or missing:
        raise ValueError(f"unknown model set or workflow: {', '.join(missing) or choice!r} "
                         f"(use {', '.join(MODEL_SETS)}, pixel, or workflow names)")
    return names


def parse_custom_nodes(text):
    """docker/custom_nodes.txt -> [(git url, commit)]: one "<url> <commit>" per line, # comments and blanks skipped."""
    out = []
    for raw in text.replace("\r", "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{40}", parts[1]) or not parts[0].startswith("https://"):
            raise ValueError(f"custom_nodes.txt: expected '<https url> <40-char commit>', got {line!r}")
        out.append((parts[0], parts[1]))
    return out


def keep_colab_torch(lines):
    """Requirement lines without torch, torchvision and torchaudio: Colab ships CUDA builds of them, and a plain pip
    install would swap them for others. torchsde and the like stay."""
    out = []
    for line in lines:
        name = re.split(r"[<>=!~;\[ ]", line.strip(), maxsplit=1)[0].lower()
        if name in COLAB_TORCH:
            continue
        out.append(line.rstrip("\n"))
    return out


def node_dir(url):
    return url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")


def has_commit(repo_dir, commit):
    return subprocess.run(["git", "-C", str(repo_dir), "cat-file", "-e", f"{commit}^{{commit}}"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def run(cmd, **kw):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def pip_requirements(path, work):
    """pip install -r a requirements file, without the torch lines."""
    if not path.is_file():
        return
    kept = work / f"req-{path.parent.name}.txt"
    kept.write_text("\n".join(keep_colab_torch(path.read_text(encoding="utf-8").splitlines())) + "\n", encoding="utf-8")
    run([sys.executable, "-m", "pip", "install", "-q", "-r", kept])


def install_comfyui(comfy, ref, work):
    if not (comfy / "main.py").is_file():
        run(["git", "clone", "-q", "--depth", "1", "--branch", ref, "https://github.com/comfyanonymous/ComfyUI", comfy])
    pip_requirements(comfy / "requirements.txt", work)


def install_nodes(comfy, work, repo=REPO):
    nodes = comfy / "custom_nodes"
    for url, commit in parse_custom_nodes((repo / "docker" / "custom_nodes.txt").read_text(encoding="utf-8")):
        d = nodes / node_dir(url)
        if not d.is_dir():
            run(["git", "clone", "-q", url, d])
        elif not has_commit(d, commit):              # an older clone: fetch the pinned commit first
            run(["git", "-C", d, "fetch", "-q", "origin", commit])
        run(["git", "-C", d, "checkout", "-q", commit])
        pip_requirements(d / "requirements.txt", work)
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-r", repo / "docker" / "requirements-extra.txt"])
    shutil.copytree(repo / "custom_nodes" / "comfyui_workflows_utils", nodes / "comfyui_workflows_utils", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(repo / "workflows", comfy / "user" / "default" / "workflows", dirs_exist_ok=True)


def link_models(comfy, models_dir):
    """Point ComfyUI's models/ at models_dir (its empty folder layout copied there first)."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    here = comfy / "models"
    if here.is_symlink():
        if Path(os.readlink(here)) == models_dir:
            return
        here.unlink()
    elif here.is_dir():
        if here.resolve() == models_dir.resolve():
            return
        shutil.copytree(here, models_dir, dirs_exist_ok=True)
        shutil.rmtree(here)
    here.symlink_to(models_dir, target_is_directory=True)


def download_models(workflows, models_dir, repo=REPO):
    env = dict(os.environ, WORKFLOWS_DIR=str(repo / "workflows"), MODELS_DIR=str(models_dir))
    run([sys.executable, repo / "docker" / "models.py", "download", *workflows], env=env)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--comfy", default="/content/ComfyUI", help="where ComfyUI goes")
    ap.add_argument("--models", default="sprite", help=f"{', '.join(MODEL_SETS)}, pixel, or workflow names (comma separated)")
    ap.add_argument("--models-dir", default="/content/models", help="where the models are kept (a Drive folder keeps them)")
    ap.add_argument("--comfyui-ref", default=COMFYUI_REF)
    a = ap.parse_args(argv)
    try:
        workflows = workflows_for(a.models)
    except ValueError as e:
        sys.exit(f"setup: {e}")
    comfy, work = Path(a.comfy), Path(a.comfy).parent / "psc-setup"
    work.mkdir(parents=True, exist_ok=True)
    if not shutil.which("aria2c"):
        run(["apt-get", "update", "-qq"])
        run(["apt-get", "install", "-y", "-qq", "aria2"])
    install_comfyui(comfy, a.comfyui_ref, work)
    install_nodes(comfy, work)
    link_models(comfy, a.models_dir)
    print(f"setup: models for {', '.join(workflows)}", flush=True)
    download_models(workflows, a.models_dir)
    print("setup: done", flush=True)


if __name__ == "__main__":
    main()
