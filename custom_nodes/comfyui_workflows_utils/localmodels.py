"""Where the repo's own nodes find model folders that docker/models.py downloaded ("repo" entries).

A node never downloads anything while ComfyUI runs: it looks in <ComfyUI>/models/<folder>/<name>/ and, when the files
are not there, says which command fetches them. The name comes from a fixed list of choices, and the resolved folder
must stay inside the models directory (no "..", no symlink pointing out of it).

Importable without ComfyUI: `folder_paths` is only imported when no models directory is passed in.
"""
import re
from pathlib import Path

SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class MissingModelError(RuntimeError):
    """The model files are not in the models folder (or the folder is unsafe)."""


def models_root(models_dir=None):
    if models_dir is None:
        import folder_paths                     # ComfyUI's own module
        models_dir = folder_paths.models_dir
    return Path(models_dir).resolve()


def local_model_dir(folder, name, allowed, required_files=(), workflow="<workflow>", models_dir=None):
    """models/<folder>/<name>/ as a resolved Path, after checking that `name` is one of `allowed`, the path stays inside the
    models directory and every file in `required_files` is there. Raises ValueError for a bad name, MissingModelError for
    missing files (the message names the models.py command that downloads them)."""
    if name not in allowed:
        raise ValueError(f"unknown model '{name}'; choose one of: {', '.join(sorted(allowed))}")
    if not SAFE_NAME.fullmatch(name) or ".." in name:
        raise ValueError(f"unsafe model name '{name}'")
    root = models_root(models_dir)
    target = (root / folder / name).resolve()
    if root != target and root not in target.parents:
        raise MissingModelError(f"models/{folder}/{name} resolves outside the models folder ({target}); refusing to load it")
    for f in required_files:
        p = (target / f).resolve()
        if target != p and target not in p.parents:
            raise MissingModelError(f"models/{folder}/{name}/{f} resolves outside {target} ({p}); refusing to load it")
    missing = [f for f in required_files if not (target / f).is_file()]
    if not target.is_dir() or missing:
        what = f"missing: {', '.join(missing)}" if target.is_dir() else "folder not found"
        raise MissingModelError(
            f"{name} is not installed in models/{folder}/{name} ({what}). Nothing is downloaded while ComfyUI runs. "
            f"Download it with: python /usr/local/bin/models.py download {workflow} "
            f"(in Docker: docker compose exec comfyui python /usr/local/bin/models.py download {workflow})")
    return target
