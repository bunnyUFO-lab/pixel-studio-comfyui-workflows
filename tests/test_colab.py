"""Tests for the pure parts of cloud/colab/setup.py. No Colab and no network: python tests/test_colab.py"""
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

need_all = set()
for w in colab_setup.MODEL_SETS["all"]:
    need_all |= set(models.required_models(models.select([w])[0]))
check(need <= need_all and {
    "diffusion_models/minimax-h3/minimax_h3_fl2va_pruned_w6a8.safetensors",
    "text_encoders/minimax-h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae/minimax-h3/minimax_h3_video_vae_int8_convrot.safetensors",
    "loras/minimax-h3/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
} <= need_all, f"the all set downloads starter plus the four MiniMax H3 files ({len(need_all)} files)")

print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
sys.exit(0 if all(RESULTS) else 1)
