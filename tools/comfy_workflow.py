"""Small helpers for generating ComfyUI UI-format workflow JSON (used by tools/build_*.py)."""
import json
import uuid
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parent.parent / "workflows"

# Shared by the image-to-SVG workflows
UPSCALER = "RealESRGAN_x4plus_anime_6B.pth"   # 18 MB, BSD-3, made for illustrations / line art
UPSCALER_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
ALPHA_CUTOFF = 0.5   # pixels more transparent than this are dropped

# Wan 2.2 Remix (image-to-video and video extension)
HIGH = "Wan2.2_Remix_NSFW_i2v_14b_high_lighting_fp8_e4m3fn_v3.0.safetensors"
LOW = "Wan2.2_Remix_NSFW_i2v_14b_low_lighting_fp8_e4m3fn_v3.0.safetensors"
TEXT_ENCODER = "nsfw_wan_umt5-xxl_fp8_scaled.safetensors"
VAE = "wan_2.1_vae.safetensors"

# Download sources, stored on each loader node as properties.models (read by ComfyUI's
# missing-models dialog and by docker/models.py).
HF = "https://huggingface.co"
URLS = {
    HIGH: f"{HF}/FX-FeiHou/wan2.2-Remix/resolve/main/NSFW/{HIGH}",
    LOW: f"{HF}/FX-FeiHou/wan2.2-Remix/resolve/main/NSFW/{LOW}",
    TEXT_ENCODER: f"{HF}/NSFW-API/NSFW-Wan-UMT5-XXL/resolve/main/{TEXT_ENCODER}",
    VAE: f"{HF}/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/{VAE}",
}

# Official Wan negative prompt (the model was trained with it) plus a few English extras.
NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走, "
    "slow motion, static, frozen, watermark, subtitles, blurry, deformed, extra limbs"
)

# Qwen-Image-2.1 (edit / repaint); Qwen Research licence (non-commercial)
QWEN_HF = "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main"
QWEN_MODEL = "qwen_image_2.1_int8_convrot.safetensors"
QWEN_TE = "qwen3vl_8b_int8_convrot.safetensors"
QWEN_VAE = "qwen_image_2.1_vae_bf16.safetensors"

# Background removal (core LoadBackgroundRemovalModel), MIT
BIREFNET = "birefnet.safetensors"
BIREFNET_URL = "https://huggingface.co/Comfy-Org/BiRefNet/resolve/main/background_removal/birefnet.safetensors"


def repo_model(name, repo, revision, directory, files, optional=False):
    """A properties.models entry for a folder of files from a Hugging Face repo, pinned to one commit. docker/models.py
    downloads exactly `files` into models/<directory>/<name>/ ("optional": only with --with-optional); the repo's own
    nodes load them from there. Sizes in the comments are the whole folder."""
    return {"name": name, "repo": repo, "revision": revision, "directory": directory, "files": list(files), "optional": optional}


# BiRefNet by ZhengPeng7 (MIT) for the repo's own BiRefNetMatte node (alpha cut-out), loaded from models/birefnet/<name>/
_BIREFNET_FILES = ["BiRefNet_config.py", "birefnet.py", "config.json", "model.safetensors"]
BIREFNET_GENERAL = repo_model("BiRefNet-general", "ZhengPeng7/BiRefNet", "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
                              "birefnet", _BIREFNET_FILES)                    # 0.44 GB, 1024 px
BIREFNET_HR = repo_model("BiRefNet_HR", "ZhengPeng7/BiRefNet_HR", "a7a562f6fd16021180f2f4348f4de003a2d3d1e1",
                         "birefnet", _BIREFNET_FILES, optional=True)         # 0.44 GB, 2048 px

# OmniSVG 1.1 (OmniSVG, Apache-2.0) text/image -> SVG, loaded by the repo's own OmniSVG nodes from models/omnisvg/<name>/.
# The checkpoints carry only config + weights; the tokenizer and image processor come from the Qwen2.5-VL repo (Apache-2.0
# 7B; the files are identical in the 3B repo the 4B model was trained from).
OMNISVG_4B = repo_model("OmniSVG1.1_4B", "OmniSVG/OmniSVG1.1_4B", "117d4c4541839e02943554fe71c0a0d54fcef819",
                        "omnisvg", ["config.json", "pytorch_model.bin"])                      # 7.7 GB
OMNISVG_8B = repo_model("OmniSVG1.1_8B", "OmniSVG/OmniSVG1.1_8B", "f45d8cb9622e3c8cf94076e871cf2a03ef79349d",
                        "omnisvg", ["config.json", "pytorch_model.bin"], optional=True)       # 17.2 GB
OMNISVG_PROCESSOR = repo_model("Qwen2.5-VL-processor", "Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5",
                               "omnisvg", ["chat_template.json", "merges.txt", "preprocessor_config.json", "tokenizer.json",
                                           "tokenizer_config.json", "vocab.json"])            # 11.5 MB


# Z-Image Turbo (Tongyi-MAI, Apache-2.0) text-to-image, Comfy-Org repack
ZIMAGE_HF = "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files"
# 8-bit builds (int8 model 5.8 GB, fp8 text encoder 5.3 GB) instead of bf16 (11.5 + 7.5 GB): on the RTX 4090 the
# sprite workflow peaks at 14.5 GB instead of 21.8 GB, loads ~40% faster and makes the same images, so a local
# LLM fits beside it. Measured 2026-10-05 (game-dev workspace card "ComfyUI Pixel-Art Efficiency").
ZIMAGE_MODEL = "z_image_turbo_int8_convrot.safetensors"
ZIMAGE_TE = "qwen_3_4b_fp8_mixed.safetensors"
ZIMAGE_VAE = "ae.safetensors"
# Pixel-art style LoRA for Z-Image Turbo (tarn59, Apache-2.0), trigger "Pixel art style."
PIXEL_LORA = "pixel_art_style_z_image_turbo.safetensors"
PIXEL_LORA_URL = "https://huggingface.co/tarn59/pixel_art_style_lora_z_image_turbo/resolve/main/" + PIXEL_LORA

# Krea 2 Turbo (Krea, Krea 2 Community Licence: free commercial use under ~$1M revenue / 50 seats, deployers must
# filter content) text-to-image, Comfy-Org repack. 12.9B, 8 steps, no CFG, 1K-2K. Text only: no edit mode.
KREA2_HF = "https://huggingface.co/Comfy-Org/Krea-2/resolve/main"
KREA2_MODEL = "krea2_turbo_int8_convrot.safetensors"     # 13.5 GB
KREA2_TE = "qwen3vl_4b_int8_convrot.safetensors"          # 4.9 GB
KREA2_VAE = "qwen_image_vae.safetensors"                  # 0.25 GB
# Pixel-art LoRAs for Krea 2 (e-n-v-y, MIT), one per logical grid across a 1024 px image. Trigger "pixel art"
# (the author: k2-pixel64 works best without it).
K2_PIXEL_HF = "https://huggingface.co/e-n-v-y/Krea-2-Pixel-Art/resolve/main"
K2_PIXEL_LORAS = {32: "k2-pixel32.safetensors", 64: "k2-pixel64.safetensors", 128: "k2-pixel128.safetensors"}

# Pixel-art sprite animation LoRA for Wan 2.2 I2V (styly-agents, Apache-2.0); same file on HIGH and LOW
PIXEL_ANIM_LORA = "wan2.2_animate_adapter_model.safetensors"
PIXEL_ANIM_LORA_URL = "https://huggingface.co/styly-agents/Wan2-2-pixel-animate/resolve/main/" + PIXEL_ANIM_LORA

# Wan Animate 2 (Wan-Video, Apache-2.0) motion transfer, Comfy-Org repack
ANIMATE_HF = "https://huggingface.co/Comfy-Org/Wan-Animate-2/resolve/main"
ANIMATE_MODEL = "wan_animate_2_int8_convrot.safetensors"
ANIMATE_LORA = "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
CLIP_VISION_H = "clip_vision_h.safetensors"

# Fast local video models for sprites (tools/build_pixel_sprite_fast.py). Base models Apache-2.0, Comfy-Org repacks.
WAN21_HF = f"{HF}/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files"
WAN22_HF = f"{HF}/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"
TI2V_5B = "wan2.2_ti2v_5B_fp16.safetensors"           # 10 GB, Wan 2.2 text/image-to-video 5B, 24 fps
WAN22_VAE = "wan2.2_vae.safetensors"                   # the 5B's own VAE (16x spatial); 14B models use wan_2.1_vae
VACE_1_3B = "wan2.1_vace_1.3B_fp16.safetensors"       # 4.3 GB, Wan 2.1 T2V 1.3B + VACE (first/last frame, pose)
# Step-distill LoRAs. FastWan (FastVideo, Apache-2.0) is the one fit to ship; Turbo (quanhaol, code CC-BY-NC-SA-4.0)
# and CausVid (tianweiy, CC-BY-NC-4.0) are non-commercial, kept for comparison only.
FASTWAN_5B_LORA = "Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors"
TURBO_5B_LORA = "Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors"
CAUSVID_1_3B_LORA = "Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors"
KIJAI_HF = f"{HF}/Kijai/WanVideo_comfy/resolve/main"
# Frame interpolation (core FrameInterpolate node), RIFE 4.26 (MIT), 22 MB
RIFE = "rife_v4.26.safetensors"
RIFE_URL = f"{HF}/Comfy-Org/Frame-Interpolation/resolve/main/frame_interpolation/{RIFE}"
URLS.update({
    TI2V_5B: f"{WAN22_HF}/diffusion_models/{TI2V_5B}",
    WAN22_VAE: f"{WAN22_HF}/vae/{WAN22_VAE}",
    VACE_1_3B: f"{WAN21_HF}/diffusion_models/{VACE_1_3B}",
    FASTWAN_5B_LORA: f"{KIJAI_HF}/FastWan/{FASTWAN_5B_LORA}",
    TURBO_5B_LORA: f"{HF}/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF/resolve/main/{TURBO_5B_LORA}",
    CAUSVID_1_3B_LORA: f"{KIJAI_HF}/{CAUSVID_1_3B_LORA}",
    RIFE: RIFE_URL,
})

# Node colors as (color, bgcolor)
GREEN, RED, YELLOW, BLUE = ("#232", "#353"), ("#322", "#533"), ("#432", "#653"), ("#223", "#335")


def inp(name, type_, widget=None):
    d = {"name": name, "type": type_, "link": None}
    if widget:
        d["widget"] = {"name": widget}
    return d


def out(name, type_, widget=None):
    d = {"name": name, "type": type_, "links": []}
    if widget:
        d["widget"] = {"name": widget}
    return d


class Graph:
    def __init__(self):
        self.nodes, self.links, self.by_id = [], [], {}

    def node(self, id_, type_, pos, size, inputs=(), outputs=(), widgets=None, title=None, mode=0, color=None,
             props=None):
        n = {
            "id": id_, "type": type_, "pos": pos, "size": size, "flags": {}, "order": 0, "mode": mode,
            "inputs": list(inputs), "outputs": list(outputs),
            "properties": props if props is not None else {"Node name for S&R": type_},
        }
        if widgets is not None:
            n["widgets_values"] = widgets
        if title:
            n["title"] = title
        if color:
            n["color"], n["bgcolor"] = color
        self.nodes.append(n)
        self.by_id[id_] = n

    def link(self, src, src_slot, dst, dst_slot):
        s, d = self.by_id[src], self.by_id[dst]
        link_id = len(self.links) + 1
        self.links.append([link_id, src, src_slot, dst, dst_slot, s["outputs"][src_slot]["type"]])
        s["outputs"][src_slot]["links"].append(link_id)
        s["outputs"][src_slot]["slot_index"] = src_slot
        d["inputs"][dst_slot]["link"] = link_id

    def save(self, path, name, groups=(), scale=0.7, offset=(60, 120), app=None):
        """Write the workflow; `name` seeds a stable workflow id. app = (inputs, outputs) for ComfyUI's App Mode:
        inputs = [(node_id, widget_name), ...], outputs = [node_id, ...] (the workflow then also opens as a simple
        form; Toggle App Mode shows the graph)."""
        for i, n in enumerate(sorted(self.nodes, key=lambda n: (n["pos"][0], n["pos"][1]))):
            n["order"] = i
        workflow = {
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, name)),
            "revision": 0,
            "last_node_id": max(self.by_id),
            "last_link_id": len(self.links),
            "nodes": self.nodes,
            "links": self.links,
            "groups": [{"id": i + 1, "title": t, "bounding": b, "color": c, "flags": {}}
                       for i, (t, b, c) in enumerate(groups)],
            "config": {},
            "extra": {"ds": {"scale": scale, "offset": list(offset)}},
            "version": 0.4,
        }
        if app is not None:
            ins, outs = app
            workflow["extra"]["linearMode"] = True
            workflow["extra"]["linearData"] = {"inputs": [[str(i), w] for i, w in ins], "outputs": [str(o) for o in outs]}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(workflow, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {path} ({len(self.nodes)} nodes, {len(self.links)} links)")
