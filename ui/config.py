"""UI config — styles, sizes, model registry"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Model registry for the admin panel. Each entry is a service the user can
# start/stop. Ports must match the compose files under models/ (ui polls /health
# on these ports to show live status).
MODELS = {
    "vllm-a3b": {
        "name": "vLLM - Qwen3.5-35B-A3B-FP8 (MoE, current)",
        "port": 8005, "status": "stopped", "uptime": "—",
        "version": "docker-compose.vllm-a3b.yml",
    },
    "vllm-qwen36-fp8": {
        "name": "vLLM - Qwen3.6-35B-A3B-FP8 (A/B)",
        "port": 8005, "status": "stopped", "uptime": "—",
        "version": "docker-compose.vllm-qwen36-fp8.yml",
    },
    "vllm-gemma4": {
        "name": "vLLM - Gemma-4-26B-A4B-it (A/B, non-Qwen)",
        "port": 8005, "status": "stopped", "uptime": "—",
        "version": "docker-compose.vllm-gemma4.yml",
    },
    "vllm-27b-lora": {
        "name": "vLLM - Qwen3.5-27B-FP8 + layout LoRA (legacy A/B)",
        "port": 8004, "status": "stopped", "uptime": "—",
        "version": "docker-compose.vllm.yml",
    },
    "comfy-ui": {
        "name": "ComfyUI (image gen)",
        "port": 8188, "status": "stopped", "uptime": "—",
        "version": "ComfyUI",
    },
    "diffusers": {
        "name": "Diffusers (image gen fallback)",
        "port": None, "status": "stopped", "uptime": "—",
        "version": "FLUX",
    },
}

# Styles and categories are loaded from ui/styles.json at import time.
# Adding a new style means editing that file only.
#
# STYLES: flat list[dict] kept in input order. Back-compat shape - every
#   existing consumer (ui/main.py::STYLES lookups, templates, etc.) keeps
#   working unchanged.
# STYLE_CATEGORIES: list[{id, name, description}] from the JSON's
#   categories block. The /style page groups the gallery by these.
# STYLES_BY_CATEGORY: {category_id: list[style]} derived at load time so
#   the template doesn't have to filter on every render.
import json as _json

_STYLES_JSON = Path(__file__).resolve().parent / "styles.json"
with _STYLES_JSON.open("r", encoding="utf-8") as _f:
    _styles_data = _json.load(_f)

STYLE_CATEGORIES = list(_styles_data["categories"])
STYLES = list(_styles_data["styles"])

# Sanity-check on load. Raising here means a malformed edit fails at UI
# startup rather than silently dropping rows at request time.
_valid_cat_ids = {c["id"] for c in STYLE_CATEGORIES}
_seen_names = set()
for _s in STYLES:
    if not _s.get("name"):
        raise ValueError(f"styles.json row missing 'name': {_s}")
    if _s["name"] in _seen_names:
        raise ValueError(f"styles.json duplicate name: {_s['name']!r}")
    _seen_names.add(_s["name"])
    if _s.get("category") not in _valid_cat_ids:
        raise ValueError(
            f"styles.json {_s['name']!r}: unknown category {_s.get('category')!r}; "
            f"valid ids: {sorted(_valid_cat_ids)}"
        )
    for _req in ("visual_prompt", "typography_prompt"):
        if not _s.get(_req):
            raise ValueError(f"styles.json {_s['name']!r}: missing {_req}")

STYLES_BY_CATEGORY = {c["id"]: [] for c in STYLE_CATEGORIES}
for _s in STYLES:
    STYLES_BY_CATEGORY[_s["category"]].append(_s)


SIZE_PRESETS = [
    {"name": "Instagram Square",    "width": 1080, "height": 1080, "orientation": "square"},
    {"name": "Instagram Portrait",  "width": 1080, "height": 1350, "orientation": "portrait"},
    {"name": "Instagram Story",     "width": 1080, "height": 1920, "orientation": "portrait"},
    {"name": "Facebook Post",       "width": 1200, "height": 630,  "orientation": "landscape"},
    {"name": "Twitter Post",        "width": 1200, "height": 675,  "orientation": "landscape"},
    {"name": "Pinterest Pin",       "width": 1000, "height": 1500, "orientation": "portrait"},
    {"name": "Digital Poster 16:9", "width": 1920, "height": 1080, "orientation": "landscape"},
    {"name": "Digital Poster 4:3",  "width": 1600, "height": 1200, "orientation": "landscape"},
    {"name": "Digital Poster 2:3",  "width": 1200, "height": 1800, "orientation": "portrait"},
    {"name": "Digital Poster 3:4",  "width": 1200, "height": 1600, "orientation": "portrait"},
    {"name": "Digital Poster 9:16", "width": 1080, "height": 1920, "orientation": "portrait"},
    {"name": "YouTube Thumbnail",   "width": 1280, "height": 720,  "orientation": "landscape"},
    {"name": "Desktop Wallpaper",   "width": 1920, "height": 1080, "orientation": "landscape"},
    {"name": "Mobile Wallpaper",    "width": 1080, "height": 1920, "orientation": "portrait"},
    {"name": "Web Banner",          "width": 1200, "height": 400,  "orientation": "landscape"},
]
