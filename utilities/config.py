"""Configuration for Amegilla v2 — single vLLM + LoRA routing"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── vLLM endpoint (single server, LoRA adapters selected via model field) ──
VLLM_ENDPOINT = os.getenv("VLLM_ENDPOINT", "http://127.0.0.1:8051/v1")

# Model names sent in the "model" field to select LoRA adapter
VLLM_BASE_MODEL = os.getenv("VLLM_BASE_MODEL", "Qwen/Qwen3.5-9B")
LORA_IMAGE_PROMPT = os.getenv("LORA_IMAGE_PROMPT", "image-prompt")
LORA_LAYOUT = os.getenv("LORA_LAYOUT", "layout")
LORA_VLM = os.getenv("LORA_VLM", "vlm")

# ── Image generation ──
IMAGE_BACKEND = os.getenv("IMAGE_BACKEND", "comfyui")  # "comfyui" | "diffusers"
COMFYUI_URL = os.getenv("COMFYUI_URL", "http://127.0.0.1:8188")
DIFFUSERS_MODEL_ID = os.getenv("DIFFUSERS_MODEL_ID", "black-forest-labs/FLUX.2-klein-9B")
PARALLEL_IMAGE_LAYOUT = os.getenv("PARALLEL_IMAGE_LAYOUT", "false").lower() == "true"

# ── Sampling params (Qwen3.5 recommended, vLLM-compatible only) ──
DESIGN_TEMPERATURE = float(os.getenv("DESIGN_TEMPERATURE", "0.8"))
DESIGN_TOP_P = float(os.getenv("DESIGN_TOP_P", "0.8"))
DESIGN_TOP_K = int(os.getenv("DESIGN_TOP_K", "20"))
DESIGN_MAX_TOKENS = int(os.getenv("DESIGN_MAX_TOKENS", "5000"))
DESIGN_PRESENCE_PENALTY = float(os.getenv("DESIGN_PRESENCE_PENALTY", "1.5"))

LAYOUT_TEMPERATURE = float(os.getenv("LAYOUT_TEMPERATURE", "0.4"))
LAYOUT_TOP_P = float(os.getenv("LAYOUT_TOP_P", "0.8"))
LAYOUT_TOP_K = int(os.getenv("LAYOUT_TOP_K", "20"))
LAYOUT_MAX_TOKENS = int(os.getenv("LAYOUT_MAX_TOKENS", "5000"))

TYPOGRAPHY_TEMPERATURE = float(os.getenv("TYPOGRAPHY_TEMPERATURE", "0.3"))
TYPOGRAPHY_MAX_TOKENS = int(os.getenv("TYPOGRAPHY_MAX_TOKENS", "5000"))

VLM_TEMPERATURE = float(os.getenv("VLM_TEMPERATURE", "0.7"))
VLM_TOP_P = float(os.getenv("VLM_TOP_P", "0.8"))
VLM_TOP_K = int(os.getenv("VLM_TOP_K", "20"))
VLM_MAX_TOKENS = int(os.getenv("VLM_MAX_TOKENS", "4096"))

# ── Paths ──
FONTS_DIR = PROJECT_ROOT / "fonts"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
CACHE_DIR = PROJECT_ROOT / ".cache"

# ── Caching & timeouts ──
ENABLE_CACHE = os.getenv("ENABLE_CACHE", "true").lower() == "true"
LLM_REQUEST_TIMEOUT = int(os.getenv("LLM_REQUEST_TIMEOUT", "300"))
COMFYUI_REQUEST_TIMEOUT = int(os.getenv("COMFYUI_REQUEST_TIMEOUT", "600"))
VLM_REQUEST_TIMEOUT = int(os.getenv("VLM_REQUEST_TIMEOUT", "300"))
MULTIMODAL_MAX_IMAGE_SIZE = int(os.getenv("MULTIMODAL_MAX_IMAGE_SIZE", "896"))
MULTIMODAL_IMAGE_QUALITY = int(os.getenv("MULTIMODAL_IMAGE_QUALITY", "85"))
