"""Configuration for Amegilla v2"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Inference backend ──
LLM_BACKEND = os.getenv("LLM_BACKEND", "vllm")  # "vllm" | "llamacpp"

# ── LLM endpoint — backend-agnostic name used by LLMClient ──
# Falls back to the backend-specific var for backwards compatibility.
VLLM_ENDPOINT = os.getenv("VLLM_ENDPOINT", "http://127.0.0.1:8051/v1")
LLAMACPP_ENDPOINT = os.getenv("LLAMACPP_ENDPOINT", "http://127.0.0.1:8052/v1")
LLM_ENDPOINT = os.getenv(
    "LLM_ENDPOINT",
    LLAMACPP_ENDPOINT if LLM_BACKEND == "llamacpp" else VLLM_ENDPOINT,
)
# VLM endpoint — defaults to LLM_ENDPOINT if not set (single-server mode)
VLM_ENDPOINT = os.getenv("VLM_ENDPOINT", LLM_ENDPOINT)

# ── vLLM server launch params ──
VLLM_GPU_MEMORY_UTILIZATION = os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.5")
VLLM_QUANTIZATION = os.getenv("VLLM_QUANTIZATION", "awq_marlin")
VLLM_DTYPE = os.getenv("VLLM_DTYPE", "")
VLLM_ATTENTION_BACKEND = os.getenv("VLLM_ATTENTION_BACKEND", "")
VLLM_MAX_MODEL_LEN = os.getenv("VLLM_MAX_MODEL_LEN", "16384")
VLLM_MAX_NUM_SEQS = os.getenv("VLLM_MAX_NUM_SEQS", "40")
VLLM_MAX_NUM_BATCHED_TOKENS = os.getenv("VLLM_MAX_NUM_BATCHED_TOKENS", "16384")

# ── llama.cpp server launch params ──
LLAMACPP_PORT = os.getenv("LLAMACPP_PORT", "8052")
LLAMACPP_MODEL = os.getenv("LLAMACPP_MODEL", "")
LLAMACPP_MMPROJ = os.getenv("LLAMACPP_MMPROJ", "")
LLAMACPP_N_GPU_LAYERS = os.getenv("LLAMACPP_N_GPU_LAYERS", "999")
LLAMACPP_CTX_SIZE = os.getenv("LLAMACPP_CTX_SIZE", "128000")
LLAMACPP_BATCH_SIZE = os.getenv("LLAMACPP_BATCH_SIZE", "8096")
LLAMACPP_UB_SIZE = os.getenv("LLAMACPP_UB_SIZE", "8096")
LLAMACPP_N_PARALLEL = os.getenv("LLAMACPP_N_PARALLEL", "4")
LLAMACPP_FLASH_ATTN = os.getenv("LLAMACPP_FLASH_ATTN", "true")
LLAMACPP_NO_MMAP = os.getenv("LLAMACPP_NO_MMAP", "true")
LLAMACPP_HOST = os.getenv("LLAMACPP_HOST", "0.0.0.0")

# ── Model / LoRA names ──
# For vLLM: these are sent in the "model" field to route to the right LoRA adapter.
# For llama.cpp: the base model is loaded at launch; LoRA adapters are loaded via
# --lora flags. At inference time only the adapter *name* is used (sent as model field
# so the pipeline code is identical for both backends).
VLLM_BASE_MODEL = os.getenv("VLLM_BASE_MODEL", "Qwen/Qwen3.5-9B")
LLM_BASE_MODEL = os.getenv("LLM_BASE_MODEL", VLLM_BASE_MODEL)
LORA_IMAGE_PROMPT = os.getenv("LORA_IMAGE_PROMPT", "image-prompt")
LORA_LAYOUT = os.getenv("LORA_LAYOUT", "layout")
LORA_VLM = os.getenv("LORA_VLM", "vlm")

# LoRA checkpoint paths (set via admin UI, persisted to .env)
LORA_IMAGE_PROMPT_PATH = os.getenv("LORA_IMAGE_PROMPT_PATH", "")
LORA_LAYOUT_PATH = os.getenv("LORA_LAYOUT_PATH", "")

# LoRA enabled flags (toggled via admin UI, persisted to .env)
LORA_IMAGE_PROMPT_ENABLED = os.getenv("LORA_IMAGE_PROMPT_ENABLED", "true").lower() == "true"
LORA_LAYOUT_ENABLED = os.getenv("LORA_LAYOUT_ENABLED", "true").lower() == "true"

# ── Image generation ──
IMAGE_BACKEND = os.getenv("IMAGE_BACKEND", "comfyui")  # "comfyui" | "diffusers"
COMFYUI_URL = os.getenv("COMFYUI_URL", "http://127.0.0.1:8188")
DIFFUSERS_MODEL_ID = os.getenv("DIFFUSERS_MODEL_ID", "black-forest-labs/FLUX.2-klein-9B")
DIFFUSERS_NUM_STEPS = int(os.getenv("DIFFUSERS_NUM_STEPS", "20") or "20")
# FP8 transformer: set to HF repo ID of Photoroom FP8 diffusers repo to enable
DIFFUSERS_FP8_TRANSFORMER_REPO = os.getenv("DIFFUSERS_FP8_TRANSFORMER_REPO", "")
PARALLEL_IMAGE_LAYOUT = os.getenv("PARALLEL_IMAGE_LAYOUT", "false").lower() == "true"

# ── Sampling params (Qwen3.5 recommended, vLLM-compatible only) ──
DESIGN_TEMPERATURE = float(os.getenv("DESIGN_TEMPERATURE", "0.8"))
DESIGN_TOP_P = float(os.getenv("DESIGN_TOP_P", "0.8"))
DESIGN_TOP_K = int(os.getenv("DESIGN_TOP_K", "20") or "20")
DESIGN_MAX_TOKENS = int(os.getenv("DESIGN_MAX_TOKENS", "5000") or "5000")
DESIGN_PRESENCE_PENALTY = float(os.getenv("DESIGN_PRESENCE_PENALTY", "1.5"))

LAYOUT_TEMPERATURE = float(os.getenv("LAYOUT_TEMPERATURE", "0.4"))
LAYOUT_TOP_P = float(os.getenv("LAYOUT_TOP_P", "0.8"))
LAYOUT_TOP_K = int(os.getenv("LAYOUT_TOP_K", "20") or "20")
LAYOUT_MAX_TOKENS = int(os.getenv("LAYOUT_MAX_TOKENS", "5000") or "5000")

TYPOGRAPHY_TEMPERATURE = float(os.getenv("TYPOGRAPHY_TEMPERATURE", "0.3"))
TYPOGRAPHY_MAX_TOKENS = int(os.getenv("TYPOGRAPHY_MAX_TOKENS", "5000") or "5000")

VLM_TEMPERATURE = float(os.getenv("VLM_TEMPERATURE", "0.7"))
VLM_TOP_P = float(os.getenv("VLM_TOP_P", "0.8"))
VLM_TOP_K = int(os.getenv("VLM_TOP_K", "20") or "20")
VLM_MAX_TOKENS = int(os.getenv("VLM_MAX_TOKENS", "4096") or "4096")

# ── Paths ──
FONTS_DIR = PROJECT_ROOT / "fonts"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
CACHE_DIR = PROJECT_ROOT / ".cache"

# ── Caching & timeouts ──
ENABLE_CACHE = os.getenv("ENABLE_CACHE", "true").lower() == "true"
ENABLE_VLM = os.getenv("ENABLE_VLM", "true").lower() == "true"
LLM_REQUEST_TIMEOUT = int(os.getenv("LLM_REQUEST_TIMEOUT", "300") or "300")
COMFYUI_REQUEST_TIMEOUT = int(os.getenv("COMFYUI_REQUEST_TIMEOUT", "600") or "600")
VLM_REQUEST_TIMEOUT = int(os.getenv("VLM_REQUEST_TIMEOUT", "300") or "300")
MULTIMODAL_MAX_IMAGE_SIZE = int(os.getenv("MULTIMODAL_MAX_IMAGE_SIZE", "896") or "896")
MULTIMODAL_IMAGE_QUALITY = int(os.getenv("MULTIMODAL_IMAGE_QUALITY", "85") or "85")
