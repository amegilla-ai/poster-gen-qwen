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
# Which LLM family is running - drives payload quirks (Qwen thinking flag, /no_think suffix)
LLM_FAMILY = os.getenv("LLM_FAMILY", "qwen").lower()


def no_think_suffix() -> str:
    """Return ' /no_think' for Qwen3 family, empty for others. Qwen3 interprets
    the suffix as a control token; other families treat it as literal text."""
    return " /no_think" if os.getenv("LLM_FAMILY", "qwen").lower() == "qwen" else ""
LORA_IMAGE_PROMPT = os.getenv("LORA_IMAGE_PROMPT", "image-prompt")
LORA_LAYOUT = os.getenv("LORA_LAYOUT", "layout")
LORA_VLM = os.getenv("LORA_VLM", "vlm")

# LoRA checkpoint paths (set via admin UI, persisted to .env)
LORA_IMAGE_PROMPT_PATH = os.getenv("LORA_IMAGE_PROMPT_PATH", "")
LORA_LAYOUT_PATH = os.getenv("LORA_LAYOUT_PATH", "")

# LoRA enabled flags (toggled via admin UI, persisted to .env)
LORA_IMAGE_PROMPT_ENABLED = os.getenv("LORA_IMAGE_PROMPT_ENABLED", "true").lower() == "true"
LORA_LAYOUT_ENABLED = os.getenv("LORA_LAYOUT_ENABLED", "true").lower() == "true"

# ── Few-shot layout (retrieval-augmented, via A3B/MoE endpoint) ──
LAYOUT_FEWSHOT_ENABLED = os.getenv("LAYOUT_FEWSHOT_ENABLED", "false").lower() == "true"
LAYOUT_FEWSHOT_ENDPOINT = os.getenv("LAYOUT_FEWSHOT_ENDPOINT", "http://127.0.0.1:8005/v1")
LAYOUT_FEWSHOT_MODEL = os.getenv("LAYOUT_FEWSHOT_MODEL",
                                 "/models/Qwen3.5-35B-A3B-FP8/snapshots/0b2752837483aa34b3db6e83e151b150c0e00e49")
LAYOUT_FEWSHOT_K = int(os.getenv("LAYOUT_FEWSHOT_K", "4") or "4")
LAYOUT_INDEX_PATH = os.getenv("LAYOUT_INDEX_PATH",
                              str(PROJECT_ROOT / "data" / "layout_index.jsonl"))
LAYOUT_FEWSHOT_PROMPT = str(PROJECT_ROOT / "prompts" / "2_layout_prompt_fewshot.txt")
# Retrieval sampling: 0.0 = deterministic top-K. >0 samples K from a larger pool
# so different variants of the same request see different few-shot examples.
LAYOUT_FEWSHOT_RETRIEVAL_TEMP = float(os.getenv("LAYOUT_FEWSHOT_RETRIEVAL_TEMP", "0.15") or "0.15")

# ── Visual-pick layout (Plan A: structural retrieval + VLM ranks a contact sheet) ──
LAYOUT_VISUAL_PICK_ENABLED = os.getenv("LAYOUT_VISUAL_PICK_ENABLED", "false").lower() == "true"
LAYOUT_VISUAL_PICK_ENDPOINT = os.getenv("LAYOUT_VISUAL_PICK_ENDPOINT", LAYOUT_FEWSHOT_ENDPOINT)
LAYOUT_VISUAL_PICK_MODEL = os.getenv("LAYOUT_VISUAL_PICK_MODEL", LAYOUT_FEWSHOT_MODEL)
LAYOUT_VISUAL_PICK_K = int(os.getenv("LAYOUT_VISUAL_PICK_K", "4") or "4")
LAYOUT_VISUAL_PICK_PROMPT = str(PROJECT_ROOT / "prompts" / "2_layout_prompt_visual_pick.txt")
LAYOUT_VISUAL_PICK_DEBUG_DUMP = os.getenv("LAYOUT_VISUAL_PICK_DEBUG_DUMP", "").strip()
# When false, skip the VLM ranking call and use retrieval order directly.
# Saves ~5s per batch. Useful for A/B comparison of VLM-ranked vs retrieval-order.
LAYOUT_VISUAL_PICK_USE_VLM = os.getenv("LAYOUT_VISUAL_PICK_USE_VLM", "true").lower() == "true"
# Exploration quota: reserve N of the top-k picks for unrated templates so the
# user is always exposed to new options, not locked to the small set they've
# already rated. Clamped to [0, k]. Default 1 -> one exploration slot per
# batch; k-1 rated/loved templates + 1 wildcard unrated.
LAYOUT_PICK_UNRATED_QUOTA = int(os.getenv("LAYOUT_PICK_UNRATED_QUOTA", "1") or "1")
# When true, the LAST variant index in each batch is assigned a pure-LLM
# generated layout instead of a visual-pick template. Wildcard for comparison:
# N variants = (N-1) template-driven + 1 LLM-generated. No retrieval context
# in the LLM call (that's the few-shot path). Off by default.
LAYOUT_LLM_VARIANT_ENABLED = os.getenv("LAYOUT_LLM_VARIANT_ENABLED", "false").lower() == "true"

# ── Layout-first image generation ──
# When true, layout pick runs BEFORE image gen in the single-variant and
# ComfyUI per-variant paths, so downstream stages (image prompting, typography,
# VLM) can condition on the chosen template's bboxes. Default off - existing
# parallel path keeps working unchanged. Batch/Diffusers path already runs
# layout first via _precompute_visual_pick regardless of this flag.
LAYOUT_FIRST_ENABLED = os.getenv("LAYOUT_FIRST_ENABLED", "false").lower() == "true"

# When true AND LAYOUT_FIRST_ENABLED AND layout has elements, submit the
# regional ComfyUI workflow (Flux2-Klein-4B-Regional.json) with an uploaded
# text-zone mask. The mask applies a 'calm background' sub-prompt to text
# regions so FLUX leaves readable space where text will land. Default off
# so the existing non-regional workflow keeps running until validated.
COMFY_WORKFLOW_REGIONAL = os.getenv("COMFY_WORKFLOW_REGIONAL", "false").lower() == "true"

# When true, use the NVFP4-quantized klein-4b UNet in the regional workflow.
# Requires Blackwell GPU + ComfyUI with NVFP4 support.
COMFY_USE_NVFP4 = os.getenv("COMFY_USE_NVFP4", "false").lower() == "true"

# FLUX.2 Klein UNet size. Must match a model on disk and a matching workflow
# JSON in generation/ (e.g. 4b -> Flux2-Klein-4B-Regional-NVFP4.json).
# Valid values: "4b" (default, benchmarked) | "9b" (larger, slower, untested
# on the new container at time of writing).
COMFY_FLUX_SIZE = os.getenv("COMFY_FLUX_SIZE", "4b").lower()

# When true, runs the ComfyUI batch in explicit phases (all image gen first,
# then all VLM+typography+render concurrently on vLLM) rather than interleaving
# per-variant. Avoids GPU contention between ComfyUI sampling and vLLM stages
# on unified memory (GB10). Wins on batches of 2+ variants. Default off until
# validated end-to-end.
PIPELINE_PHASE_GATED = os.getenv("PIPELINE_PHASE_GATED", "false").lower() == "true"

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
# Forces vLLM to constrain LLM output to a JSON Schema via xgrammar token
# masking. Currently wired into the design stage only - see generation/schemas.py.
# Set false to disable and fall back to the sanitizer-only parser.
LLM_GUIDED_JSON_ENABLED = os.getenv("LLM_GUIDED_JSON_ENABLED", "true").lower() == "true"
LLM_REQUEST_TIMEOUT = int(os.getenv("LLM_REQUEST_TIMEOUT", "300") or "300")
COMFYUI_REQUEST_TIMEOUT = int(os.getenv("COMFYUI_REQUEST_TIMEOUT", "600") or "600")
VLM_REQUEST_TIMEOUT = int(os.getenv("VLM_REQUEST_TIMEOUT", "300") or "300")
MULTIMODAL_MAX_IMAGE_SIZE = int(os.getenv("MULTIMODAL_MAX_IMAGE_SIZE", "896") or "896")
MULTIMODAL_IMAGE_QUALITY = int(os.getenv("MULTIMODAL_IMAGE_QUALITY", "85") or "85")
