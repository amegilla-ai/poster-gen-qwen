# Amegilla v2 — Changelog & Setup

## 2026-04-18 — DGX Spark ComfyUI container + phase-gated batch runner

- **New ComfyUI container** (`~/DGX-Spark-ComfyUI/`, `comfyui-spark` on port 8188). CUDA 13.1, PyTorch cu130, SageAttention compiled for sm_121, comfy_kitchen NVFP4 wheel. Replaces the older `comfyui-blackwell-docker` setup that hit a model-residency bug on varying prompts.
- **ComfyUI memory patch** for GB10 unified memory: `comfy/model_management.py::get_free_memory()` swapped from `cudaMemGetInfo` to `psutil.virtual_memory().available`. CUDA under-reports free memory on unified memory when a co-tenant (vLLM) is resident, causing ComfyUI to partial-offload the text encoder unnecessarily. Dockerfile patch documented in `docs/comfy-mem.md`. Before: ~100s per image with visible eviction churn. After: ~19s at 1080x1350.
- **Phase-gated batch runner** in `tools/batch_briefs.py`, gated behind `PIPELINE_PHASE_GATED=true`. Reorganises multi-brief batches into three phases (design+layout → image gen → finish) so ComfyUI sampling never overlaps with vLLM inference on the shared GPU. Measured 21% faster on a 6-image batch (412s → 325s). Existing interleaved runner remains the default. See `docs/comfy-mem.md` and `docs/pipeline.md` for details.
- New `Pipeline` methods: `phase_design_and_layout`, `phase_image_gen`, `phase_finish`. Additive only; `Pipeline.generate_batch` is unchanged.

## What changed from v1

### 1. Single vLLM server replaces 3 llama.cpp servers
- v1 ran separate llama-server instances: Qwen2.5-14B (JSON, port 8050), Mixtral-8x7B (chat, port 8052), Qwen3-VL (vision, port 8051)
- v2 runs one vLLM instance serving Qwen3.5-9B (AWQ) on port 8051
- All LLM calls go to the same endpoint; the `model` field in the API payload selects which LoRA adapter handles the request
- LoRA adapters: `image-prompt` for design stage, `layout` for layout stage, base model for typography + VLM

### 2. Stripped llama.cpp-specific sampling params
- Removed: `dynatemp_range`, `dynatemp_exponent`, `dry_*`, `xtc_*`, `typ_p`, `samplers` list, `repeat_last_n`, `timings_per_token`, `return_progress`
- Kept (vLLM-compatible): `temperature`, `top_p`, `top_k`, `max_tokens`, `presence_penalty`, `repetition_penalty`
- Defaults follow Qwen3.5 model card recommendations (non-thinking/instruct mode)

### 3. Multi-variant poster generation
- New `generate_batch(num_variants)` method runs N divergent design stages in parallel
- Divergence via variant instructions (bolder, softer, experimental, minimal) + temperature variation
- Each variant then completes the full pipeline (layout → image+typography ∥ → VLM → render → compose) in parallel
- UI: variant count selector on review page, grid display on results page

### 4. Parallel pipeline stages
- Image generation and typography now run in parallel via ThreadPoolExecutor (they're independent after layout)
- Saves ~10-30s per poster depending on image gen time

### 5. Connection reuse
- Single `requests.Session` in LLMClient, reused across all calls (TCP connection pooling)
- v1 created a new connection per request

### 6. Bug fixes from v1
- Fixed palette iteration: `for v in palette.items()` → `for _key, v in palette.items()`
- VLM stage uses `self.client.generate_with_image()` instead of raw OpenAI client (was bypassing LLMClient)
- Removed redundant `BackgroundGenerator` creation in `_stage_image_generation` (reuses `self.bg_generator`)

### 7. Caching
- Lazy cached: font library, font catalogue, font info string, prompt files
- LLM text response caching preserved (via utilities/cache.py)
- No VLM/image caching (ComfyUI random seed = different image each run, so cache always misses)

### 8. Removed dead code
- `local_transformer_backend.py` — local LLM backend, not needed with vLLM
- `validation.py`, `init_dirs.py`, `logging_config.py` — never imported by anything
- `render_svg.py` — `_stage_svg_rendering` was never called
- `transformer_image_gen.py`, `background_generation_transformer.py`, `test_transformer.py` — transformer image backend not used
- `pipeline_optimised.py` — merged into the new pipeline.py

### 9. Files
New/rewritten:
- `utilities/config.py` — single endpoint, LoRA names, clean params
- `utilities/llm_client.py` — replaces `llm_client_multi.py`, no ModelType enum
- `utilities/start_models.py` — vLLM via spark-vllm-docker + ComfyUI
- `generation/pipeline.py` — merged optimised + batch generation
- `generation/pipeline_postrender.py` — uses LLMClient for VLM
- `generation/design_layout_predictor.py` — accepts model param
- `ui/main.py` — num_variants support
- `ui/config.py` — single vLLM model entry
- `ui/templates/step_review.html` — variant selector
- `ui/templates/results.html` — variant grid

Copied unchanged from v1:
- `generation/background_generation.py`, `local_image_gen.py`, `poster_composition.py`, `Flux2-Klein-9B.json`
- `rendering/render_cairopango.py`
- `utilities/cache.py`, `logging.py`
- `fonts/`, `prompts/`, `ui/static/`, most `ui/templates/`

---

## How to test

### Prerequisites
- vLLM installed (nightly required for Qwen3.5)
- ComfyUI running with Flux2-Klein-9B workflow
- Python 3.10+, FastAPI, uvicorn, Pillow, requests

### Step 1: Start services

```bash
cd posters-llm-v2
python utilities/start_models.py
```

Or manually:
```bash
# Terminal 1 — vLLM
~/vllm/spark-vllm-docker/launch-cluster.sh --solo exec vllm serve Qwen/Qwen3.5-9B \
  --quantization awq_marlin \
  --gpu-memory-utilization 0.85 \
  --max-model-len 7168 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 98304 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --enable-lora \
  --trust-remote-code \
  --dtype bfloat16 \
  --attention-backend flashinfer \
  --uvicorn-log-level info \
  --port 8051

# Terminal 2 — ComfyUI (as before)
```

### Step 2: Testing without LoRAs

The LoRA adapters (`image-prompt` and `layout`) don't exist yet. To test with the base model only, set these env vars:

```bash
export LORA_IMAGE_PROMPT="Qwen/Qwen3.5-9B"
export LORA_LAYOUT="Qwen/Qwen3.5-9B"
```

This makes the design and layout stages use the base model instead of LoRA adapters. Everything else works the same — you just won't get the fine-tuned behaviour until the LoRAs are trained.

Alternatively, edit `utilities/config.py` and change the defaults:
```python
LORA_IMAGE_PROMPT = os.getenv("LORA_IMAGE_PROMPT", "Qwen/Qwen3.5-9B")  # was "image-prompt"
LORA_LAYOUT = os.getenv("LORA_LAYOUT", "Qwen/Qwen3.5-9B")              # was "layout"
```

### Step 3: Launch UI

```bash
cd posters-llm-v2/ui
uvicorn main:app --reload
```

Visit http://localhost:8000

### Step 4: Test single poster
- Go through the wizard, select 1 variant, hit Generate
- Should work identically to v1 but faster (parallel stages, connection reuse)

### Step 5: Test multi-variant
- Select 3 variants on the review page
- All 3 design stages run in parallel with divergent creative directions
- Results page shows a grid of all variants

### What to watch for
- vLLM may need `--reasoning-parser qwen3` flag if Qwen3.5 outputs `<think>` tags — the config has `thinking: disabled` but the model may still try. If you see `<think>` in outputs, add the flag.
- If using AWQ quantized model, make sure the HuggingFace repo is actually AWQ (e.g. a community quant). The base `Qwen/Qwen3.5-9B` is not quantized — update `VLLM_BASE_MODEL` to point to your AWQ variant.
- ComfyUI workflow `Flux2-Klein-9B.json` is unchanged from v1.

### Switching to 4B
```bash
export VLLM_BASE_MODEL="Qwen/Qwen3.5-4B"  # or your AWQ variant
export LORA_IMAGE_PROMPT="Qwen/Qwen3.5-4B"
export LORA_LAYOUT="Qwen/Qwen3.5-4B"
```

Restart vLLM with the new model name. Everything else is the same.
