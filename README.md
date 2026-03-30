# Amegilla — AI Poster Generation

A FastAPI + HTMX web app for generating designed posters using a multi-stage AI pipeline on NVIDIA DGX Spark (Grace-Blackwell GB10).

## Architecture

### Pipeline stages

```
User input
    ↓
0. Vibe (optional)           — LLM generates copy + visual direction from a single sentence
    ↓
1. Design (LoRA 1)           — image prompt, palette, style tags
    ↓
2. Image gen ║ Layout        — FLUX.2 Klein (diffusers) in parallel with LoRA 2
    ↓
3. VLM analysis (base model) — reviews actual background image, adjusts colors + bbox
    ↓
4. Typography (base model)   — font selection from library
    ↓
5. Render (Cairo/Pango)      — composites text layer onto background
    ↓
Output PNG
```

Optional **post-render pipeline** adds a second VLM review loop after the initial render.

### Models

| Role | Model | Notes |
|---|---|---|
| Base LLM | `QuantTrio/Qwen3.5-9B-AWQ` | Served via vLLM with `awq` quantization + `float16` |
| LoRA 1 — Design | `image-prompt` adapter | Image prompt + palette generation |
| LoRA 2 — Layout | `layout` adapter | Bbox, hierarchy, layout, alignment, rotation |
| VLM analysis | base model (vision) | Color selection + bbox nudge from background image |
| Image gen | FLUX.2 Klein 9B | `black-forest-labs/FLUX.2-klein-9B` via diffusers |

### Multi-variant batch

When generating multiple variants:
- Design stage: N concurrent vLLM requests at escalating temperatures so LoRA 1 explores different visual directions from the same input
- Image gen: one image at a time (sequential), each overlapped with its own layout vLLM call in a 2-thread pool
- VLM + typography + render: N concurrent threads after all images are ready

Sequential image gen was chosen over batched forward pass to avoid OOM on 128GB unified memory — vLLM holds ~50% VRAM and a batched diffusers call multiplies peak activations by N.

## Setup

### Requirements

- Python 3.12+
- vLLM serving `QuantTrio/Qwen3.5-9B-AWQ` with LoRA adapters — see **Starting services** below
- FLUX.2 Klein 9B downloaded: `huggingface-cli download black-forest-labs/FLUX.2-klein-9B`
- Cairo + Pango for rendering
- `eugr/spark-vllm-docker` built from vLLM main (not release wheels) — required for LoRA + AWQ + MoE support

### Starting services

Use the admin UI or run directly:

```bash
python utilities/start_models.py          # starts vLLM + ComfyUI in separate terminals
python utilities/start_models.py stop     # kills ports 8051 and 8188
```

vLLM launch is fully configured from `.env` — set parameters in the admin UI and restart.

### Running the UI

```bash
cd ui
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Environment variables

All config is persisted to `.env` at the project root and editable via the admin UI (`/admin`).

```bash
# vLLM endpoint
VLLM_ENDPOINT=http://127.0.0.1:8051/v1
VLLM_BASE_MODEL=QuantTrio/Qwen3.5-9B-AWQ

# LoRA adapter names (sent in model field to vLLM)
LORA_IMAGE_PROMPT=image-prompt
LORA_LAYOUT=layout

# LoRA checkpoint paths (set via admin UI)
LORA_IMAGE_PROMPT_PATH=/path/to/design/checkpoint
LORA_LAYOUT_PATH=/path/to/layout/checkpoint

# vLLM server launch params
VLLM_QUANTIZATION=awq                    # awq (LoRA compatible) or awq_marlin (faster, no LoRA)
VLLM_DTYPE=float16                       # float16 for awq, bfloat16 for awq_marlin
VLLM_ATTENTION_BACKEND=flashinfer
VLLM_GPU_MEMORY_UTILIZATION=0.5
VLLM_MAX_MODEL_LEN=16384
VLLM_MAX_NUM_SEQS=40
VLLM_MAX_NUM_BATCHED_TOKENS=65536

# Image backend
IMAGE_BACKEND=diffusers
DIFFUSERS_MODEL_ID=black-forest-labs/FLUX.2-klein-9B

# Pipeline feature flags
ENABLE_VLM=true                          # set false to skip VLM analysis stage (faster, no color/bbox correction)
```

## User flow

1. **Vibe** (optional) — enter a single sentence; LLM generates copy + visual direction
2. **Describe** — natural language description of the poster concept, mood, and purpose
3. **Style** — select one or more visual style movements (Bauhaus, WPA, Art Deco, etc.)
4. **Size** — preset (Instagram, A3, etc.) or custom pixel dimensions
5. **Text** — headline, subheading, body, tagline, typographic style description
6. **Review** — summary + pipeline/variant options, then generate
7. **Generating** — live stage progress, partial variant display as each completes
8. **Results** — download, regenerate with same inputs

## Admin UI

Available at `/admin`:
- **Settings** — all env vars editable in-browser, persisted to `.env`
- **LoRA adapter paths** — file browser to select checkpoints
- **Model status** — start/stop vLLM and ComfyUI
- **Jobs** — per-job status and summary log
- **Log output** — recent server-side events

## Project structure

```
ui/
  main.py                        FastAPI app + job queue
  config.py                      Styles, size presets, model registry
  templates/                     Jinja2 + HTMX templates

generation/
  pipeline.py                    Main pipeline (single + batch)
  pipeline_postrender.py         Post-render VLM refinement pipeline
  background_generation.py       ComfyUI backend + factory
  background_generation_diffusers.py  Diffusers backend (FLUX.2 Klein)
  design_layout_predictor.py     LoRA 1 + LoRA 2 predictors
  poster_composition.py          Background + text layer compositor

rendering/
  render_cairopango.py           Cairo/Pango text renderer

fonts/
  font_catalogue.json            Font metadata (character, best_for)
  font_dir/                      Font files

prompts/
  0_vibe_prompt.txt              Vibe mode — copy + visual direction from one sentence
  1_design_prompt.txt            LoRA 1 — image prompt + palette
  2_layout_prompt.txt            LoRA 2 — bbox + structure
  3_fonts_prompt.txt             Typography selection
  4_vlm_analysis_prompt.txt      VLM — color + bbox nudge from background image
  5_postrender_vlm_prompt.txt    Post-render VLM review (base model)

utilities/
  config.py                      All env-var config
  llm_client.py                  vLLM HTTP client
  start_models.py                Launch/stop vLLM + ComfyUI
  logging.py                     Per-job logging
```

## Notes

- Qwen3.5-9B is **not** MoE (dense model) — LoRA + AWQ requires vLLM built from main (`eugr/spark-vllm-docker`)
- **`awq_marlin` is faster than `awq` but incompatible with LoRA** — use `awq` when serving LoRA adapters
- Thinking mode: the LoRA chat template re-enables thinking by default — all LLM requests include `chat_template_kwargs: {"enable_thinking": false}`
- Diffusers uses `DiffusionPipeline` (not `Flux2KleinPipeline` — not available in diffusers ≤0.31); `torch_dtype=bfloat16`
- FLUX output dimensions are rounded to multiples of 8/16 — a 1080x1080 canvas produces a 1072x1072 image; the compositor resizes the text layer to match
- **Font config**: `fonts.conf` is generated at runtime from the resolved `font_dir` path — no hardcoded paths. `FONTCONFIG_FILE` env var must be set before Pango is imported, which `render_cairopango.py` handles at module load time
- Layout LoRA: checkpoint-390 preferred over final checkpoint (lower loss, avoids overfitting)
- **Logging**: each job writes a `.log` (verbose, all decisions) and a `.summary.log` (stage timings, visible in admin UI) to `logs/`
