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
2. Image gen ║ Layout        — FLUX.2 Klein (ComfyUI/diffusers) in parallel with LoRA 2
    ↓
3. VLM analysis              — reviews actual background image; adjusts color, bbox, and effects per element
    ↓
4. Typography (LoRA 3)       — font family, weight, style selection from library
    ↓
5. Render (Cairo/Pango)      — composites text layer onto background
    ↓
Output PNG
```

Optional **post-render pipeline** adds a second VLM review loop after the initial render.

### Models

| Role | Model | Notes |
|---|---|---|
| Base LLM | `Qwen2.5-14B-Instruct` GGUF | Served via llama-server; strong instruction following for JSON stages |
| LoRA 1 — Design | `image-prompt` adapter | Image prompt + palette generation |
| LoRA 2 — Layout | `layout` adapter | Bbox, layout, alignment, rotation |
| LoRA 3 — Typography | `typography` adapter | Font family + weight/style selection from library; planned |
| VLM | `Qwen3.5-9B` or `Qwen3-VL` | Color, bbox, and effects decisions from background image; served separately |
| Image gen | FLUX.2 Klein 9B | `black-forest-labs/FLUX.2-klein-9B` via ComfyUI or diffusers |

### Multi-variant batch

When generating multiple variants:
- Design stage: N concurrent vLLM requests at escalating temperatures so LoRA 1 explores different visual directions from the same input
- Image gen: one image at a time (sequential), each overlapped with its own layout vLLM call in a 2-thread pool
- VLM + typography + render: N concurrent threads after all images are ready

Sequential image gen was chosen over batched forward pass to avoid OOM on 128GB unified memory — vLLM holds ~50% VRAM and a batched diffusers call multiplies peak activations by N.

## Setup

### Requirements

- Python 3.12+
- llama-server (`llama.cpp`) serving `Qwen3.5-9B` GGUF with LoRA adapters — see **Starting services** below
- FLUX.2 Klein 9B via ComfyUI or: `huggingface-cli download black-forest-labs/FLUX.2-klein-9B`
- Cairo + Pango for rendering
- `fonts/fonts.conf` must exist (points fontconfig at `fonts/font_dir`)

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
# LLM backend
LLM_BACKEND=llamacpp
LLM_BASE_MODEL=Qwen3.5-9B

# llama-server endpoint + launch params
LLAMACPP_ENDPOINT=http://127.0.0.1:8052/v1
LLAMACPP_MODEL=/path/to/Qwen3.5-9B-UD-Q4_K_XL.gguf
LLAMACPP_MMPROJ=/path/to/mmproj-F32.gguf   # required for VLM vision calls
LLAMACPP_PORT=8052
LLAMACPP_N_GPU_LAYERS=999
LLAMACPP_CTX_SIZE=128000

# LoRA adapter names
LORA_IMAGE_PROMPT=image-prompt
LORA_LAYOUT=layout

# LoRA checkpoint paths (set via admin UI)
LORA_IMAGE_PROMPT_PATH=/path/to/image-prompt-lora.gguf
LORA_LAYOUT_PATH=/path/to/layout-lora.gguf

# Image backend
IMAGE_BACKEND=comfyui
COMFYUI_URL=http://127.0.0.1:8188

# Pipeline feature flags
ENABLE_VLM=true                          # set false to skip VLM analysis stage (faster, no color/bbox correction)

# Token limits
TYPOGRAPHY_MAX_TOKENS=2000
VLM_MAX_TOKENS=4096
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
- **Thinking mode**: the LoRA chat template re-enables thinking by default — all LLM requests include `chat_template_kwargs: {"enable_thinking": false}`
- **llama.cpp LoRA routing**: LoRAs are loaded at launch with `--lora-init-without-apply`; index 0=image-prompt, 1=layout. Every request explicitly sets all adapters — active one at `scale: 1.0`, all others at `scale: 0.0`. This prevents adapter bleed-through across requests. Base model calls also send all adapters at `0.0`. Implemented in `LlamaCppBackend._lora_field()` (`utilities/backends.py`).
- **VLM requires `--mmproj`** at llama-server launch — set `LLAMACPP_MMPROJ` in `.env`
- FLUX output dimensions are rounded to multiples of 8/16 — a 1080x1080 canvas produces a 1072x1072 image; the compositor resizes the text layer to match
- **Font config**: static `fonts/fonts.conf` points fontconfig at `fonts/font_dir`. `FONTCONFIG_FILE` env var is set before Pango imports. Font library built once per process via `fc-list`, cached in memory and in `fonts/font_info_cache.txt`
- **Logging**: each job writes a `.log` (verbose, all decisions) and a `.summary.log` (stage timings, visible in admin UI) to `logs/`
LoRA qwen_qwen2.5-14b-instruct_1774941996 is layout
LoRA qwen_qwen2.5-14b-instruct_1774891391 is design