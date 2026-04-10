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
| LLM + VLM | `Qwen3.5-35B-A3B-FP8` | vLLM via `hellohal2064/vllm-qwen3.5-gb10`; handles all JSON stages and VLM vision calls |
| LoRA 1 - Design | `image-prompt` adapter | Image prompt + palette generation; trained with `~/qwen-train` |
| LoRA 2 - Layout | `layout` adapter | Bbox, layout, alignment, rotation; trained with `~/qwen-train` |
| Image gen | FLUX.2 Klein | `black-forest-labs/FLUX.2-klein-9B` via ComfyUI or diffusers |

### Multi-variant batch

When generating multiple variants:
- Design stage: N concurrent vLLM requests at escalating temperatures so LoRA 1 explores different visual directions from the same input
- Image gen: one image at a time (sequential), each overlapped with its own layout vLLM call in a 2-thread pool
- VLM + typography + render: N concurrent threads after all images are ready

Sequential image gen was chosen over batched forward pass to avoid OOM on 128GB unified memory — vLLM holds ~50% VRAM and a batched diffusers call multiplies peak activations by N.

## Setup

### Requirements

- Python 3.12+
- llama-server (`llama.cpp`) serving `Qwen3.5-35B-A3B` GGUF with `--mmproj` and LoRA adapters — see **Starting services** below
- FLUX.2 Klein 9B via ComfyUI or: `huggingface-cli download black-forest-labs/FLUX.2-klein-9B`
- Cairo + Pango for rendering
- `fonts/fonts.conf` must exist (points fontconfig at `fonts/font_dir`)

### Starting services

**vLLM (LLM + LoRA adapters)**

Uses `hellohal2064/vllm-qwen3.5-gb10` (custom GB10/SM121 build, vLLM 0.17.1):

```bash
docker rm -f vllm-server && docker compose -f models/docker-compose.vllm.yml up
```

Config is in `models/docker-compose.vllm.yml`. LoRA adapters are mounted from `~/qwen-train/outputs/` and passed via `--lora-modules`. The pipeline selects adapters per-request by sending `model: "image-prompt"` or `model: "layout"` to the OpenAI-compatible endpoint.

To disable LoRAs temporarily, set `LORA_IMAGE_PROMPT_ENABLED=false` and `LORA_LAYOUT_ENABLED=false` in `.env` and remove the `--enable-lora` / `--lora-modules` lines from the compose file before restarting.

**ComfyUI**

```bash
python utilities/start_models.py          # starts ComfyUI in a new terminal
python utilities/start_models.py stop     # kills ports 8004, 8051, and 8188
```

### Running the UI

```bash
cd ui
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Environment variables

All config is persisted to `.env` at the project root and editable via the admin UI (`/admin`).

```bash
# LLM backend
LLM_BACKEND=vllm
LLM_BASE_MODEL=/models/Qwen3.5-35B-A3B-FP8/snapshots/<snapshot-id>

# vLLM endpoint (served via models/docker-compose.vllm.yml on port 8004)
VLLM_ENDPOINT=http://127.0.0.1:8004/v1

# LoRA adapter names (must match --lora-modules names in docker-compose.vllm.yml)
LORA_IMAGE_PROMPT=image-prompt
LORA_LAYOUT=layout

# LoRA adapter paths on host (mounted into container, trained with ~/qwen-train)
LORA_IMAGE_PROMPT_PATH=/home/haidij/qwen-train/outputs/lora1_design
LORA_LAYOUT_PATH=/home/haidij/qwen-train/outputs/lora2_layout
LORA_IMAGE_PROMPT_ENABLED=true
LORA_LAYOUT_ENABLED=true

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
- **LoRA adapter prep**: before loading adapters into vLLM, two post-training steps are required: (1) remap safetensors keys to strip the `model.language_model` VL nesting prefix (see `docs/lora-training-and-serving.md` Problem 3); (2) remove Unsloth-injected fields from `adapter_config.json` (`target_parameters`, `auto_mapping`) — these cause vLLM to load the adapter silently without applying the weights (see Problem 4). Commands are in `claude_commands.md`.
- **Thinking mode**: the LoRA chat template re-enables thinking by default — all LLM requests include `chat_template_kwargs: {"enable_thinking": false}`
- **llama.cpp LoRA routing**: LoRAs are loaded at launch with `--lora-init-without-apply`; index 0=image-prompt, 1=layout. Every request explicitly sets all adapters — active one at `scale: 1.0`, all others at `scale: 0.0`. This prevents adapter bleed-through across requests. Base model calls also send all adapters at `0.0`. Implemented in `LlamaCppBackend._lora_field()` (`utilities/backends.py`).
- **VLM uses the same llama-server instance** as the LLM stages — `--mmproj` is set at launch (`LLAMACPP_MMPROJ`); text-only requests simply don't include an image
- FLUX output dimensions are rounded to multiples of 8/16 — a 1080x1080 canvas produces a 1072x1072 image; the compositor resizes the text layer to match
- **Font config**: static `fonts/fonts.conf` points fontconfig at `fonts/font_dir`. `FONTCONFIG_FILE` env var is set before Pango imports. Font library built once per process via `fc-list`, cached in memory and in `fonts/font_info_cache.txt`
- **Logging**: each job writes a `.log` (verbose, all decisions) and a `.summary.log` (stage timings, visible in admin UI) to `logs/`