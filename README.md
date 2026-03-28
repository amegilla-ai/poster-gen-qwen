# Amegilla — AI Poster Generation

A FastAPI + HTMX web app for generating designed posters using a multi-stage AI pipeline on NVIDIA DGX Spark (Grace-Blackwell GB10).

## Architecture

### Pipeline stages

```
User input
    ↓
1. Design (LoRA 1)          — image prompt, palette, style tags
    ↓
2. Image gen ║ Layout        — FLUX.2 Klein (diffusers or ComfyUI) in parallel with LoRA 2
    ↓
3. VLM analysis (base model) — reviews actual background image, adjusts colors + bbox
    ↓
4. Typography (base model)  — font selection from library
    ↓
5. Render (Cairo/Pango)     — composites text layer onto background
    ↓
Output PNG
```

Optional **post-render pipeline** adds a second VLM review loop after the initial render.

### Models

| Role | Model | Notes |
|---|---|---|
| Base LLM | Qwen3.5-9B | Served via vLLM |
| LoRA 1 — Design | `image-prompt` adapter | Image prompt + palette generation |
| LoRA 2 — Layout | `layout` adapter | Bbox, hierarchy, layout, alignment, rotation |
| VLM analysis | base model (vision) | Color selection + bbox nudge from background image |
| Image gen | FLUX.2 Klein 9B | via diffusers (default) or ComfyUI |

### Multi-variant batch

When generating multiple variants:
- Design stage: N concurrent vLLM requests at escalating temperatures so LoRA 1 explores different visual directions from the same input
- Image gen: single batched diffusers forward pass for all N prompts
- Layout: N concurrent vLLM requests
- VLM + typography + render: N concurrent threads, vLLM batches the LLM calls

Set `PARALLEL_IMAGE_LAYOUT=true` to run image gen and layout concurrently (experimental).

## Setup

### Requirements

- Python 3.12+
- vLLM serving Qwen3.5-9B with LoRA adapters loaded
- FLUX.2 Klein 9B downloaded from HuggingFace (`black-forest-labs/FLUX.2-klein-9B`)
- Cairo + Pango for rendering

### Environment variables

```bash
# vLLM
VLLM_ENDPOINT=http://127.0.0.1:8051/v1
VLLM_BASE_MODEL=Qwen/Qwen3.5-9B
LORA_IMAGE_PROMPT=image-prompt
LORA_LAYOUT=layout

# Image backend
IMAGE_BACKEND=diffusers          # "diffusers" | "comfyui"
DIFFUSERS_MODEL_ID=black-forest-labs/FLUX.2-klein-9B
COMFYUI_URL=http://127.0.0.1:8188

# Performance
PARALLEL_IMAGE_LAYOUT=false      # true to overlap image gen + layout (experimental)
```

### Running

```bash
cd ui
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## User flow

1. **Describe** — natural language description of the poster concept, mood, and purpose
2. **Style** — select one or more visual style movements (Bauhaus, WPA, Art Deco, etc.) with optional free-text direction
3. **Size** — preset (Instagram, A3, etc.) or custom pixel dimensions
4. **Text** — headline, subheading, body, tagline, typographic style description
5. **Review** — summary + pipeline/variant options, then generate
6. **Generating** — live stage progress, partial variant display as each completes
7. **Results** — download, regenerate with same inputs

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
  1_design_prompt.txt            LoRA 1 — image prompt + palette
  2_layout_prompt.txt            LoRA 2 — bbox + structure
  3_fonts_prompt.txt             Typography selection
  4_vlm_analysis_prompt.txt      VLM — color + bbox nudge from background image
  5_postrender_vlm_prompt.txt    Post-render VLM review (base model)

utilities/
  config.py                      All env-var config
  llm_client.py                  vLLM HTTP client
  logging.py                     Per-job logging
```
