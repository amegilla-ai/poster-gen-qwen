# Amegilla — AI Poster Generation

A FastAPI + HTMX web app for generating designed posters using a multi-stage AI pipeline on NVIDIA DGX Spark (Grace-Blackwell GB10).

## Architecture

### Pipeline stages

Default flow with `LAYOUT_FIRST_ENABLED=true`:

```
User input
    ↓
0. Vibe (optional)           — LLM generates copy + visual direction from a single sentence
    ↓
1. Design (LoRA 1)           — image prompt, palette, style tags
    ↓
2. Layout                    — visual-pick by default; falls back to LLM generation (few-shot or plain) if retrieval returns nothing
    ↓
3. Image gen                 — FLUX.2 Klein (ComfyUI/diffusers); prompt conditioned on layout
    ↓                          (text-zone directive or regional mask keeps background calm where text lands)
4. VLM analysis              — reviews actual background image; adjusts color, bbox, and effects per element
    ↓
5. Typography               — font family, weight, style selection from library (plain LLM, no LoRA)
    ↓
6. Render (Cairo/Pango)      — composites text layer onto background
    ↓
Output PNG
```

With `LAYOUT_FIRST_ENABLED=false`: image gen and layout run in **parallel** (stage 2 ∥ stage 3). Faster but the image is generated without knowledge of where text will land. Kept as a fallback; layout-first is the default because it unlocks layout-aware image prompting.

Optional **post-render pipeline** adds a second VLM review loop after the initial render.

### Layout path: visual-pick (template retrieval + VLM ranking)

Default layout strategy. Instead of generating a layout from scratch via LoRA 2, the pipeline retrieves real poster templates from a 1038-row index built from the training corpus and the VLM ranks them for the contact sheet.

```
target elements (role, chars, lines, words)
      ↓
[Stage 1] pre-filter: element_count >= target, role composition covers target
      ↓
[Stage 2] capacity assignment: each target element must map to a template slot
          whose chars/lines can host it (greedy bipartite, 3-pass cascade:
          strict → +15% chars/+1 line → +30% chars/+2 lines → bbox fallback)
      ↓
[Stage 3] style-tag cascade: prefer templates sharing the most style tags
          (walks threshold down to 0 so mismatched tags don't starve retrieval)
      ↓
[Stage 4] rank by (shared_tags, fit_score, style_overlap)
      ↓
[Stage 5] archetype-diverse pick: walk ranked list, skip duplicate bbox
          archetypes until k candidates
      ↓
k candidates → contact sheet → A3B multimodal VLM ranks → variant N uses rank N
```

Each picked template passes its `bbox`, alignment, rotation, and layout type through unchanged. Target element text metrics are injected into the assigned template slot so downstream stages see the right content. Full spec in `docs/template-selection.md`.

**Why not LLM layout generation anymore?** Successive LoRA fine-tunes produced too-safe layouts and slot resizing either collided adjacent slots or shrank text below legibility. Using curated templates verbatim keeps layouts in the design space of real posters. The LLM path remains available as a fallback (set `LAYOUT_VISUAL_PICK_ENABLED=false` in `.env`) and LoRA 2 will be revisited once MoE fine-tuning is proven.

**Logs**: every `select()` call appends to `logs/template_selections.jsonl`; when the strict cascade misses, `logs/template_selection_exceptions.jsonl` captures the target shape plus per-role corpus nearest-maxima, so gaps in the template corpus surface over time.

**Ratings sidecar**: `data/template_ratings.jsonl` can mark templates `rejected` (excluded from retrieval) or `preferred` (loaded but not yet used as a ranking boost).

### Layout path: LLM generation (fallback)

Kept as a fallback when visual-pick has no candidates. Two sub-paths:

- **Few-shot** (`LAYOUT_FEWSHOT_ENABLED=true`) — `FewShotLayoutPredictor` retrieves K similar training examples from the same index and asks the base LLM to emit a new layout.
- **Plain LLM** — `LayoutPredictor` asks the model to emit a layout with no retrieval context. Uses the `layout` LoRA adapter when `LORA_LAYOUT_ENABLED=true`.

See `docs/lora-training-and-serving.md` for LoRA 2 training and serving details.

### Models

| Role | Model | Notes |
|---|---|---|
| LLM + VLM | `Qwen3.5-35B-A3B-FP8` | vLLM via `hellohal2064/vllm-qwen3.5-gb10`; handles all JSON stages and VLM vision calls |
| LoRA 1 - Design | `image-prompt` adapter | Image prompt + palette generation; trained with `~/qwen-train` |
| Layout retrieval | template index (`data/layout_index.jsonl`, 1038 rows) | Default. Structural retrieval + multimodal VLM ranking; see `docs/template-selection.md` |
| LoRA 2 - Layout | `layout` adapter | Fallback path. Bbox/layout/alignment/rotation; pending MoE-training decision |
| Image gen | FLUX.2 Klein | `black-forest-labs/FLUX.2-klein-9B` via ComfyUI or diffusers |

### Multi-variant batch

When generating multiple variants:
- Design stage: N concurrent vLLM requests at escalating temperatures so LoRA 1 explores different visual directions from the same input
- Image gen: one image at a time (sequential), each overlapped with its own layout vLLM call in a 2-thread pool
- VLM + typography + render: N concurrent threads after all images are ready

Sequential image gen was chosen over batched forward pass to avoid OOM on 128GB unified memory — vLLM holds ~50% VRAM and a batched diffusers call multiplies peak activations by N.

### Phase-gated batch runner (recommended for multi-brief runs)

For `tools/batch_briefs.py` runs spanning multiple briefs, a phase-gated runner is available behind `PIPELINE_PHASE_GATED=true` (see `docs/comfy-mem.md` for background). It reorganises the work into three discrete phases across *all* briefs:

1. **Design + visual-pick layout** — concurrent across briefs; vLLM-heavy, ComfyUI idle
2. **Image generation** — strictly sequential across all (brief, variant) pairs so ComfyUI runs uncontended
3. **VLM + typography + render** — concurrent across all variants; vLLM-heavy, ComfyUI done

**Why**: on unified-memory GB10, concurrent vLLM inference and ComfyUI sampling contend for the same GPU; interleaving them makes ComfyUI ~2× slower per image. Phase-gating keeps each tool on its hot path. On a 6-image batch we measured **412s → 325s (-21%)**, with ComfyUI per-image time returning to single-process bench speed (19s vs 37s contended). Savings scale linearly with batch size.

Existing paths are untouched. With the flag off (default), `batch_briefs` uses the original interleaved runner.

## Setup

### Requirements

- Python 3.12+
- LLM backend (one of):
  - vLLM via docker (default) — `hellohal2064/vllm-qwen3.5-gb10` serving `Qwen3.5-35B-A3B-FP8`
  - llama-server (`llama.cpp`) serving `Qwen3.5-35B-A3B` GGUF with `--mmproj` and LoRA adapters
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
LORA_IMAGE_PROMPT_ENABLED=false          # design stage uses base A3B since the 9B-LoRA path moved off this deployment
LORA_LAYOUT_ENABLED=true                 # only consulted when layout fallback is used

# Image backend
IMAGE_BACKEND=comfyui
COMFYUI_URL=http://127.0.0.1:8188

# Pipeline feature flags
ENABLE_VLM=true                          # set false to skip VLM analysis stage (faster, no color/bbox correction)
LAYOUT_FIRST_ENABLED=true                # layout before image gen (default); false runs them in parallel
LAYOUT_VISUAL_PICK_ENABLED=true          # default layout path; false falls through to LLM generation
LAYOUT_VISUAL_PICK_USE_VLM=true          # false skips the multimodal ranking call (~5s faster, uses retrieval order)
LAYOUT_FEWSHOT_ENABLED=false             # fallback sub-path: retrieves K examples for the LLM to learn from
COMFY_WORKFLOW_REGIONAL=false            # true routes image gen through the regional workflow with a text-zone mask
PIPELINE_PHASE_GATED=false               # true: batch_briefs runs design+layout / image-gen / finish as explicit phases across all briefs. Avoids GPU contention between vLLM and ComfyUI on unified memory. Recommended for multi-brief runs. See docs/comfy-mem.md.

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
  design_layout_predictor.py     Design + fallback layout LLM predictors
  visual_pick_layout_predictor.py Default layout path: retrieval + VLM ranking
  layout_visual_retrieval.py     Template selection engine (see docs/template-selection.md)
  fewshot_layout_predictor.py    Fallback layout path: retrieval + generative LLM
  layout_thumbnail.py            Renders contact sheet for visual-pick VLM
  poster_composition.py          Background + text layer compositor

rendering/
  render_cairopango.py           Cairo/Pango text renderer

fonts/
  font_catalogue.json            Font metadata (character, best_for)
  font_dir/                      Font files

prompts/
  0_vibe_prompt.txt              Vibe mode — copy + visual direction from one sentence
  1_design_prompt.txt            LoRA 1 — image prompt + palette
  2_layout_prompt.txt            LoRA 2 fallback — bbox + structure (LLM generation)
  2_layout_prompt_fewshot.txt    Fewshot fallback — layout generation with retrieved examples
  2_layout_prompt_visual_pick.txt Visual-pick — system prompt for the VLM ranking call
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