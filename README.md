# Amegilla - AI Poster Generation

A FastAPI + HTMX app that generates designed posters on an NVIDIA DGX Spark (Grace-Blackwell GB10). The pipeline combines a single vLLM server for LLM + VLM work with a patched ComfyUI container for image generation. Posters are composed end-to-end from a brief: background image, layout-aware text placement, typography, and render.

## Quick status (2026-04-22)

- Runs on DGX Spark GB10 with 128 GB unified memory. Production baseline.
- **Image gen**: FLUX.2 Klein 9B (NVFP4) via the patched `comfyui-spark` container, regional workflow with text-zone mask. 4B NVFP4 and BF16 variants are also wired - pipeline picks the workflow from `COMFY_FLUX_SIZE` / `COMFY_USE_NVFP4` / `COMFY_WORKFLOW_REGIONAL` env flags.
- **LLM + VLM**: Gemma-4-26B-A4B-it NVFP4 served by vLLM on port 8005. Handles design, layout ranking, VLM background analysis, and typography. Qwen3.5-35B-A3B-FP8 and Qwen3.6-35B-A3B-FP8 compose files are also wired as admin-UI A/B options.
- **Layout**: template retrieval + multimodal VLM ranking (visual-pick). LoRA-based layout generation is **paused** (`LORA_*_ENABLED=false`) pending MoE fine-tuning; infrastructure and adapter paths remain in place for pickup.
- **Batch runner**: `tools/batch_briefs.py` with phase-gated orchestration, meant as a production path for multi-brief runs. UI wiring is planned, not yet done.

## Sample run

Six posters from a single batch on 2026-04-18 — three briefs, two variants each, phase-gated runner, 1080x1350, total wall time 325s (54s per finished poster including all LLM + image-gen + VLM + typography + render stages).

| Brief | Variant 0 | Variant 1 |
|---|---|---|
| `15_same_canvas_d.json` (block-print nautical, "THE TIDE TURNS") | ![d-v0](docs/assets/sample_run/test-same-canvas-d-001_v0.jpg) | ![d-v1](docs/assets/sample_run/test-same-canvas-d-001_v1.jpg) |
| `16_same_canvas_e.json` (southwestern, "DESERT NIGHTS") | ![e-v0](docs/assets/sample_run/test-same-canvas-e-001_v0.jpg) | ![e-v1](docs/assets/sample_run/test-same-canvas-e-001_v1.jpg) |
| `17_same_canvas_f.json` (photographic naturalist, "KELP") | ![f-v0](docs/assets/sample_run/test-same-canvas-f-001_v0.jpg) | ![f-v1](docs/assets/sample_run/test-same-canvas-f-001_v1.jpg) |

## Pipeline stages

Default flow, `LAYOUT_FIRST_ENABLED=true`:

```
One of four input paths:
  A. Wizard         - describe, style, size, text  (UI)
  B. Vibe           - one sentence -> LLM drafts copy + direction, then wizard (UI)
  C. Upload JSON    - paste/upload a full brief, skip wizard (UI /upload-json)
  D. Batch JSON     - upload or CLI with many briefs (UI /upload-batch-json or tools.batch_briefs)
    |
    v
  Brief JSON: canvas, style, background_description, elements
    |
 1. Design            - image prompt, palette, style tags (base LLM)
    |
 2. Layout            - visual-pick: retrieve templates + VLM rank
    |
 3. Image gen         - FLUX.2 Klein (size from COMFY_FLUX_SIZE, 9B default)
                        via ComfyUI; prompt conditioned on the chosen layout.
                        Regional workflow applies a text-zone mask so the
                        background stays calm where text will land.
    |
 4. VLM analysis      - review of the actual background image; adjust
                        colour and effects per element (bbox tweaks pass
                        through only if <=150 canvas units; larger moves
                        revert to the template bbox)
    |
 5. Typography        - font family, weight, style (base LLM)
    |
 6. Render (Cairo)    - compose text layer onto background
    |
Output PNG + sidecar JSON (can be downloaded as editable SVG)
```

With `LAYOUT_FIRST_ENABLED=false`, image gen and layout run in parallel. Faster but the image is generated without knowledge of text placement. Kept as a fallback.

### Layout path: visual-pick (default)

Instead of generating a layout from scratch, the pipeline retrieves real poster templates from `data/layout_index.jsonl` (1038 rows built from the training corpus) and the VLM ranks a contact sheet for visual fit.

```
target elements (role, chars, lines, words)
      |
[1] pre-filter       element_count >= target, role composition covers target
[2] capacity         each target element maps to a template slot that can host
                     its chars/lines (greedy bipartite, 3-pass strict->relaxed->bbox-fallback)
[3] style cascade    prefer templates sharing the most style tags, walking
                     threshold down to 0 so mismatch doesn't starve retrieval
[4] rank             by (rating_score, shared_tags, fit_score, style_overlap)
[5] archetype-diverse pick   walk ranked list, skip duplicate bbox archetypes
                             until k candidates
      |
k candidates -> contact sheet -> A3B multimodal VLM ranks -> variant N uses rank N
```

Each picked template keeps its `bbox`, alignment, rotation, and layout type. Target element text metrics are injected into the assigned slot so downstream stages see the right content. Full spec: `docs/template-selection.md`.

**Ratings sidecar** (`data/template_ratings.jsonl`): templates can be marked `loved`, `preferred`, or `rejected`. Rating is the primary sort key at rank time (`loved > preferred > unrated > rejected`), with structural fit as the tiebreaker. Rejected templates still fall through as a last resort if nothing better matches. Written by the Results-page rating workflow in the UI.

**Why not LLM layout generation right now?** Successive LoRA fine-tunes produced safe layouts, and slot resizing either collided adjacent slots or shrank text below legibility. Curated templates keep layouts in the design space of real posters. The LLM paths remain wired as fallbacks (`LAYOUT_VISUAL_PICK_ENABLED=false` for pure-LLM, `LAYOUT_FEWSHOT_ENABLED=true` for retrieval-augmented LLM). LoRA 2 will be revisited once MoE fine-tuning is working.

### How styles are decided

A poster has two sources of style tags: what the user picks, and what the design LLM generates.

**User-picked styles.** The UI (`/style` page) shows a curated gallery of ~31 movements (Bauhaus, Swiss, Constructivism, Art Deco, Vaporwave, Cyberpunk, Risograph, Botanical, ...). Each is defined in `ui/config.py::STYLES` with a short description, a `visual_prompt` (how the image should feel), and a `typography_prompt` (how the text should feel). Users can select one or more. These land in the brief as `style.poster_style`.

**Design-stage tags.** The design LLM returns its own `style_tags` in the design JSON (see `prompts/1_design_prompt.txt` for the controlled vocabulary it picks from). The pipeline merges user tags with design tags before retrieval, with user tags taking priority when present.

**Normalisation.** All tags run through `normalize_tag()` (`generation/layout_visual_retrieval.py`): lowercased, spaces and hyphens collapsed to underscores, a `_style` suffix stripped, and a small alias table applied. So `"Art Deco"`, `"art-deco"`, and `"art_deco_style"` all normalise to `art_deco`.

**Where tags drive the pipeline.**

- **Retrieval (visual-pick stage 3)**: templates ranked by shared-tag overlap with the brief's normalised tags. Cascade walks the overlap threshold down to 0 so unusual combinations still return candidates.
- **Design prompt**: user-selected styles' `visual_prompt` strings are concatenated into the design LLM's system prompt so the generated image prompt matches the requested movement.
- **Typography**: `typography_prompt` strings feed the typography LLM for font choice and hierarchy.
- **VLM ranking**: the contact-sheet ranking call sees the style tags too, so the ranker can reward templates whose visual character fits the movement.

Bottom line: **tag normalisation means capitalisation and punctuation don't matter**, but the exact tag vocabulary does - a brief asking for "Constructivism" will retrieve different templates than one asking for "Constructivist". When authoring briefs outside the UI, the safest set of tags is the `STYLES[*].name` list in `ui/config.py`.

### Layout path: LLM generation (fallback)

Kept for when visual-pick has no candidates. Two sub-paths:

- **Few-shot** (`LAYOUT_FEWSHOT_ENABLED=true`): `FewShotLayoutPredictor` retrieves K similar training examples and asks the base LLM to emit a new layout.
- **Plain LLM**: asks the model to emit a layout with no retrieval context. Routes to the `layout` LoRA adapter when `LORA_LAYOUT_ENABLED=true` and a `LORA_LAYOUT_PATH` is loaded; otherwise hits the base model.

See `docs/lora-training-and-serving.md` for the LoRA training story (not currently active).

### Image gen: regional workflow

When `COMFY_WORKFLOW_REGIONAL=true` and a layout has element bboxes, the pipeline builds a greyscale mask of the text-zone rectangles and submits a regional workflow. The workflow filename is resolved at runtime as `Flux2-Klein-<size>-Regional-NVFP4.json` (or `...-Regional.json` when `COMFY_USE_NVFP4=false`). The mask applies a "calm background" sub-prompt to the masked regions so the generator leaves readable space where text will land. The non-regional workflow (`Flux2-Klein-<size>.json`) is still there for comparison.

NVFP4 is the current production path on GB10 (`COMFY_USE_NVFP4=true`, backed by `comfy_kitchen` in the `comfyui-spark` container). Both 4B and 9B NVFP4 workflows are on disk; flip `COMFY_FLUX_SIZE` between `4b` and `9b` to switch.

### Models

| Role | Model | Notes |
|---|---|---|
| LLM + VLM (current) | Gemma-4-26B-A4B-it NVFP4 | Active baseline via `.env`. vLLM on port 8005. Serves design, layout ranking, VLM background analysis, and typography. |
| LLM + VLM (A/B) | Qwen3.5-35B-A3B-FP8, Qwen3.6-35B-A3B-FP8 | Admin-UI start buttons swap compose files. Same port, one at a time. |
| LLM + VLM (legacy) | Qwen3.5-27B-FP8 + layout LoRA | Port 8004. Kept for LoRA pickup work. |
| Image gen (current) | FLUX.2 Klein 9B NVFP4 | Default with current env (`COMFY_FLUX_SIZE=9b`, `COMFY_USE_NVFP4=true`). Regional workflow + text-zone mask. |
| Image gen (alt) | FLUX.2 Klein 4B NVFP4 | Flip `COMFY_FLUX_SIZE=4b`. Faster, smaller model. |
| Image gen (alt) | FLUX.2 Klein 4B BF16 | `COMFY_USE_NVFP4=false` + `4b`. |

LoRAs are **paused** - `LORA_IMAGE_PROMPT_ENABLED=false` and `LORA_LAYOUT_ENABLED=false` in `.env` route design and layout to the base model. Adapter checkpoints (`models/lora_adapter_{design,layout}/`) and the 27B+LoRA compose file remain for pickup work.

### Multi-variant batch

A single brief with N variants:

- Design: N concurrent vLLM requests at escalating temperatures so the base model explores different visual directions
- Image gen: one image at a time via a process-wide semaphore (`_COMFYUI_GLOBAL_LOCK`) - ComfyUI handles one job at a time
- VLM + typography + render: N concurrent threads once each image is ready

Batched diffusers was considered and rejected - on 128 GB unified memory with vLLM holding its 0.3 share, a batched forward pass multiplies peak activations by N and risks OOM.

### Phase-gated batch runner (recommended for multi-brief runs)

`tools/batch_briefs.py` with `PIPELINE_PHASE_GATED=true` runs multi-brief batches in three explicit phases across **all** briefs, avoiding the GPU contention that bites when vLLM inference overlaps with ComfyUI sampling on the same SMs:

```
phase 1  design + visual-pick       all briefs x all variants concurrent  (vLLM-heavy, ComfyUI idle)
phase 2  image generation           all (brief, variant) pairs sequential (ComfyUI hot, vLLM idle)
phase 3  VLM + typography + render  all variants concurrent               (vLLM-heavy, ComfyUI done)
```

Measured on a 6-image batch: **412 s interleaved -> 325 s phased (-21 %)**. ComfyUI per-image drops back to bench speed (~19 s instead of ~37 s contended). Savings scale linearly with batch size. See `docs/comfy-mem.md` for the full analysis.

Existing paths are untouched; the flag just dispatches to a different batch-level runner.

## Setup

### Requirements

- Python 3.12+
- Docker with NVIDIA Container Toolkit
- `~/DGX-Spark-ComfyUI/` cloned and built. See `docs/comfy-mem.md` and `tools/patch_comfy_container.sh` for the GB10 memory patch that must be applied to the container (idempotent script).
- vLLM image `vllm-qwen3.5-gb10-patched` (custom GB10 / sm_121 build). Compose file in `models/docker-compose.vllm-a3b.yml`.
- FLUX.2 Klein weights on disk at the host paths ComfyUI mounts (`~/ComfyUI/models/`).
- Cairo + Pango for text rendering.
- `fonts/fonts.conf` present (points fontconfig at `fonts/font_dir`).

### Starting services

The admin UI start/stop buttons call `utilities/start_models.py` which shells out to `docker compose`. You can also drive the services directly:

```bash
# vLLM (Qwen3.5-35B-A3B-FP8 on :8005)
docker compose -f models/docker-compose.vllm-a3b.yml up -d

# ComfyUI (comfyui-spark on :8188)
cd ~/DGX-Spark-ComfyUI && docker compose up -d

# Both down
docker compose -f models/docker-compose.vllm-a3b.yml down
cd ~/DGX-Spark-ComfyUI && docker compose down
```

**Auto-start is disabled.** Both compose files use `restart: "no"` so containers do not come up on reboot or on Docker daemon restart. Start them manually when you want to work.

**Apply the ComfyUI memory patch on first run of a fresh container**:

```bash
tools/patch_comfy_container.sh           # defaults to 'comfyui-spark'
docker restart comfyui-spark
```

The script is idempotent and exits 0 if already patched. The underlying fix is baked into `~/DGX-Spark-ComfyUI/Dockerfile`; run the script only if you are on an older image.

### Running the UI

```bash
cd ui
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Running a batch

```bash
# Export the flag once per shell
export PIPELINE_PHASE_GATED=true

python -m tools.batch_briefs test_posters/*.json --variants 2 --workers 3
```

Each run creates `runs/<YYYY-MM-DD_HHMM>/` containing `logs/`, `posters/`, `manifest.jsonl`, and `summary.md` (per-stage timing rollup).

### Brief JSON format

A brief is a single JSON object that carries the same data the UI wizard collects step-by-step. Used by:

- `tools/batch_briefs.py` for command-line batches
- the UI's `/upload-json` route to skip the wizard

Both paths build the same internal object and hand it to the same `Pipeline` constructor, so a brief that works in batch works in upload-json and vice versa.

Example (what the UI produces, and what a hand-authored brief should match):

```json
{
  "poster_id": "test-tide-turns-001",
  "canvas": {"width": 1080, "height": 1350, "orientation": "portrait"},
  "style": {
    "poster_style": ["Block Print", "Nautical"],
    "design_context": "Base Style: <from selected movement's visual_prompt>\nTypography Requirements: <typography_prompt> <text_style>\nCustom User Notes: <free-text direction>"
  },
  "background_description": "Textured linocut print of crashing ocean waves under a grey sky, hand-carved relief lines, off-white and deep navy, raw paper grain",
  "elements": [
    {"order": 0, "role": "headline",   "text": "THE TIDE TURNS"},
    {"order": 1, "role": "subheading", "text": "A documentary film"},
    {"order": 2, "role": "body",       "text": "Premieres at the Harbor Theatre, Friday October 4 at 8pm"},
    {"order": 3, "role": "tagline",    "text": "Tickets $12 at the door"}
  ]
}
```

#### Fields

| Field | Required | Source in UI | Notes |
|---|---|---|---|
| `poster_id` | optional | generated uuid | Deterministic id for outputs. `batch_briefs` fills in `<filename-stem>_<uuid8>` if missing. |
| `canvas.width` / `canvas.height` | yes | Size step (preset or custom) | Pixels. FLUX rounds to multiples of 8/16; the compositor resizes the text layer to match. |
| `canvas.orientation` | yes | derived from dimensions | `portrait` / `landscape` / `square`. Informational. |
| `style.poster_style` | yes | Style step (checkbox gallery) | List of style-movement names, e.g. `["Bauhaus", "Minimalist"]`. Normalised to snake_case internally. Drives retrieval and the design prompt. |
| `style.design_context` | optional | built from the chosen movement's `visual_prompt` + `typography_prompt` + user text-style note + free-text | Concatenated into the design prompt. If you hand-author, a plain free-text paragraph about mood / palette / composition is fine. |
| `background_description` | yes | Describe step | Natural-language description of the background image you want (no text in it - text lands later). 30-60 words is a good range. |
| `elements[].order` | yes | position in list | 0-indexed, unique per element. |
| `elements[].role` | yes | Text step (role-labelled fields) | One of `headline`, `subheading`, `body`, `tagline`. |
| `elements[].text` | yes | Text step | The actual copy. |
| `elements[].word_count` | optional | auto-computed from `text` | Used by retrieval's capacity fit. |
| `elements[].chars_count` | optional | auto-computed from `text` | Retrieval's primary capacity signal. |
| `elements[].lines` | optional | auto-computed from newlines in `text` | Used in capacity relaxation passes. |

The UI auto-fills `word_count` / `chars_count` / `lines` from the element text. Hand-authored briefs can omit them; the pipeline treats missing counts as 0 / 1 defaults.

Any single role can be omitted but mismatch between `elements` and the template corpus makes retrieval harder. Canonical order: `headline`, `subheading`, `body`, `tagline`.

#### Tips

- `background_description` should describe the background you want _without_ text in it. Text is placed in later stages. Phrases like "negative space at the top third for type" in `design_context` steer the design prompt to leave room.
- More than one style tag is fine and often better; the retrieval cascade walks the overlap threshold down to 0 so extra tags don't starve candidates.
- When authoring a brief outside the UI, the safest set of `poster_style` values is the `STYLES[*].name` list in `ui/config.py`.
- `test_posters/*.json` has worked examples across different canvases, roles, and styles.

### Environment variables

All config is persisted to `.env` at the project root and editable via the admin UI (`/admin`).

```bash
# LLM backend
LLM_BACKEND=vllm
VLLM_ENDPOINT=http://127.0.0.1:8005/v1

# Image backend
IMAGE_BACKEND=comfyui
COMFYUI_URL=http://127.0.0.1:8188

# LoRA flags (both off; LoRAs retired pending MoE training)
LORA_IMAGE_PROMPT_ENABLED=false
LORA_LAYOUT_ENABLED=false

# Pipeline feature flags
ENABLE_VLM=true                  # run VLM background analysis stage
LAYOUT_FIRST_ENABLED=true        # resolve layout before image gen
LAYOUT_VISUAL_PICK_ENABLED=true  # default layout path (retrieval + VLM rank)
LAYOUT_VISUAL_PICK_USE_VLM=true  # false skips the VLM ranking call
LAYOUT_FEWSHOT_ENABLED=false     # fallback sub-path
COMFY_WORKFLOW_REGIONAL=true     # route image gen through regional workflow + text-zone mask
COMFY_USE_NVFP4=true             # use NVFP4-quantised klein UNet (size from COMFY_FLUX_SIZE)
COMFY_FLUX_SIZE=4b               # "4b" (default, benchmarked) or "9b" (untested on current container)
PIPELINE_PHASE_GATED=false       # true: use phased batch_briefs runner (recommended for multi-brief)

# Token limits
TYPOGRAPHY_MAX_TOKENS=2000
VLM_MAX_TOKENS=4096
```

## User flow (web UI at `http://localhost:8000`)

1. **Vibe** (optional) - enter one sentence; LLM generates copy + visual direction
2. **Describe** - natural-language brief for concept, mood, purpose
3. **Style** - pick one or more style movements (Bauhaus, WPA, Art Deco, etc.)
4. **Size** - preset (Instagram, A3, etc.) or custom pixel dimensions
5. **Text** - headline, subheading, body, tagline, typographic-style description
6. **Review** - summary + pipeline / variant options
7. **Generating** - live per-stage progress; partial variants appear as each completes
8. **Results** - download PNG or editable SVG; **rate the generated poster** to inform future template prioritisation; regenerate with same inputs

Poster ratings from the Results page feed `data/template_ratings.jsonl`. At retrieval time, templates are sorted by rating priority (`loved` > `preferred` > unrated > `rejected`) as the primary ranking signal, then by structural fit. Rejected templates are not removed - they can still surface when nothing better matches the target shape.

## Admin UI

Available at `/admin`:
- **Settings** - every env var editable in-browser, persisted to `.env`
- **Model status** - start/stop vLLM and ComfyUI containers via `utilities/start_models.py`
- **Jobs** - per-job status + summary log
- **Log output** - recent server events

## Outputs on disk

A batch run under `runs/<stamp>/`:

```
runs/2026-04-18_1131/
  manifest.jsonl        one line per brief, status + result paths
  summary.md            stage timing rollup, per-brief elapsed
  logs/
    <poster_id>.log         verbose per-job log (all stage decisions)
    <poster_id>.summary.log stage timings (also shown in admin UI)
  posters/
    <poster_id>_v0.png      final composited poster
    <poster_id>_v0.json     sidecar (canvas, elements, template_id, bg path)
    <poster_id>_v0_bg.png   the raw background image before text overlay
```

The sidecar JSON is what `tools/render_svg.py` (and the UI Download SVG button) reads to produce an editable SVG with embedded fonts.

## Project structure

```
ui/
  main.py                          FastAPI app + job queue + admin routes
  config.py                        Styles, size presets, model registry
  templates/                       Jinja2 + HTMX templates

generation/
  pipeline.py                      Main pipeline (single + batch)
                                   + phase_* methods for phase-gated batches
  pipeline_postrender.py           Post-render VLM refinement pipeline
  background_generation.py         ComfyUI backend + job submission
  background_generation_diffusers.py  Diffusers backend (unused - kept for reference)
  design_layout_predictor.py       Design + fallback layout LLM predictors
  visual_pick_layout_predictor.py  Default layout: retrieval + VLM ranking
  layout_visual_retrieval.py       Template retrieval engine (see docs/template-selection.md)
  fewshot_layout_predictor.py      Fallback: retrieval + generative LLM
  layout_thumbnail.py              Contact-sheet renderer for visual-pick VLM
  poster_composition.py            Background + text layer compositor
  text_zone_mask.py                Regional-workflow mask builder + calm-prompt
  Flux2-Klein-4B-Regional-NVFP4.json  Regional ComfyUI workflow used by default
  Flux2-Klein-4B.json              Non-regional fallback workflow
  Flux2-Klein-9B.json              9B workflow (not re-benchmarked post-migration)

rendering/
  render_cairopango.py             Cairo/Pango text renderer

fonts/
  font_catalogue.json              Font metadata
  font_dir/                        Font files

prompts/
  0_vibe_prompt.txt                Vibe mode
  1_design_prompt.txt              Design (image prompt + palette)
  2_layout_prompt.txt              Fallback layout (plain LLM)
  2_layout_prompt_fewshot.txt      Fallback layout (few-shot)
  2_layout_prompt_visual_pick.txt  Visual-pick VLM ranking
  3_fonts_prompt.txt               Typography
  4_vlm_analysis_prompt.txt        VLM background review
  5_postrender_vlm_prompt.txt      Post-render review

utilities/
  config.py                        All env-var config
  llm_client.py                    vLLM HTTP client
  start_models.py                  Compose up/down for containers
  logging.py                       Per-job logging (log dir from POSTER_LOG_DIR)

tools/
  batch_briefs.py                  Batch runner (interleaved + phase-gated)
  comfy_bench.py                   ComfyUI micro-benchmark (bypasses pipeline)
  patch_comfy_container.sh         Apply the GB10 unified-memory patch to a running container
  render_svg.py                    Sidecar JSON -> editable SVG
  build_layout_index.py            Build data/layout_index.jsonl from the template corpus
  calibrate_capacity_thresholds.py Capacity threshold calibration for retrieval
  compare_lora.py                  A/B compare two LoRA checkpoints
  diagnose_retrieval.py            Retrieval debugging
  eval_layout_fewshot.py           Few-shot layout evaluator

data/
  layout_index.jsonl               1038-row template index (retrieval corpus)
  template_ratings.jsonl           Per-template ratings: rejected / preferred / loved
  layout_pairs.jsonl               Design -> layout training pairs (historic)

docs/
  comfy-mem.md                     The GB10 unified-memory bug + patch + phase-gated runner
  comfyui-performance-investigation.md  Day-of investigation note (resolution banner at top)
  pipeline.md                      Pipeline internals
  template-selection.md            Retrieval algorithm spec
  lora-training-and-serving.md     LoRA story (not currently active)
  backends.md                      Backend notes
  CHANGELOG.md                     History
```

## DGX Spark gotchas

- **Unified memory accounting**: `cudaMemGetInfo` under-reports free memory on GB10 when another CUDA process is resident. ComfyUI will partial-offload models and slow down 2x. Patched via `tools/patch_comfy_container.sh`. Details: `docs/comfy-mem.md`.
- **GPU contention with vLLM**: vLLM and ComfyUI share the same GPU. When both are computing concurrently, ComfyUI per-image time roughly doubles (~17s alone -> ~37s while vLLM is busy on the same host). Memory is not the cause - the psutil patch above handles residency correctly - and we have not pinpointed which specific shared resource (kernel scheduling, memory bandwidth, context-switch overhead) dominates. The phase-gated batch runner sidesteps it by never running both at the same time.
- **Container memory caps**: `comfyui-spark` is capped at 50 GB (`mem_limit: 50g` in its compose file). vLLM's `--gpu-memory-utilization 0.3` keeps it at ~38 GB. Keeps ~40 GB for host / page cache on a 128 GB box.

## What's retired / on hold

- **LoRA adapters for design + layout**: trained and served historically, but the MoE base model (Qwen3.5-35B-A3B) didn't take the fine-tune cleanly. Both flags default off. Will revisit when MoE training works.
- **Diffusers image-gen backend**: `generation/background_generation_diffusers.py` kept for reference. Not used.
- **Old `comfyui-blackwell-docker` container**: replaced by `~/DGX-Spark-ComfyUI/` (CUDA 13.1, PyTorch cu130, SageAttention for sm_121, comfy_kitchen NVFP4 wheel, memory patch baked in).
- **llama.cpp LLM backend**: code path kept in `utilities/backends.py` but vLLM is the production path now.

## Notes

- **Thinking mode**: the LoRA chat template re-enabled thinking by default; all LLM requests include `chat_template_kwargs: {"enable_thinking": false}`.
- **VLM and text requests share one vLLM instance** on port 8005. Vision requests include an image, text-only requests don't.
- **FLUX output dimensions** are rounded to multiples of 8/16 - a 1080x1080 canvas produces a 1072x1072 image; the compositor resizes the text layer to match.
- **Font config**: static `fonts/fonts.conf` points fontconfig at `fonts/font_dir`. `FONTCONFIG_FILE` is set before Pango imports. Font library is built once per process via `fc-list`, cached in memory and in `fonts/font_info_cache.txt`.
- **Logging**: each job writes a verbose `<id>.log` and a stage-timing `<id>.summary.log` to `runs/<stamp>/logs/` (or `logs/` for legacy single-poster runs).
