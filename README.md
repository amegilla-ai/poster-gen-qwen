# Amegilla - AI Poster Generation

A FastAPI + HTMX app that generates designed posters on an NVIDIA DGX Spark (Grace-Blackwell GB10). The pipeline combines a single vLLM server for LLM + VLM work with a patched ComfyUI container for image generation. Posters are composed end-to-end from a brief: background image, layout-aware text placement, typography, and render.

## Quick status (2026-04-24)

- Runs on DGX Spark GB10 with 128 GB unified memory. Production baseline.
- **Image gen**: FLUX.2 Klein 9B (NVFP4) via the patched `comfyui-spark` container, regional workflow with text-zone mask. 4B NVFP4 and BF16 variants are also wired - pipeline picks the workflow from `COMFY_FLUX_SIZE` / `COMFY_USE_NVFP4` / `COMFY_WORKFLOW_REGIONAL` env flags.
- **LLM + VLM**: Gemma-4-26B-A4B-it NVFP4 served by vLLM on port 8005. Handles design, layout ranking, VLM background analysis, and typography. Qwen3.5-35B-A3B-FP8 and Qwen3.6-35B-A3B-FP8 compose files are also wired as admin-UI A/B options.
- **Layout**: template retrieval + multimodal VLM ranking (visual-pick). LoRA-based layout generation is **paused** (`LORA_*_ENABLED=false`) pending MoE fine-tuning; infrastructure and adapter paths remain in place for pickup.
- **Styles**: 113 movements across 9 categories, loaded from `ui/styles.json` (hot-editable). The `/style` page groups by category for picking; `/styles` is a full-page reference gallery with every style's thumbnail + prompts. Visual prompts are structured form language -> palette -> mark-making -> material so FLUX gets appearance-led direction rather than composition abstractions.
- **Style fan-out**: one brief can expand into N posters via `style.style_mode="per_style"`. Supports per-poster multi-tag stacks (`list[list[str]]`) from JSON. Fan-out auto-routes to the batch dashboard.
- **Batch runner**: `tools/batch_briefs.py` (CLI) and `/upload-batch-json` (UI) both use the phase-gated runner. One failed brief no longer aborts a batch - phase isolation + JSON sanitizer retries + vLLM `response_format` constraints keep partial batches alive.
- **Gallery tools**: main gallery (`/gallery`) lists disposable output in `posters/`; retained page (`/retained`) lists archived variants in `posters/retained/`. Any retention signal (rate, flag, keep) moves a variant from gallery to retained. Flush cleans the main gallery only.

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
    v
  Style fan-out   - if style.style_mode=per_style with 2+ stacks, one brief
                    expands into N briefs (one per style) via
                    generation/style_fanout.py. Each expanded brief has its
                    design_context rebuilt from that brief's stack so style
                    direction doesn't leak across siblings. Always routes
                    through the batch dashboard when it fires.
    |
 1. Design            - image prompt, palette, style tags (base LLM).
                        Output constrained by vLLM guided_json (xgrammar)
                        to DESIGN_STAGE_SCHEMA so parse failures are
                        impossible at the sampler level. Schema lives in
                        generation/schemas.py.
    |
 2. Layout            - visual-pick by default: retrieve templates + VLM
                        contact-sheet rank. LAYOUT_LLM_VARIANT_ENABLED=true
                        reserves the LAST variant slot for a pure-LLM
                        generated layout as a creative wildcard - the
                        remaining N-1 variants stay template-driven.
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
 5. Typography        - font family, weight, style (base LLM). Reads both
                        the design LLM's font_style_tags output AND the
                        user's typographic intent (movement typography_prompt
                        + text_style free-text) pulled back out of the
                        design_context Typography Requirements block. This
                        extraction is how per-movement typographic direction
                        reaches the typography stage without contaminating
                        the image prompt.
    |
 6. Render (Cairo) + co-generated SVG
                      - compose text layer onto background.
                        Pango's actual measured text height is captured
                        during the PNG render and fed into rendering/
                        svg_writer.py which emits a matching flowRoot-based
                        editable SVG next to the PNG. Background is inlined
                        as base64 so the SVG is self-contained (single-file
                        download, opens in Inkscape anywhere).
    |
Output: PNG + sidecar JSON + editable SVG (Inkscape flowRoot, reflows on resize)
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
[4] rank             by (shared_tags, role_fit, rating_score, fit_score,
                     style_overlap, random_tiebreaker). Scores are quantised
                     so close-fit templates tie and the per-brief-seeded
                     random tiebreaker rotates equally-scored picks across
                     different briefs.
[5] exploration      LAYOUT_PICK_UNRATED_QUOTA reserves N of the top-k slots
                     for UNRATED templates. Default 1 (with k=4): 3 rated
                     + 1 wildcard. Ensures the user keeps seeing fresh
                     templates instead of rotating only through rated ones.
[6] archetype-diverse pick   walk ranked list, skip duplicate bbox archetypes
                             until k candidates
      |
k candidates -> contact sheet -> A3B multimodal VLM ranks -> variant N uses rank N
```

Each picked template keeps its `bbox`, alignment, rotation, and layout type. Target element text metrics are injected into the assigned slot so downstream stages see the right content. Full spec: `docs/template-selection.md`.

**Ratings sidecar** (`data/template_ratings.jsonl`): templates can be marked `loved`, `preferred`, or `rejected`. Rating is a mid-weight sort signal (below shared_tags and role_fit, above fit_score and style_overlap): `loved=+2, preferred=+1, unrated=0, rejected=-1`. Rejected templates fall through only as a last resort if nothing better matches. Written by the Results-page rating workflow in the UI.

**Why not LLM layout generation right now?** Successive LoRA fine-tunes produced safe layouts, and slot resizing either collided adjacent slots or shrank text below legibility. Curated templates keep layouts in the design space of real posters. The LLM paths remain wired as fallbacks (`LAYOUT_VISUAL_PICK_ENABLED=false` for pure-LLM, `LAYOUT_FEWSHOT_ENABLED=true` for retrieval-augmented LLM). LoRA 2 will be revisited once MoE fine-tuning is working.

### How styles are decided

A poster has two sources of style tags: what the user picks, and what the design LLM generates.

**User-picked styles.** The UI (`/style` page) shows a curated gallery of 113 movements (Bauhaus, Swiss, Constructivism, Art Deco, Cyberpunk, Risograph, Japanese Woodblock, Vaporwave, Sashiko, Kilim, ...) grouped into 9 categories (Classical & Print, Historical & Regional, Contemporary Design, Street & Graffiti, Music & Subculture, Regional & Folk, Gaming & Digital, Fiber & Textile, Material & Craft). Styles and categories live in `ui/styles.json`; `ui/config.py` loads and validates them at startup. Each style has a short description, a `visual_prompt` (how the image should feel, structured form->palette->marks->material), and a `typography_prompt` (how the text should feel). Users can select one or more across any category. These land in the brief as `style.poster_style`.

**Style palette philosophy.** Some visual_prompts name specific hues because the movement IS those colours (De Stijl primaries, Sashiko indigo/white, Blueprint white-on-cyan, Delftware cobalt on tin-white - definitional and kept). Others describe *palette character* only (saturation, register, count, warmth) rather than specific hues, so the design LLM and user brief can steer actual colours freely. This split was hardened 2026-04-24: 30 definitional styles retain specific colours, the rest describe character so "1960s diner aesthetic Mid-Century Modern" doesn't get locked to mustard/teal just because the movement's visual_prompt once said so.

**Style thumbnails.** Each style carries a 512x768 reference thumbnail at `ui/static/styles/<slug>.png`, used by the `/style` picker AND the `/styles` full-page reference gallery. Regenerate all thumbnails with `python -m tools.generate_style_thumbnails`; the script hand-curates one concrete subject per style and combines it with the style's visual_prompt. Typographic styles (Letterpress, Swiss, Constructivism, Graffiti Wildstyle, etc.) opt out of the default no-text trailer so their thumbnails show the type treatment that IS the style.

**Design-stage tags.** The design LLM returns its own `style_tags` in the design JSON (see `prompts/1_design_prompt.txt` for the controlled vocabulary it picks from). The pipeline merges user tags with design tags before retrieval, with user tags taking priority when present.

**Normalisation.** All tags run through `normalize_tag()` (`generation/layout_visual_retrieval.py`): lowercased, spaces and hyphens collapsed to underscores, a `_style` suffix stripped, and a small alias table applied. So `"Art Deco"`, `"art-deco"`, and `"art_deco_style"` all normalise to `art_deco`.

**Where tags drive the pipeline.**

- **Retrieval (visual-pick stage 3)**: templates ranked by shared-tag overlap with the brief's normalised tags. Cascade walks the overlap threshold down to 0 so unusual combinations still return candidates.
- **Design prompt**: the UI bundles each selected style's `visual_prompt` and `typography_prompt` into `style.design_context`. The design LLM sees the `visual_prompt` portion as its `design_brief` (stage 1 splits on "Typography Requirements:") and emits `font_style_tags` that reflect both movement and user text-style notes.
- **Typography**: stage 5 receives BOTH the design LLM's `font_style_tags` output AND the raw per-movement `typography_prompt` strings + user `text_style` free-text. The typography stage pulls the "Typography Requirements" block back out of `design_context` (the same block that's stripped from the design LLM's input to keep font vocabulary out of the image prompt) and passes it to the typography LLM as a hard constraint. Movement-specific typographic direction therefore reaches font selection directly, not only indirectly via the design LLM.
- **VLM ranking**: the contact-sheet ranking call sees the style tags too, so the ranker can reward templates whose visual character fits the movement.

Bottom line: capitalisation, spacing, and common variants are handled automatically - `"Art Deco"`, `"art-deco"`, and `"art_deco_style"` all fold to the same canonical tag. What matters for retrieval is whether the canonical tag appears in `data/layout_index.jsonl` (the training corpus). Tags not in the index are dropped from retrieval with a log line (`visual-pick: dropped N out-of-vocab tags`) but still influence the design and typography prompts. When authoring briefs outside the UI, picking from `ui/styles.json` is the safest starting point; if a style you need isn't in `layout_index.jsonl` yet, `tools/retag_posters.py` adds it on the next retag pass.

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

### Reliability

Three independent defences against LLM-output failures in batch runs:

1. **`response_format` schema constraint** (`utilities/llm_client.py` + `generation/schemas.py`). The design stage attaches `DESIGN_STAGE_SCHEMA` on every vLLM request via `response_format: {type: json_schema, json_schema: {...}}` - the OpenAI-compatible structured-outputs API that vLLM 0.19+ wires to xgrammar. xgrammar masks tokens whose next-step choice would violate the schema, so the model cannot produce malformed JSON, wrong palette arity, invalid `background_tone`, or missing required keys. A legacy `guided_json` top-level field is also included for older vLLM builds. Toggled by `LLM_GUIDED_JSON_ENABLED` (default true). NOTE: vLLM 0.19 removed the legacy `guided_json` field - code that ONLY sends `guided_json` gets no constraint on current builds.
2. **JSON sanitizer retries** (`utilities/llm_client.py::parse_json_response`). Three recovery passes if parsing still fails: strip trailing commas, strip non-ASCII glyphs in structural positions (Gemma-NVFP4 occasionally samples CJK chars where whitespace should go), collapse double/leading commas. Each pass logs a `WARNING` on success.
3. **Phase isolation** (`ui/main.py::run_batch_phase_gated`). One failed brief cannot abort the batch. Each phase catches per-brief exceptions, marks the brief `failed`, and continues. Phases 2 and 3 skip briefs that already failed upstream.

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
| `style.poster_style` | yes | Style step (checkbox gallery) | Style-movement names. Shape depends on `style_mode` - see "Per-style fan-out" below. In combine mode: `list[str]`, e.g. `["Bauhaus", "Minimalist"]`. In per-style mode: `list[str]` (one poster per tag) or `list[list[str]]` (each inner list is one poster's style stack). Normalised to snake_case internally. |
| `style.style_mode` | optional | Style step radio | `"combine"` (default) merges all selected styles into one poster. `"per_style"` fans out into N posters, one per style stack. See "Per-style fan-out" below. |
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
- When authoring a brief outside the UI, `poster_style` values should come from `ui/styles.json` (that's what the UI uses). Case and punctuation don't matter - the retriever folds variants automatically.
- `test_posters/*.json` has worked examples across different canvases, roles, and styles.

#### Per-style fan-out

By default (`style_mode: "combine"`), all selected styles merge into one poster. Variants within that poster differ only by design-LLM temperature.

With `style_mode: "per_style"`, one brief fans out into multiple briefs - one per style stack - each of which still gets its full temperature-variant ladder. Two accepted shapes for `poster_style`:

```json
// Flat list: one poster per tag. Wizard UI produces this when
// the user ticks the per-style radio and selects N styles.
{"style": {"poster_style": ["Bauhaus", "Art Deco", "Risograph"], "style_mode": "per_style"}}
// -> 3 posters, each using one style, each with its own variants
```

```json
// Nested list: each inner array is one poster's style stack.
// JSON-only - lets power users mix tags per poster.
{"style": {"poster_style": [["Art Deco", "Horror"], ["Letterpress"]], "style_mode": "per_style"}}
// -> 2 posters: poster 1 combines "Art Deco" + "Horror"; poster 2 uses "Letterpress" alone
```

A single stack in `per_style` mode silently degrades to `combine` (no fan-out). Two or more stacks always route through the batch dashboard, whether triggered from the wizard, `/upload-json`, `/upload-batch-json`, or `tools/batch_briefs.py`.

Output naming: expanded posters get a slug suffix on `poster_id` -  `mybrief__art_deco-and-horror_v0.png`, `mybrief__letterpress_v0.png`. Stacks of multiple tags are joined with `-and-`; long slugs truncate with a short hash. Expansion is implemented in `generation/style_fanout.py`.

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
LLM_GUIDED_JSON_ENABLED=true     # constrain design-stage output via vLLM guided_json (xgrammar)
LAYOUT_LLM_VARIANT_ENABLED=true  # reserve the last variant slot for a pure-LLM layout (wildcard)
LAYOUT_PICK_UNRATED_QUOTA=2      # of k retrieved templates, reserve N slots for UNRATED (exploration)

# Token limits
TYPOGRAPHY_MAX_TOKENS=2000
VLM_MAX_TOKENS=4096
```

## User flow (web UI at `http://localhost:8000`)

1. **Vibe** (optional) - enter one sentence; LLM generates copy + visual direction
2. **Describe** - natural-language brief for concept, mood, purpose
3. **Style** - pick one or more movements from 113 styles in 9 collapsible categories. Toggle **Combine** (one poster, merged styles) vs **Per-style fan-out** (one poster per style, routes to the batch dashboard). Separate `/styles` page (linked from the nav) is a full-width reference grid showing every style's thumbnail, info, visual_prompt, and typography_prompt for non-picking browsing.
4. **Size** - preset (Instagram, A3, etc.) or custom pixel dimensions
5. **Text** - headline, subheading, body, tagline, typographic-style description
6. **Review** - summary + pipeline / variant options
7. **Generating** - live per-stage progress; partial variants appear as each completes
8. **Results** - download PNG or editable SVG; **rate, flag, or keep** the generated poster (see Gallery below); regenerate with same inputs

## Gallery (`/gallery`) and Retained archive (`/retained`)

The gallery splits into two pages. The main gallery lists disposable working output - files in `posters/` top-level, subject to flush. The retained page lists archived variants - files in `posters/retained/`, never touched by flush. Any retention signal moves a variant from gallery -> retained; clearing the last signal moves it back.

**Retention signals (any one moves the variant to `posters/retained/`):**

- **Rate** (💖 loved / 👍 preferred / 👎 rejected) - feeds `data/template_ratings.jsonl` keyed by `template_id`. At retrieval time, templates are sorted by rating priority (`loved` > `preferred` > unrated > `rejected`) as the primary ranking signal, then by structural fit. Rejected templates still surface when nothing better matches. Any rating retains the variant.
- **Flag as good image** (🚩) - copies the raw background PNG into `data/image_good_examples/` and appends a record to its `index.jsonl` with the final FLUX prompt, design LLM output, and layout placement. Prompt archive for future image research. Also retains the variant.
- **Keep** (📌) - explicit "I want to hold on to this." Doesn't do anything other retention signals don't, but makes intent obvious in the widget state.

On first move into `posters/retained/`, a record is appended to `posters/retained/index.jsonl` with the full brief + design LLM output + final FLUX prompt scraped from the run log. That payload survives any later log rotation, so the variant remains regeneratable even after the run's logs are flushed.

**Flush** (main gallery only) - preview-and-confirm disk cleanup. Deletes files in `posters/` (top-level only), `ui/rendered/`, `runs/`, and `logs/` older than N days (default 2). `posters/retained/` is never touched.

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
  main.py                          FastAPI app + job queue + admin routes + gallery (rate/flag/keep/flush)
                                   + /styles reference route + /posters/<name> fallback-to-retained route
  config.py                        Loader for styles.json + size presets + model registry
  styles.json                      113 style movements across 9 categories (source of truth)
  static/styles/                   512x768 reference thumbnails, one per style (regenerate with
                                   tools/generate_style_thumbnails.py)
  templates/
    styles_reference.html          Full-width grid gallery of all styles with expandable prompts
    retained.html                  Retained archive page (same widgets as gallery, no flush)
    ... rest of the Jinja2+HTMX templates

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
  style_fanout.py                  Per-style brief expansion (list -> N briefs, design_context rebuild)
  schemas.py                       JSON Schemas for vLLM response_format (design stage)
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
  generate_style_thumbnails.py     Regenerate 512x768 style gallery thumbnails via ComfyUI

data/
  layout_index.jsonl               1037-row template index (retrieval corpus)
  template_ratings.jsonl           Per-template ratings: rejected / preferred / loved
  layout_pairs.jsonl               Design -> layout training pairs (historic)

posters/
  *.png / *.json / *.svg           Disposable working output (flushable)
  retained/                        Archive of signal-bearing variants - rated, flagged, or kept.
    *.png / *.json / *.svg         Moved here automatically on any retention signal
    index.jsonl                    Per-variant record with regenerate payload
                                   (brief, design LLM output, final FLUX prompt)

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
