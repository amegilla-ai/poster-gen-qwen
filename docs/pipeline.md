# Poster Generation Pipeline

End-to-end flow from a user brief to a rendered poster PNG. Covers the layout-first visual-pick path (`LAYOUT_FIRST_ENABLED=true`), which is the active default.

Two concrete pipelines exist:
- **`Pipeline`** in `generation/pipeline.py` - the default 6-stage flow described in Stages 1-6 below.
- **`PipelinePostRender`** in `generation/pipeline_postrender.py` - adds Stages 7 and 8 (render-critique-refine loop). Selected via the UI's `pipeline_type` parameter. See "Post-render refinement" below.

For the template selection deep-dive referenced from Stage 2, see `docs/template-selection.md`.

---

## Overview

```
  user input (brief, style picks, canvas)
        |
        v
  ┌─────────────────┐
  │ 1. Design LLM   │  final_image_prompt, palette, style_tags, font_style_tags
  └─────────────────┘
        |
        v
  ┌─────────────────┐
  │ 2. Layout pick  │  VisualLayoutRetriever.select -> k candidates
  │                 │  VLM contact-sheet ranking -> one template
  └─────────────────┘
        |
        v
  ┌─────────────────┐
  │ 3. Image gen    │  FLUX.2-Klein via ComfyUI or diffusers
  │                 │  regional workflow uses text-zone mask from layout bboxes
  └─────────────────┘
        |
        v
  ┌─────────────────┐
  │ 4. VLM analysis │  per-element colour/effect refinement (ENABLE_VLM)
  └─────────────────┘
        |
        v
  ┌─────────────────┐
  │ 5. Typography   │  font picks per element
  └─────────────────┘
        |
        v
  ┌─────────────────┐
  │ 6. Rendering    │  cairopango text layer, composited over background
  └─────────────────┘
        |
        v
  poster.png + poster.json sidecar
```

Multi-variant batches run stages 1 and 4-6 in parallel across variants. Stage 2 layout picks are precomputed once per batch via a single VLM contact-sheet call that ranks candidates for all variants. Stage 3 (image gen) parallelism depends on backend - see "Concurrency model" below.

---

## Stage 1: Design LLM

**Prompt:** `prompts/1_design_prompt.txt`
**Model:** `LLM_BASE_MODEL` via vLLM at `VLLM_ENDPOINT` (current baseline: Gemma-4-26B-A4B-it NVFP4 on port 8005; see `.env` for the live value)
**Code:** `DesignPredictor.predict_design`

**Input** (`_build_sanitized_design_input`):
- `canvas_width`, `canvas_height`, `orientation`
- `user_subject` - the scene/concept to depict (user's free text)
- `user_poster_style` - user's explicit movement picks (e.g. `["bauhaus", "bold"]`), may be empty
- `design_brief` - sanitized free-text style context (typography references stripped)
- `typography_requirements` - element counts, roles, and tone summary. The actual copy text is stripped so it can't contaminate the image prompt

**Output JSON:** `final_image_prompt` (60-120 words, FLUX-optimized), `style_tags` (5 from a controlled 147-tag vocabulary), `font_style_tags`, `palette` (RGBA with background_tone warm/cool/neutral), `negative_prompt`.

### User style override

If `user_poster_style` is non-empty, the pipeline **overwrites** the LLM's `style_tags` with the user's picks after the call (`pipeline.py:411`). The LLM still sees the user movements and is instructed to let them drive the image prompt, palette, and fonts - but for Stage 2 retrieval, the user's selections are authoritative. The LLM's own tag picks only reach retrieval when the user left movement selection blank.

### Vocabulary

The design LLM's ALLOWED VOCABULARY block is kept in sync with the retrieval corpus. To change what the LLM can emit: update `prompts/1_design_prompt.txt`, `data/style_tag_vocabulary.txt`, and re-tag the index. See `docs/template-selection.md` for the three-file sync rule.

Variant fan-out uses a temperature ladder - see Concurrency model below.

---

## Stage 2: Layout pick

`LAYOUT_FIRST_ENABLED=true` moves this stage *before* image gen so the chosen template's bboxes can condition Stage 3's regional mask and the image prompt.

### 2a. Structural + style retrieval

**Code:** `VisualLayoutRetriever.select` in `generation/layout_visual_retrieval.py`

Returns up to `k=4` candidates from `data/layout_index.jsonl` (1038 templates). Full algorithm documented in `docs/template-selection.md`; in brief:

1. Structural pre-filter (element count + role composition)
2. Capacity assignment (per-slot chars/lines, cascade of 4 passes) - **hard filter** on text fit
3. Style-tag cascade (alias-folded shared tags)
4. Rank: rating > shared_tags > fit_score > style_overlap
5. Archetype-diverse pick

If Stage 2a returns empty, the flow proceeds to the fallback chain in 2c.

### 2b. VLM contact-sheet ranking

**Code:** `VisualPickLayoutPredictor` (+ `_precompute_visual_pick` in `pipeline.py`)
**Model:** multimodal Qwen via `LAYOUT_VISUAL_PICK_ENDPOINT` (defaults to the fewshot endpoint)
**Prompt:** `prompts/2_layout_prompt_visual_pick.txt`

The k=4 template PNGs are assembled into one contact sheet image. One multimodal call asks the VLM to rank the candidates for visual fit against the design direction. Each variant in a batch takes a different rank position (variant 0 gets rank 0, variant 1 gets rank 1, etc) - this is how multiple variants diverge structurally while sharing a precomputed retrieval pool.

Ranking can be bypassed with `LAYOUT_VISUAL_PICK_USE_VLM=false`, in which case retrieval order (Stage 2a's ranking) is used directly.

Debug dumps of the contact sheets go to `LAYOUT_VISUAL_PICK_DEBUG_DUMP=/tmp/visual_pick_debug` when set.

### 2c. Fallback chain

Visual-pick returns no candidates (retrieval empty, or VLM call fails) for one or more variants. Those variants fall through to the next available path:

1. **Visual-pick** (default, `LAYOUT_VISUAL_PICK_ENABLED=true`) - retrieval + optional VLM ranking.
2. **Few-shot LLM** (`LAYOUT_FEWSHOT_ENABLED=true`) - `FewShotLayoutPredictor` does retrieval-augmented generation: retrieve k=4 similar templates by tags, inject as examples into the layout prompt, let the LLM generate new bboxes guided by them. Config via `LAYOUT_FEWSHOT_ENDPOINT`, `LAYOUT_FEWSHOT_MODEL`, `LAYOUT_FEWSHOT_K`, `LAYOUT_FEWSHOT_RETRIEVAL_TEMP`.
3. **Pure LLM** - `LayoutPredictor` with the base layout prompt (`prompts/2_layout_prompt.txt`), no retrieval context.

### Output and post-processing

A layout JSON: `{canvas, elements: [{order, role, bbox, chars_count, lines, ...}, ...]}`. Visual-pick bboxes come from the chosen template, mapped onto the target roles via Stage 2a's `_slot_mapping`. Few-shot and pure-LLM paths generate new bboxes.

`_postprocess_layout` runs on every output regardless of source path:
- **Bbox clamping** - any bbox with x1 or y1 >1000 is shifted back into the 0-1000 normalized canvas, preserving size. In practice this only fires for LLM-generated bboxes; verbatim template bboxes already fit.
- **Default colour injection** - every element without `color` gets the design palette's default (`font_on_dark` if `background_tone == "dark"`, else `font_on_light`). Stage 4 (VLM) typically overrides this per-element.

Templates are used **verbatim** on the visual-pick path - bboxes are never resized or nudged. Mismatches are fixed by tighter retrieval filtering, not geometry edits (see `feedback_template_reuse` memory).

### Template-selection log

`_log_template_selection` writes one JSON record per batch to `logs/template_selections.jsonl`:

```json
{"timestamp": "...", "poster_id": "...", "user_description": "(first 300 chars)",
 "user_poster_style": [...], "design_style_tags": [...], "num_variants": 3,
 "picked_per_variant": ["tmpl_id_v0", "tmpl_id_v1", ...],
 "element_roles": ["headline", "body", ...], "canvas": {...}}
```

Used for offline "what got picked, for what input" analysis across runs.

---

## Stage 3: Image generation

**Backend:** ComfyUI (`IMAGE_BACKEND=comfyui`, `COMFYUI_URL=http://127.0.0.1:8188` - the `comfyui-spark` container built from `~/DGX-Spark-ComfyUI/`) or diffusers direct.
**Model:** FLUX.2-Klein, size picked by `COMFY_FLUX_SIZE` (`4b` or `9b`, default in env is `9b`). NVFP4 variant used when `COMFY_USE_NVFP4=true`. Weights resolved by ComfyUI from the container's `~/ComfyUI/models/` bind-mount.

### Workflow selection

`Pipeline._stage_image_generation` picks the ComfyUI workflow at runtime. `<size>` expands from `COMFY_FLUX_SIZE` (uppercased):

| Flags | Workflow | Notes |
|---|---|---|
| `COMFY_WORKFLOW_REGIONAL=true` + `LAYOUT_FIRST_ENABLED=true` + layout has elements + `COMFY_USE_NVFP4=true` | `Flux2-Klein-<size>-Regional-NVFP4.json` | Current production path. Uses text-zone mask. |
| Regional + layout has elements + `COMFY_USE_NVFP4=false` | `Flux2-Klein-<size>-Regional.json` | Regional without NVFP4. |
| Regional mask build fails, or regional conditions not met | `Flux2-Klein-<size>.json` | No mask, full-frame subject. Fallback. |

Missing combination: `Flux2-Klein-9B-Regional.json` does not exist on disk. Setting `COMFY_FLUX_SIZE=9b` + `COMFY_USE_NVFP4=false` + `COMFY_WORKFLOW_REGIONAL=true` would request a file that isn't there and ComfyUI would fail. Stick with NVFP4 for 9B or switch size to 4B.

### Regional conditioning

When the regional workflow runs:

1. `generation/text_zone_mask.build_mask` takes the layout's elements (bboxes in 0-1000 coords) and renders a greyscale PNG. Each bbox fills at a strength derived from role + text density (body ~0.95, headline ~0.55, tagline ~0.40).
2. ComfyUI's `LoadImage` -> `ImageToMask` pulls it in.
3. A second CLIPTextEncode encodes a calm-region prompt ("flat uncluttered background, plain surface, open negative space").
4. `ConditioningSetMask` scopes the calm conditioning to the text zones; `ConditioningCombine` merges it with the main subject conditioning at full canvas.
5. Single sampler chain runs at 4 steps, cfg 1 (Klein is distilled for cfg 1).

Result: subject fills the canvas, but text bboxes land on visually calmer regions. Typography is easier to read without post-hoc gradients or scrims.

### NVFP4 path

When `COMFY_USE_NVFP4=true`, the workflow points at `flux2-klein-4b-nvfp4.safetensors`. Real NVFP4 tensor-core inference requires an FP4-aware loader node (nunchaku or equivalent); without it, vanilla ComfyUI dequantizes to BF16 on load and runs with no speedup.

---

## Stage 4: VLM analysis

**Prompt:** `prompts/4_vlm_analysis_prompt.txt`
**Model:** multimodal `LLM_BASE_MODEL` via `VLM_ENDPOINT` (same Qwen instance serves both LLM and VLM when `LLM_BACKEND=vllm`)
**Code:** `_stage_vlm_analysis`
**Flag:** `ENABLE_VLM` (set false to skip)

### Inputs

The VLM receives the rendered background image plus a JSON context containing only the layout essentials: canvas dimensions, per-element `{order, role, word_count, chars_count, lines, bbox}`, and the design palette. Actual copy text is NOT sent - this stage is about colour/effects, not text.

### What the VLM outputs

Per element: `order`, `bbox`, `color` (RGBA), `effects`. The system prompt pins output to only those fields.

Crucially the VLM output schema DOES include `bbox` - the model is allowed to propose bbox shifts within its generated JSON. Inside `_stage_vlm_analysis` at line 720, those proposed bboxes are actually written into the element dict.

### Bbox protection happens one level up, with a tolerance

After the VLM stage returns, the pipeline calls `_merge_vlm_preserving_bboxes` (pipeline.py:37) which keys elements by `order` and compares the VLM-proposed bbox against the original layout bbox:

- **Small shifts** (<= `VLM_MAX_BBOX_SHIFT = 150` canvas units on any side) pass through unchanged - the VLM is trusted to make minor alignment tweaks.
- **Large shifts** are rejected and the original layout bbox is restored. Reverts are counted and logged.

Color and effects from VLM always pass through.

Design rationale: the VLM is good at judging legibility against a background and picking text colour, and occasionally proposes small alignment fixes that improve the final composition. But it has historically drifted bboxes in ways that broke layouts when given free rein, so the 150-unit guard rejects large moves while allowing fine tuning.

---

## Stage 5: Typography

**Prompt:** `prompts/3_fonts_prompt.txt` (template with `{poster_style}` and `{font_style_tags}` placeholders)
**Model:** `LLM_BASE_MODEL` via vLLM
**Code:** `_stage_typography`
**Sampling:** `TYPOGRAPHY_TEMPERATURE=0.8`, `TYPOGRAPHY_MAX_TOKENS=2000`

### Inputs

- `{poster_style}` - the user's `poster_style` list joined with commas
- `{font_style_tags}` - the design stage's free-text font description
- Minimal element list: only `{order, text, role, bbox, color}` per element (no `chars_count`, `lines`, `effects` - the font picker doesn't need them)
- Font library: `self.font_info`, a pre-built catalogue string prepared from `fonts/font_catalogue.json` at pipeline init

### Outputs

Per element: `font` (dict with at minimum a `family`), and optionally `effects`. Typography-stage `effects` override the VLM's `effects` only when they're well-formed (dict of dicts).

---

## Stage 6: Rendering

**Code:** `rendering/render_cairopango.render_poster_cairo` + `generation/poster_composition.PosterComposer.compose`

Renders the text layer via Cairo + Pango. Bboxes are interpreted in a 0-1000 normalized coordinate space (`normalized_size=1000`) - the same space used throughout the pipeline since retrieval. The rendered text layer is written to `rendered/rendered_v<n>.png` (per variant), then `PosterComposer.compose` alpha-blends it over the Stage 3 background image.

### Outputs

Multi-variant batch:
- `posters/<id>_v<n>.png` - final composed poster
- `posters/<id>_v<n>_bg.png` - the Stage 3 background alone
- `posters/<id>_v<n>.json` - sidecar with canvas, elements, background path

Single-variant (`num_variants=1`, generate path):
- `posters/<id>.png`, `posters/<id>_bg.png`, `posters/<id>.json` (no `_v<n>` suffix)

---

## Post-render refinement (optional)

An alternate pipeline, `PipelinePostRender` (in `generation/pipeline_postrender.py`), subclasses `Pipeline` and adds a render-critique-adjust loop after the initial composite. Selected via the UI's `pipeline_type` parameter and the `refine_iterations` form field.

### Stage map (post-render mode)

| Stage | Same as base? | Notes |
|---|---|---|
| 1. Design | yes | |
| 2+3. Layout + image gen | parallel path forced | `LAYOUT_FIRST_ENABLED` is not honored here - always `ThreadPoolExecutor` parallel |
| 4. VLM analysis | **no bbox protection** | `_merge_vlm_preserving_bboxes` is skipped; VLM bbox/color/effect edits pass through unchanged |
| 5. Typography | yes | |
| 6. Initial render | yes | produces a "draft" composite |
| 7. Refinement loop | new | up to `refine_iterations` passes of VLM critique -> element edits -> re-render |
| 8. Final render | new | renders whichever layout version the loop settled on |

### Refinement loop details

**Prompt:** `prompts/5_postrender_vlm_prompt.txt`
**Model:** multimodal `LLM_BASE_MODEL`
**Code:** `PipelinePostRender._refinement_loop` + `_stage_postrender_vlm`

Each pass feeds the fully-composed poster image (background + rendered text) and the current layout JSON to the VLM. The VLM may propose per-element edits to:
- `bbox`
- `color`
- `font`
- `rotation`
- `effects`

`_merge_postrender` applies the edits to the layout. If no field on any element actually changed in a pass, the loop **exits early** with a "no changes, stopped early" log line. Otherwise it re-renders with the updated layout and loops until `refine_iterations` is reached or early-stop fires.

This is the only stage that can edit `rotation` - Stage 4 VLM's schema does not include it.

### Entry point

```python
from generation.pipeline_postrender import main
main(poster_input=..., refine_iterations=2)
```

The UI plumbs `refine_iterations` through `ui/main.py:188-210` when `pipeline_type` selects the post-render variant. The three HTML templates that set `refine_iterations=0` (`results.html`, `step_review.html`, `upload_json.html`) effectively force a single initial render + zero refinement passes when using this pipeline.

---

## Concurrency model

Single-poster path (`num_variants=1`):

```
design -> layout -> image gen -> VLM -> typography -> render
```
All stages sequential. If `LAYOUT_FIRST_ENABLED=false` and the backend allows, image gen and layout run concurrently via a 2-worker `ThreadPoolExecutor`.

Multi-variant batch + **diffusers** backend:

```
design(v0..vN) in parallel -> visual-pick precompute (1 call)
-> image gen (1 batched forward pass) || layouts(v0..vN) in parallel
-> finish_variant(v0..vN) in parallel: VLM -> typography -> render
```
Diffusers batches all variant prompts into a single forward pass, which is the real win on this backend.

Multi-variant batch + **ComfyUI** backend:

```
design(v0..vN) in parallel -> visual-pick precompute (1 call)
-> per-variant pipelines in parallel, but image-gen calls are serialized
   via threading.Semaphore(1) because ComfyUI processes one job at a time
```
Each variant's full pipeline (layout fetch -> image gen -> VLM -> typography -> render) runs on its own thread, but `_COMFYUI_GLOBAL_LOCK.acquire()` wraps the image-gen step so only one ComfyUI job is in flight at a time. CPU-bound stages (typography JSON parsing, rendering) of later variants can overlap with image gen of earlier ones.

Design tempering for divergent variants: `VARIANT_TEMPERATURES = [0.5, 0.6, 0.7, 0.8, 0.9]` in `pipeline.py`. Each variant's design call uses a progressively higher temperature so the same brief produces different prompts without schema changes.

### Phase-gated batch runner (recommended for multi-brief runs)

Enabled with `PIPELINE_PHASE_GATED=true`. Lives in `tools/batch_briefs.py`, orchestrates phases across **all** briefs rather than per-brief:

```
phase 1  design + visual-pick      (all briefs × all variants concurrent, vLLM-heavy)
phase 2  image gen                 (all (brief, variant) pairs STRICTLY SEQUENTIAL)
phase 3  VLM + typography + render (all variants concurrent, vLLM-heavy)
```

Motivation: on unified-memory GB10, concurrent vLLM inference and ComfyUI sampling contend on the shared GPU. Interleaving (the default per-brief path) produces ~2× slowdown on ComfyUI once vLLM is busy with other variants' finish stages. Phase-gating keeps each tool on its hot path. Measured 6-image batch: **412s interleaved -> 325s phased (-21%)**, with ComfyUI per-image back to bench speed (~19s vs ~37s contended). Savings scale linearly with batch size.

Surface: three public phase methods on `Pipeline` (`phase_design_and_layout`, `phase_image_gen`, `phase_finish`). The outer orchestrator (`run_batch_phased` in `tools/batch_briefs.py`) builds one `Pipeline` per brief and drives them through the phases. Existing `generate_batch` is untouched; the flag just dispatches to a different batch-level runner.

See `docs/comfy-mem.md` for the underlying GB10 contention analysis.

---

## Feature flags

All read by `utilities/config.py` via `os.getenv`. Two defaults matter: the **code default** (what you get with no `.env`) and the **live value** (what's in your `.env`). They often differ.

| Flag | Code default | Live `.env` | Effect |
|---|---|---|---|
| `LAYOUT_FIRST_ENABLED` | false | true | Run Stage 2 before Stage 3 (needed for regional mask) |
| `LAYOUT_VISUAL_PICK_ENABLED` | false | true | Enable Stage 2a+2b (retrieval + optional VLM ranking). If false, skip to fallback chain. |
| `LAYOUT_VISUAL_PICK_USE_VLM` | true | true | Use VLM to rank the contact sheet; if false, take retrieval order directly |
| `LAYOUT_VISUAL_PICK_K` | 4 | (unset) | Number of candidates to retrieve and rank |
| `LAYOUT_FEWSHOT_ENABLED` | false | (unset) | Second fallback: retrieval-augmented LLM generation (`FewShotLayoutPredictor`) |
| `LAYOUT_FEWSHOT_K` | 4 | (unset) | Number of few-shot examples injected into the layout prompt |
| `LAYOUT_FEWSHOT_RETRIEVAL_TEMP` | 0.15 | (unset) | Softmax temperature for variant diversity in few-shot retrieval |
| `LAYOUT_INDEX_PATH` | `data/layout_index.jsonl` | (unset) | Corpus used by both visual-pick and few-shot retrieval |
| `COMFY_WORKFLOW_REGIONAL` | false | true | Use regional mask workflow in Stage 3 |
| `COMFY_USE_NVFP4` | false | true | Use the NVFP4 klein UNet (4B or 9B per `COMFY_FLUX_SIZE`). Accelerated in the `comfyui-spark` container via `comfy_kitchen`. |
| `COMFY_FLUX_SIZE` | 4b | 9b | UNet size. Must have a matching weight file on the ComfyUI host. |
| `PIPELINE_PHASE_GATED` | false | (unset) | `batch_briefs` uses the phase-gated runner. Recommended for multi-brief runs on GB10; avoids vLLM/ComfyUI GPU contention. |
| `ENABLE_VLM` | true | true | Run Stage 4; skip for speed/lower quality |
| `PARALLEL_IMAGE_LAYOUT` | false | true | In non-layout-first mode, run Stage 2 and 3 concurrently |
| `ENABLE_CACHE` | true | true | Cache LLM calls by prompt hash |
| `LORA_IMAGE_PROMPT_ENABLED` | true | false | Route design stage to the image-prompt LoRA when available |
| `LORA_LAYOUT_ENABLED` | true | false | Route layout stage to the layout LoRA when available |
| `LLM_FAMILY` | qwen | gemma | Drives payload quirks: Qwen gets `chat_template_kwargs.enable_thinking=False` and a ` /no_think` suffix; Gemma gets neither. |
| `IMAGE_BACKEND` | comfyui | comfyui | `comfyui` or `diffusers`. Diffusers path is lazy-imported only when selected. |

The "Live `.env`" column reflects the repo's current `.env` file. Flags listed as `(unset)` use the code default. If you nuke `.env`, you'll land on the code-default column - a noticeably different pipeline (pre-visual-pick layout, no regional mask, Qwen payload quirks, LoRA-on).

---

## Per-stage logs

`logs/<poster_id>.log` - verbose, one line per stage/substage.
`logs/<poster_id>.summary.log` - user-facing milestones only.
`logs/template_selections.jsonl` - every Stage 2 `select()` call audit.
`logs/template_selection_exceptions.jsonl` - Stage 2 cascade fell below pass 1.
`logs/freeform_tags.jsonl` - novel tags the VLM retag pass proposed outside the controlled vocab.

---

## Data inputs

| File | Role |
|---|---|
| `data/layout_index.jsonl` | 1038 training posters with slot metrics, bboxes, style tags - the retrieval corpus |
| `data/template_ratings.jsonl` | Per-template loved/preferred/rejected sidecar from UI rating buttons |
| `data/style_tag_vocabulary.txt` | Controlled vocab for the VLM retag job and the design-LLM prompt |
| `fonts/font_catalogue.json` | Installed font metadata for Stage 5 |

See `docs/template-selection.md` for the full retrieval machinery.
