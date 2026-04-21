# Session 2026-04-20 changes

All edits made today. Grouped by concern so you can revert one area at a time.

## 1. Negative prompt removal (FLUX Klein ignores it on NVFP4 path)

**Files:**
- `prompts/1_design_prompt.txt` - removed section `2. final_negative_prompt` and its entry from OUTPUT FORMAT schema. Renumbered remaining sections.
- `generation/pipeline.py` - removed `negative_prompt = poster_data.get("final_negative_prompt") or None` and the `negative_prompt=negative_prompt` kwarg on `bg_generator.submit_job(...)` in `_stage_image_generation`.

**To revert:** restore section 2 in the prompt, restore the lookup + kwarg in pipeline.py.

---

## 2. brief_anchors field added to design output

**Files:**
- `prompts/1_design_prompt.txt` - added new REQUIRED section `1. brief_anchors` (JSON array of 4-8 short positive phrases extracted from the brief) ahead of `final_image_prompt`. Added "positive only - no negative/NOT constraints" note (FLUX Klein has no negative prompts). Renumbered subsequent sections. Added `brief_anchors` to OUTPUT FORMAT schema with example array.

**To revert:** remove the brief_anchors section + schema entry, renumber back.

---

## 3. Template retrieval ranking changes in `generation/layout_visual_retrieval.py`

Three related changes:

### 3a. Ratings disabled in ranking sort
- Was: `sort key = (rating_score, shared_tags, fit_score, style_overlap)`
- Now: `sort key = (shared_tags, role_fit_score, fit_score, style_overlap)`
- Rating data still loaded into `_rating` on each template but NOT consulted during sort.

### 3b. New `_role_fit_score` ranking signal
- New module-level constant `_PRIMARY_ROLES_FOR_FIT = ("headline", "subheading", "body")`
- New function `_role_fit_score(target_roles, template_slots)` returns `1.0 / (1.0 + primary_excess)` where primary_excess counts excess slots of primary roles only. Auxiliary slots (footer, annotation, header, tagline-subs) unbounded.
- Added `role_fit_score` to each picked candidate's decoration and to the selection audit log (`logs/template_selections.jsonl`).

### 3c. `_assign_slots` rewritten: best-fit (largest bbox) instead of first-fit
- Was: iterate slots in index order, pick first compatible.
- Now: iterate all compatible slots, pick the one with the largest bbox area.
- Reason: a target headline should claim a template's HERO headline bbox, not the first same-role slot in index order.

### 3d. `_match_slot_to_target` extended with dual capacity check
- Was: only chars/lines ceiling check (target chars <= slot chars * factor AND target lines <= slot lines + buffer).
- Now: EITHER chars/lines ceiling passes OR bbox geometry passes (`_bbox_slot_hosts_target(target, layout_el)`).
- Also extended `_assign_slots_bbox` (pass-4 fallback) to pick largest slot.
- New optional `layout_el` param added to `_match_slot_to_target` signature.

**To revert:** restore the old sort key with `_rating_score`, delete `_role_fit_score` and `_PRIMARY_ROLES_FOR_FIT`, restore original `_assign_slots` and `_assign_slots_bbox` bodies (first-fit chars-only check), revert `_match_slot_to_target` to chars-only signature.

---

## 4. VLM ranker sees user's raw poster_style

**Files:**
- `generation/visual_pick_layout_predictor.py` - `_format_target_description` now takes optional `corpus_vocab` set. Splits into two lines:
  - `User-requested style: <raw user tags>`
  - `Corpus style tags (in template vocabulary): <tags that are in corpus vocab, or "(none)">`
- `predict_ranking` (call site around line 282-283) now passes `self.retriever._tag_vocabulary` as `corpus_vocab`.
- Ranking instruction in `user_text` rewritten: primary signal is visual match to user-requested style, secondary is corpus-tag overlap, tertiary is compositional fit. Explicit note to prefer thumbnail judgment when corpus tags are "(none)".

**To revert:** restore the one-line `Style tags: ...` output, remove `corpus_vocab` param, restore original three-line ranking instruction.

---

## 5. Layout-aware image prompt rewrite stage (BUILT THEN REMOVED)

Reverted at end of session - output was boring and the design LLM drained drama
with "tranquil / atmospheric / minimal" vocabulary. Leaving the history below
for the record.


**Files:**
- `utilities/config.py` - new env flag `DESIGN_LAYOUT_AWARE_REWRITE` (default false).
- `.env` - added `DESIGN_LAYOUT_AWARE_REWRITE=true`.
- `generation/design_layout_predictor.py` - new method `DesignPredictor.compose_for_layout(original_prompt, brief_anchors, style_tags, canvas, text_zones, temperature)`. Makes a second vLLM call using `prompts/1b_compose_for_layout.txt`. On empty/parse-fail returns original; otherwise returns the rewritten prompt string. (No other validation - I removed the deterministic keyword checks that were rejecting legitimate rewrites.)
- `prompts/1b_compose_for_layout.txt` - new prompt file that tells the LLM to reshape composition around text bboxes. Iterated twice today.
- `generation/pipeline.py` - new block at the top of `_stage_image_generation` (before `_build_image_prompt`) that when flag on + layout bboxes present + original prompt present: computes `text_zones` as `{role, x_pct, y_pct, w_pct, h_pct}` per element, calls `compose_for_layout`, and if the returned prompt differs from original, swaps it into `poster_data["final_image_prompt"]` via a shallow copy. Logs Original + Rewritten at both log levels. Falls through silently on any exception.

**Known issues (not fixed):**
- My rewrite prompt uses vocabulary like "tranquil", "atmospheric", "minimal detail", "smooth" which strips drama from output prompts (visible on Hasnain v0/v1/v2).
- The pre-existing `directive_for_layout()` from `text_zone_directive.py` is STILL appended after the rewrite by `_build_image_prompt`, producing a doubled/conflicting signal (rewrite says "hero in lower third" + appended directive says "central band flat").

**To revert:** unset `DESIGN_LAYOUT_AWARE_REWRITE` in `.env`. Full removal: delete the config flag, delete the method, delete the pipeline block, delete the prompt file.

---

## 6. Design prompt: vocabulary constraint loosening for style_tags (pre-existing behaviour documented, not changed)

Did NOT change the ALLOWED VOCABULARY list or the tag-dropping behaviour in retrieval. Observed deepsea failure mode (`scientific_illustration` / `dark_minimalism` dropped by retriever) is unchanged - those tags are still not in corpus vocab.

---

## 7. Test brief edits (`test_posters/*.json`)

- `batch_h_sarah_michelin.json` - elements collapsed from 6 (headline + 2 subheadings + 3 bodies) to 3 (headline + 1 subheading + 1 body with pull-quotes merged into one paragraph).
- `batch_j_hasnain_balloon.json` - subject changed from WPA hot-air balloon to 1950s adventure-film poster (fedora silhouette, sunburst halo, banded sunset, film-reel ribbons). Style tags changed from WPA/1930s to Lithograph/1950s/Cinematic/Film/Bold/Flat Color. Elements changed to headline "Day 1", subheading "the epic solo adventure starring Hasnain", tagline "Now showing in LHR14". Then later SHORTENED bg/design_context from ~280 words to ~75 words (closer to creative brief, less prompt-like).
- `batch_d_xandrkan_runestone.json` - subject changed from Norse illuminated manuscript page to Scandinavian folk-art composition with three hero cartouches (robot, moon lander, transformer neural net). Palette changed from jewel-tone medieval to muted Scandinavian craft (teal, forest, ochre, copper, cream). Style tags unchanged. Elements unchanged (headline + subheading).

**To revert:** `git restore test_posters/batch_h_sarah_michelin.json test_posters/batch_j_hasnain_balloon.json test_posters/batch_d_xandrkan_runestone.json`

---

## What I did NOT do despite discussing

- Did NOT modify the ComfyUI regional workflow JSON (node 6 inverted-mask approach we talked about).
- Did NOT change `text_zone_mask.py` calm prompt wording or strength.
- Did NOT add per-region different conditioning to the workflow.
- Did NOT refactor `_build_image_prompt` to skip the old `directive_for_layout()` append when the rewrite ran.
- Did NOT add corpus-vocabulary mapping / alias expansion.
- Did NOT restart the UI (user did that manually).

---

## Config flags involved

In `.env`:
- `LAYOUT_FIRST_ENABLED=true`
- `DESIGN_LAYOUT_AWARE_REWRITE=true` (NEW)
- `COMFY_WORKFLOW_REGIONAL=true`
- `COMFY_USE_NVFP4=true`
- `LLM_FAMILY=gemma`
