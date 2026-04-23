# Plan: separate typography_context from design_context

Status: **superseded 2026-04-23** - shipped a lighter-weight version of this plan.
Instead of adding a new `style.typography_context` field, the typography stage
now parses the "Typography Requirements:" block back out of `design_context`
using the inverse of `_sanitize_design_brief`. Prompt 3 gained a
`{user_typography_requirements}` placeholder. Both the per-movement
`typography_prompt` and the user's `text_style` free-text now reach the
typography LLM directly. If we later want the fuller schema change below
(split fields, explicit migration), this doc is still the right reference.

## Problem

The UI collects two kinds of user typography input:

1. Movement-level `typography_prompt` from `styles.json` (e.g. Bauhaus -> "clean sans-serif typography with geometric precision").
2. Free-text `text_style` from the Text step (e.g. "hand-lettered, rough edges").

Both are concatenated into a single `style.design_context` string with a "Typography Requirements:" label marker. The pipeline then:

- `pipeline.py::_sanitize_design_brief` (line 942) splits `design_context` on `/typography requirements\s*:/i` and keeps only the visual half.
- The typography half is **thrown away** before the brief reaches any LLM.
- Stage 5 typography picks fonts based solely on the design LLM's `font_style_tags` output, which only indirectly reflects the user's typography input.

The sanitizer exists for a real reason: **preventing typographic vocabulary ("hand-lettered", "serif", "kerning") from bleeding into `final_image_prompt`**, which would produce images with letter-shaped noise or fake text artifacts. So we can't just delete the split - we need a separate channel for typography intent.

## Target behaviour

Two parallel briefs from the user, each reaching a different stage:

```
user inputs
  visual picks + "describe" free-text   -> design_context       -> Stage 1 (Design LLM)      -> image prompt, palette, layout hints
  typography_prompt + "text_style"      -> typography_context   -> Stage 5 (Typography LLM)  -> actual fonts
```

- Design LLM never sees typographic vocabulary -> no contamination in `final_image_prompt`.
- Typography LLM sees typography guidance directly -> no more "dropped on the floor".

## Scope

~40 lines across six files. No pipeline-stage ordering changes.

### 1. Brief schema

Add `style.typography_context: str` as a first-class field. `design_context` keeps only visual material.

```json
"style": {
  "poster_style": ["Bauhaus"],
  "style_mode": "combine",
  "design_context": "Base Style: geometric primitives, high contrast, experimental balance. Notes: warm grey background, no human figures.",
  "typography_context": "Clean sans-serif, geometric precision. User note: all caps, tight tracking."
}
```

### 2. `ui/main.py::build_poster_json`

- Stop concatenating `typography_prompt` + `text_style` into `design_context` with the "Typography Requirements:" label.
- Write `design_context` = visual-only (Base Style + Custom User Notes).
- Write `typography_context` = `typography_prompt` + `text_style` free-text.

### 3. `generation/pipeline.py`

- Delete `_sanitize_design_brief`. No longer needed - typography text is no longer in `design_context`.
- Rename `_build_sanitized_design_input` -> `_build_design_input`. Change `design_brief` assignment to `style.get("design_context", "")` direct (no regex split).
- `_build_design_input`'s `typography_requirements` field is currently the element-count rollup (produced by `_summarize_typography`). Rename this field to `element_metrics` to avoid naming collision with the new `typography_context` concept.

### 4. `generation/pipeline.py::_stage_typography`

- Read `self.poster_input.get("style", {}).get("typography_context", "")`.
- Pass it to the typography prompt as a new `user_typography_requirements` placeholder alongside existing `font_style_tags`.

### 5. `prompts/3_fonts_prompt.txt`

- Add `{user_typography_requirements}` placeholder in the prompt body.
- Document the precedence: user requirements are a hard constraint (same tier as `font_style_tags`), with user requirements winning on any contradiction.

### 6. `prompts/1_design_prompt.txt`

- Add an explicit "do not include typographic vocabulary" rule as a hard constraint on the image prompt output. Belt-and-braces - even with typography text removed from input, this keeps the design LLM from inventing typography-adjacent words in `final_image_prompt` that would cause FLUX to draw letter-shaped artifacts.
- Example rule: "final_image_prompt must not mention: lettering, handwriting, typography, fonts, typefaces, serif, sans-serif, kerning, bold, italic, calligraphy, or any letter-shape descriptors. Typography is handled in a separate stage."

### 7. Backward compatibility

Briefs on disk (and historical `test_posters/*.json`) only have `design_context` with the "Typography Requirements:" section embedded. One-time migration at ingestion time inside `Pipeline.__init__`:

```python
style = self.poster_input.setdefault("style", {})
if "typography_context" not in style and "design_context" in style:
    dc = style["design_context"]
    parts = re.split(r"(?i)typography requirements\s*:", dc, maxsplit=1)
    if len(parts) == 2:
        style["design_context"] = parts[0].strip()
        style["typography_context"] = parts[1].strip()
```

Leave the migration in place for one or two releases, then remove.

### 8. README updates

- Brief schema table: add `style.typography_context` row.
- "How styles are decided" section: update the "Typography" bullet to reflect that typography stage now reads `typography_context` directly, not just `font_style_tags`.
- Remove the current "Typography: stage 5 consumes the design LLM's font_style_tags output (not the raw typography_prompt - that only reaches typography indirectly via the design LLM)" caveat - no longer true after this change.

## Testing plan

1. **Unit**: `_build_design_input` no longer contains typographic vocabulary. Assert with a brief whose typography_context mentions "serif", "handwritten", etc - those words must not appear in the design LLM input dict.
2. **Regression**: existing `test_posters/*.json` briefs still run through the migration shim cleanly. Diff `design_brief` values before and after: should be identical after the migration splits.
3. **Integration**: pick a brief with explicit typographic free-text (e.g. "hand-lettered, rough edges"). Run pipeline. Inspect:
   - `logs/<id>.log` design stage input - confirm no typographic words.
   - Generated `_bg.png` - confirm no letter-shaped artifacts in the image.
   - Typography stage input log line - confirm `user_typography_requirements` is populated with the user's text.
   - Font choice output - confirm it reflects the user's typographic intent, not just the movement default.
4. **Breaking-change check**: any hand-authored brief outside `test_posters/` that relies on the old single-field shape. Grep for `design_context` consumers outside the pipeline (should be zero).

## Why this is deferred

Current session shipped two changes that need testing first:
- UI event-loop blocking fix (sync `run_batch_phase_gated`)
- Idempotency token on `/upload-batch-json`
- Per-style fan-out with `style.style_mode`
- 132-style category-grouped UI

Adding a schema change on top before confirming the above work would entangle debugging. Test those, then pick up this plan.

## When to pick this up

Before any of:
- User reports "Bauhaus poster ended up with Comic Sans" (typography stage ignoring movement intent).
- User reports "image has fake text artifacts" (contamination from typographic vocabulary in image prompt).
- Any redesign of the design/typography boundary.
