# Plan: vLLM guided_json for structured stage outputs

Status: **shipped 2026-04-23 for design stage**. VLM + typography stages still backlog.

Initial implementation had a bug: `guided_json` was nested under `extra_body`
(OpenAI Python SDK construct) instead of sent as a top-level field on the raw
POST body. vLLM silently ignored the nested key, so the schema constraint
never fired. Fixed by setting `payload["guided_json"] = schema` directly on
the top-level request body. Verified with direct curl test against vLLM -
schema is now enforced at sampler time.

## Why

Design stage keeps producing malformed JSON under Gemma-NVFP4 sampling. Two failures seen in two consecutive batches, both in `style_tags` (short structured array), both in position 3-4 of 5:

- Korean Hangul char injected where whitespace belonged (`,\n나    "modernist"`)
- Stray leading comma (`"nature",\n,    "illustration"`)

The current parser has 3 retry passes (trailing-comma strip, non-ASCII strip in structural positions, stray-comma collapse) plus 4-8 tag range relaxation in the prompt. These cover common cases but are reactive patches. Model-side, NVFP4 + a tight count-constrained array appears to be the fragile combination.

Guided JSON makes malformed output impossible at the sampler level. Right long-term fix.

## What it does

vLLM's `guided_json` constrains generation to a JSON Schema via token masking (xgrammar backend, default on recent vLLM). Tokens that would violate the schema get logits set to `-inf` at every decoding step. The model literally cannot emit invalid JSON - no parse failures, no retries needed.

Per-request, via OpenAI-compatible API:

```python
client.chat.completions.create(
    model=LLM_BASE_MODEL,
    messages=[...],
    extra_body={
        "guided_json": DESIGN_STAGE_SCHEMA,
        "guided_decoding_backend": "xgrammar",
    },
)
```

## Scope

~60 lines across 3 files. Incremental: start with design stage, extend to VLM and typography once validated.

### 1. Write schemas

Three stages need schemas, matching existing output blocks in their prompts:

- `generation/schemas.py` (new file)
  - `DESIGN_STAGE_SCHEMA` - matches `prompts/1_design_prompt.txt` OUTPUT FORMAT block.
    - `brief_anchors`: array of 4-8 strings
    - `final_image_prompt`: string with `minLength: 50`
    - `style_tags`: array of 4-8 strings, each `enum` from the ALLOWED VOCABULARY list
    - `font_style_tags`: string
    - `palette`: object with primary/secondary/accent as 4-float RGBA arrays, `background_tone` enum warm/cool/neutral, font_on_light, font_on_dark
  - `VLM_STAGE_SCHEMA` - matches `prompts/4_vlm_analysis_prompt.txt`
  - `TYPOGRAPHY_STAGE_SCHEMA` - matches `prompts/3_fonts_prompt.txt`

Using `enum` for `style_tags` also eliminates the other class of design-stage bugs - the LLM can no longer fabricate tags outside the controlled vocabulary, which would get dropped by retrieval anyway.

### 2. Plumbing in `utilities/llm_client.py`

- Add optional `schema: dict | None = None` param to `LLMClient.generate()` and `LLMClient.chat()`.
- When set, pass through as `extra_body["guided_json"] = schema`.
- Keep the existing JSON parser/sanitizer untouched - it becomes a backup path for any non-schema call and a safety net if guided decoding is ever disabled.

### 3. Wire schemas at call sites

- `generation/design_layout_predictor.py::predict_design` -> pass `DESIGN_STAGE_SCHEMA`
- `generation/pipeline.py::_stage_vlm_analysis` -> pass `VLM_STAGE_SCHEMA`
- `generation/pipeline.py::_stage_typography` -> pass `TYPOGRAPHY_STAGE_SCHEMA`

Each callsite change is 1-2 lines.

### 4. Feature flag

Add `LLM_GUIDED_JSON_ENABLED=true` to `.env` and gate the schema passing on it. Default true once validated. Lets us disable instantly if it regresses anything without reverting code.

## Testing plan

1. **Design-stage smoke test**: run the multi_style_neutral brief (4 styles per-style fan-out) 3 times. Zero JSON parse failures expected.
2. **Style tag compliance**: grep `logs/*.log` for `visual-pick: dropped N out-of-vocab tags: [...]` - should drop to 0 when `enum` is enforced. Currently non-zero because the LLM occasionally hallucinates tags.
3. **Latency regression check**: compare design-stage timing before/after from `runs/<stamp>/logs/<id>.summary.log`. Expect ~5-15% increase. If >30%, investigate xgrammar compile cache.
4. **Semantic-quality check**: produce a few batches, compare output quality side-by-side with pre-guided batches. Constraint shouldn't degrade creativity. If the LLM starts producing boilerplate prompts, loosen the schema (drop `minLength`, widen `style_tags` count range).
5. **Backend compatibility**: confirm Gemma-NVFP4 + xgrammar doesn't crash. Worst case fallback: `guided_decoding_backend: "outlines"` is more permissive with quantized models.

## Caveats

- Needs vLLM 0.6+ with xgrammar. The `vllm-node-tf5` image from eugr includes it.
- Doesn't play well with thinking-mode tokens. We already disable thinking (`chat_template_kwargs: {"enable_thinking": false}`), so not an issue.
- xgrammar compiles schemas on first use (~50-500ms one-off per unique schema). Amortises to near-zero after warmup.

## When to pick this up

After current session's style fan-out testing completes. Especially worth prioritising if:
- Parse failures keep happening in multi-brief batches even with the sanitizer extensions.
- We notice out-of-vocab `style_tags` being dropped regularly in retrieval logs (any `enum`-worthy hallucination wastes a tag slot).
