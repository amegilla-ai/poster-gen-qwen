"""JSON Schemas used by vLLM `guided_json` to constrain structured stage outputs.

Backed by xgrammar via vLLM's extra_body["guided_json"]. When a schema is
attached to a request, the sampler masks out any token whose next-token
choice would violate the schema, so parse failures become impossible at the
model level.

Design choices documented here rather than inline:

- `style_tags` is intentionally free-form strings, not an enum. The controlled
  vocabulary lives in prompts/1_design_prompt.txt and the corpus at
  data/layout_index.jsonl. Out-of-vocab tags are dropped at retrieval time
  (see layout_visual_retrieval.py). Enumerating here would couple the schema
  to the prompt, requiring edits in two places whenever the vocab changes.

- Palette colour arrays require exactly 4 floats (RGBA) in [0, 1]. Items lower
  bound is satisfied at the sampler level, so no more "`[0.1, 0.1]`"-shaped
  palettes.

- Required keys cover every field the pipeline actually reads. Optional keys
  (anything the design stage sometimes emits and sometimes doesn't) are left
  off `required` so the model can skip them cleanly.
"""

from typing import Any


_RGBA_ARRAY: dict[str, Any] = {
    "type": "array",
    "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    "minItems": 4,
    "maxItems": 4,
}


DESIGN_STAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "brief_anchors": {
            "type": "array",
            "items": {"type": "string", "minLength": 2},
            "minItems": 3,
            "maxItems": 10,
        },
        "final_image_prompt": {
            "type": "string",
            "minLength": 100,
        },
        "style_tags": {
            "type": "array",
            "items": {"type": "string", "minLength": 2},
            "minItems": 3,
            "maxItems": 10,
        },
        "font_style_tags": {
            "type": "string",
            "minLength": 10,
        },
        "palette": {
            "type": "object",
            "properties": {
                "primary": _RGBA_ARRAY,
                "secondary": _RGBA_ARRAY,
                "accent": _RGBA_ARRAY,
                "background_tone": {
                    "type": "string",
                    "enum": ["warm", "cool", "neutral"],
                },
                "font_on_light": _RGBA_ARRAY,
                "font_on_dark": _RGBA_ARRAY,
            },
            "required": [
                "primary", "secondary", "accent",
                "background_tone", "font_on_light", "font_on_dark",
            ],
        },
    },
    "required": [
        "brief_anchors", "final_image_prompt", "style_tags",
        "font_style_tags", "palette",
    ],
}
