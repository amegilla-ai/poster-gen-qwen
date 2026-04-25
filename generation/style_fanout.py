"""Style fan-out: expand one brief into N briefs when `style_mode == per_style`.

Two `style_mode` values on a brief's `style` object:

- `"combine"` (default, back-compat): all selected styles are merged into one
  `poster_style` list. One poster, N temperature variants share the same tag set.

- `"per_style"`: each entry in `poster_style` is treated as a *separate* poster's
  style stack. The brief fans out into N briefs, one per stack. Each expanded
  brief then runs the normal temperature-variant loop on its own stack.

Two `poster_style` shapes are accepted in `per_style` mode:

- `list[str]` e.g. `["Bauhaus", "Art Deco"]` -> 2 briefs, one per single-tag stack.
  This is what the wizard UI produces (one flat checkbox group).

- `list[list[str]]` e.g. `[["Art Deco", "Horror"], ["Letterpress"]]` -> 2 briefs,
  first poster combines "Art Deco" and "Horror", second uses "Letterpress" alone.
  JSON-only; lets power users group tags per poster.

In `combine` mode only `list[str]` is valid.

A single stack in `per_style` mode silently degrades to `combine` (no fan-out).

Output naming: each expanded brief's `poster_id` is suffixed with a slug of its
stack, e.g. `mybrief__art_deco-and-horror`. Stacks are joined with `-and-` so
multi-tag stacks stay readable in filenames.
"""
from __future__ import annotations

import copy
import hashlib
import re
import uuid
from typing import List

from generation.layout_visual_retrieval import normalize_tag


MAX_SLUG_LEN = 40
STACK_JOINER = "-and-"
# Any char that's not alnum / underscore / hyphen gets collapsed out of the
# slug so style names like "Throw-up / Bubble Tag" don't smuggle a path
# separator into poster_id and break log/file path construction downstream.
_SLUG_UNSAFE = re.compile(r"[^a-z0-9_\-]+")


def _slug_for_stack(stack: List[str]) -> str:
    """Slugify a style stack into a filename-safe token.

    Normalises each tag (lowercase, underscores), strips any remaining
    filesystem-unsafe characters (e.g. '/'), joins with `-and-`, and caps
    total length. If capped, appends a short hash so distinct stacks that
    share a prefix still produce distinct slugs.
    """
    parts = []
    for s in stack:
        if not s or not s.strip():
            continue
        cleaned = _SLUG_UNSAFE.sub("_", normalize_tag(s))
        cleaned = re.sub(r"_+", "_", cleaned).strip("_-")
        if cleaned:
            parts.append(cleaned)
    if not parts:
        return "unstyled"
    joined = STACK_JOINER.join(parts)
    if len(joined) <= MAX_SLUG_LEN:
        return joined
    digest = hashlib.sha1(joined.encode("utf-8")).hexdigest()[:6]
    truncated = joined[: MAX_SLUG_LEN - len(digest) - 1]
    return f"{truncated}-{digest}"


def _normalise_stacks(poster_style, style_mode: str) -> List[List[str]]:
    """Return a list of stacks regardless of input shape.

    - combine + list[str] -> [list[str]]  (one stack, everything merged)
    - per_style + list[str] -> [[s] for s in list]  (one stack per tag)
    - per_style + list[list[str]] -> passthrough
    - combine + list[list[str]] -> error (invalid)
    """
    if not isinstance(poster_style, list):
        raise ValueError(f"poster_style must be a list, got {type(poster_style).__name__}")

    if not poster_style:
        return [[]]

    is_nested = all(isinstance(x, list) for x in poster_style)
    is_flat = all(isinstance(x, str) for x in poster_style)

    if not is_nested and not is_flat:
        raise ValueError(
            "poster_style must be list[str] or list[list[str]] (no mixed shapes)"
        )

    if style_mode == "combine":
        if is_nested:
            raise ValueError(
                "style_mode=combine requires poster_style as list[str]; "
                "got list[list[str]]. Use style_mode=per_style for per-poster stacks."
            )
        return [list(poster_style)]

    # per_style
    if is_nested:
        return [list(stack) for stack in poster_style]
    return [[s] for s in poster_style]


def _rebuild_design_context(original_design_context: str, stack: List[str],
                            style_registry: dict) -> str:
    """Rebuild design_context for one expanded brief so only that brief's
    stack contributes the Base Style / Typography Requirements sections.

    Preserves any "Custom User Notes:" tail from the original (free-text the
    user typed - not style-specific, applies across all expanded briefs).
    """
    style_objs = [style_registry[n] for n in stack if n in style_registry]
    visual_parts = [f"{s['name']}: {s['visual_prompt']}"
                    for s in style_objs if s.get("visual_prompt")]
    typography_parts = [f"{s['name']}: {s['typography_prompt']}"
                        for s in style_objs if s.get("typography_prompt")]

    parts: List[str] = []
    if visual_parts:
        if len(visual_parts) > 1:
            parts.append("Base Styles (combine these):\n" + "\n".join(visual_parts))
        else:
            parts.append(f"Base Style: {visual_parts[0].split(': ', 1)[-1]}")
    if typography_parts:
        parts.append("Typography Requirements:\n" + "\n".join(typography_parts))

    # Carry forward any user-free-text tail (Custom User Notes) from the
    # original design_context unchanged.
    notes_marker = "Custom User Notes:"
    if notes_marker in original_design_context:
        idx = original_design_context.index(notes_marker)
        parts.append(original_design_context[idx:].strip())

    return "\n".join(parts).strip()


def expand_brief_styles(brief: dict, style_registry: dict | None = None) -> List[dict]:
    """Fan out a brief into N flat briefs based on `style.style_mode`.

    Returns a list of briefs each with `poster_style` as `list[str]` (the stack
    for that poster) and `style_mode` stripped. Always returns at least one
    brief; returns exactly one when fan-out is a no-op.

    If `style_registry` is provided (a dict keyed by style name, values holding
    `visual_prompt`/`typography_prompt`), each expanded brief's `design_context`
    is rebuilt to reflect only that brief's stack. Without the registry the
    `design_context` copied from the input is reused verbatim - this matches
    the pre-fan-out UI behaviour but means all expanded briefs will share the
    same design direction, which is usually not what you want.

    Mutates nothing on the input.
    """
    style_obj = brief.get("style") or {}
    style_mode = (style_obj.get("style_mode") or "combine").lower()
    if style_mode not in ("combine", "per_style"):
        raise ValueError(f"style.style_mode must be 'combine' or 'per_style', got {style_mode!r}")

    poster_style = style_obj.get("poster_style") or []
    stacks = _normalise_stacks(poster_style, style_mode)

    # 1 stack means no fan-out regardless of mode.
    if len(stacks) <= 1:
        out = copy.deepcopy(brief)
        out.setdefault("style", {})
        out["style"]["poster_style"] = stacks[0] if stacks else []
        out["style"].pop("style_mode", None)
        return [out]

    # per_style with 2+ stacks: fan out
    expanded: List[dict] = []
    original_id = brief.get("poster_id") or f"brief-{uuid.uuid4().hex[:8]}"
    original_design_context = style_obj.get("design_context", "")
    for stack in stacks:
        sub = copy.deepcopy(brief)
        sub.setdefault("style", {})
        sub["style"]["poster_style"] = stack
        sub["style"].pop("style_mode", None)
        if style_registry:
            sub["style"]["design_context"] = _rebuild_design_context(
                original_design_context, stack, style_registry)
        sub["poster_id"] = f"{original_id}__{_slug_for_stack(stack)}"
        expanded.append(sub)
    return expanded


def expand_briefs(briefs: List[dict], style_registry: dict | None = None) -> List[dict]:
    """Apply expand_brief_styles to each brief and flatten the result."""
    out: List[dict] = []
    for b in briefs:
        out.extend(expand_brief_styles(b, style_registry=style_registry))
    return out
