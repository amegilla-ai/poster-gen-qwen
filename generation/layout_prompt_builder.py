"""Build the few-shot prompt for the layout stage.

Takes the system/task prompt, K retrieved templates, and the target input.
Emits a single user message string in the format:

    <system/task prompt>

    EXAMPLE 1
    INPUT: {...}
    OUTPUT: {"elements": [...]}

    EXAMPLE 2
    ...

    TARGET
    INPUT: {...}
    OUTPUT:

The model is expected to continue from "OUTPUT:" with the JSON object.
"""
import json
from pathlib import Path
from typing import List


def _build_input_block(canvas: dict, style_tags: list, slots: list) -> dict:
    total_words = sum(s.get("word_count", 0) for s in slots)
    total_chars = sum(s.get("chars_count", 0) for s in slots)
    total_lines = sum(s.get("lines", 0) for s in slots)
    return {
        "canvas": canvas,
        "design": {"style_tags": style_tags},
        "total_words": total_words,
        "total_lines": total_lines,
        "total_chars": total_chars,
        "elements": [
            {
                "order": s.get("order", i),
                "role": s.get("role", "body"),
                "word_count": s.get("word_count", 0),
                "chars_count": s.get("chars_count", 0),
                "lines": s.get("lines", 1),
            }
            for i, s in enumerate(slots)
        ],
    }


def _extract_target_slots(poster_json: dict) -> List[dict]:
    slots = []
    for i, e in enumerate(poster_json.get("elements", [])):
        text = e.get("text", "")
        slots.append({
            "order": e.get("order", i),
            "role": e.get("role", "body"),
            "word_count": e.get("word_count", len(text.split())),
            "chars_count": e.get("chars_count", len(text)),
            "lines": e.get("lines", 1),
        })
    return slots


def build_prompt(system_prompt_path: Path, templates: List[dict],
                 poster_json: dict, design_data: dict) -> str:
    system = Path(system_prompt_path).read_text(encoding="utf-8").rstrip()

    lines = [system, ""]
    for i, t in enumerate(templates, 1):
        inp = _build_input_block(t.get("canvas", {}), t.get("style_tags", []),
                                 t.get("slots", []))
        out = {"elements": t.get("layout", [])}
        lines.append(f"EXAMPLE {i}")
        lines.append("INPUT:")
        lines.append(json.dumps(inp, separators=(",", ": ")))
        lines.append("OUTPUT:")
        lines.append(json.dumps(out, separators=(",", ": ")))
        lines.append("")

    target_slots = _extract_target_slots(poster_json)
    target_input = _build_input_block(
        poster_json.get("canvas", {}),
        design_data.get("style_tags", []),
        target_slots,
    )
    lines.append("TARGET")
    lines.append("INPUT:")
    lines.append(json.dumps(target_input, separators=(",", ": ")))
    lines.append("OUTPUT:")
    return "\n".join(lines)
