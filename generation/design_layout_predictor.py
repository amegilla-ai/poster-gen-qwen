"""Design and Layout prediction via vLLM with LoRA routing"""
import re
import json

from utilities.config import no_think_suffix


class DesignPredictor:
    def __init__(self, client, prompts_dir, model=None):
        self.client = client
        self.prompts_dir = prompts_dir
        self.model = model  # LoRA adapter name or None for base

    def predict_design(self, poster_input, temperature=0.8, **kwargs):
        from utilities.config import DESIGN_TOP_P, DESIGN_TOP_K, DESIGN_MAX_TOKENS, DESIGN_PRESENCE_PENALTY
        from generation.schemas import DESIGN_STAGE_SCHEMA
        prompt = (self.prompts_dir / "1_design_prompt.txt").read_text(encoding="utf-8")
        user_message = prompt + "\n\nINPUT:\n" + json.dumps(poster_input, indent=2) + no_think_suffix()
        response = self.client.generate(
            prompt=user_message, model=self.model,
            system_prompt="You are a poster design engine. Respond in English only. Output ONLY valid JSON.",
            temperature=temperature, top_p=DESIGN_TOP_P, top_k=DESIGN_TOP_K,
            max_tokens=DESIGN_MAX_TOKENS, presence_penalty=DESIGN_PRESENCE_PENALTY,
            schema=DESIGN_STAGE_SCHEMA,
            **kwargs,
        )
        try:
            return self.client.parse_json_response(response, stage="design")
        except ValueError as e:
            # Design is too central to silently empty-out. Re-raise so the
            # pipeline stops this variant cleanly rather than producing a
            # poster with no style_tags / palette / image prompt.
            raise RuntimeError(f"Design stage produced unparseable JSON: {e}") from e


class LayoutPredictor:
    def __init__(self, client, prompts_dir, model=None):
        self.client = client
        self.prompts_dir = prompts_dir
        self.model = model

    def predict_layout(self, poster_json, design_data):
        from utilities.config import LAYOUT_TEMPERATURE, LAYOUT_TOP_P, LAYOUT_TOP_K, LAYOUT_MAX_TOKENS

        elements = poster_json.get("elements", [])

        # Build metadata-only elements (no text — LoRA was not trained on actual copy)
        meta_elements = [
            {
                "order": e.get("order", i),
                "role": e.get("role", "body"),
                "word_count": e.get("word_count", len(e.get("text", "").split())),
                "chars_count": e.get("chars_count", len(e.get("text", ""))),
                "lines": e.get("lines", 1),
            }
            for i, e in enumerate(elements)
        ]

        total_words = sum(e.get("word_count", 0) for e in meta_elements)
        total_lines = sum(e.get("lines", 0) for e in meta_elements)
        total_chars = sum(e.get("chars_count", 0) for e in meta_elements)

        # Design block matching training format: style_tags, font_style_tags (string), palette
        palette = design_data.get("palette", {})
        design_block = {
            "style_tags": design_data.get("style_tags", []),
            "font_style_tags": design_data.get("font_style_tags", ""),
            "palette": {
                "primary": palette.get("primary", [0.0, 0.0, 0.0, 1.0]),
                "secondary": palette.get("secondary", [1.0, 1.0, 1.0, 1.0]),
                "accent": palette.get("accent", [0.5, 0.5, 0.5, 1.0]),
                "background_tone": palette.get("background_tone", "neutral"),
                "font_on_light": palette.get("font_on_light", [0.08, 0.08, 0.08, 1.0]),
                "font_on_dark": palette.get("font_on_dark", [0.95, 0.95, 0.95, 1.0]),
            },
        }
        # Ensure font_style_tags is a string (training data used strings, not lists)
        if isinstance(design_block["font_style_tags"], list):
            design_block["font_style_tags"] = "; ".join(design_block["font_style_tags"])

        combined = {
            "canvas": poster_json["canvas"],
            "design": design_block,
            "total_words": total_words,
            "total_lines": total_lines,
            "total_chars": total_chars,
            "elements": meta_elements,
        }

        prompt = (self.prompts_dir / "2_layout_prompt.txt").read_text(encoding="utf-8")
        user_message = prompt + "\n\nINPUT:\n" + json.dumps(combined, indent=2) + no_think_suffix()
        response = self.client.generate(
            prompt=user_message, model=self.model,
            temperature=LAYOUT_TEMPERATURE, top_p=LAYOUT_TOP_P, top_k=LAYOUT_TOP_K,
            max_tokens=LAYOUT_MAX_TOKENS,
        )
        try:
            layout_elements = self.client.parse_json_response(response, stage="layout-fallback").get("elements", [])
        except ValueError:
            # Layout fallback path - if it fails, visual-pick retrieval already
            # ran; caller treats layout_elements as empty and continues.
            layout_elements = []

        # Re-insert text from original elements (matched by order)
        text_by_order = {e.get("order", i): e.get("text", "") for i, e in enumerate(elements)}
        for le in layout_elements:
            order = le.get("order")
            if order in text_by_order:
                le["text"] = text_by_order[order]

        return layout_elements


def parse_response(response):
    """Parse full model response, return (elements, image_prompt, style_tags, palette)."""
    # Strip thinking blocks (<think>...</think>) from models that emit them
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    if "```json" in response:
        content = response.split("```json")[1].split("```")[0].strip()
    elif "```" in response:
        content = response.split("```")[1].split("```")[0].strip()
    else:
        content = response.strip()

    # Strip any trailing content after the last closing brace
    last_brace = content.rfind("}")
    if last_brace != -1:
        content = content[:last_brace + 1]

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        sanitized = content
        for field in ("final_image_prompt", "background_tone"):
            sanitized = re.sub(
                rf'("{field}"\s*:\s*")(.*?)(")',
                lambda m: m.group(1) + m.group(2).replace("\n", " ") + m.group(3),
                sanitized, flags=re.DOTALL,
            )
        sanitized = re.sub(r"\[\s*([0-9.]+)\s*,\s*[a-zA-Z]+\s+([0-9.]+)", r"[\1, \2", sanitized)
        parsed = json.loads(sanitized)

    elements = None
    for key in ("elements", "layers", "objects", "items"):
        if key in parsed and isinstance(parsed[key], list):
            elements = parsed[key]
            break
    if elements is None:
        if "text" in parsed or "bbox" in parsed:
            elements = [parsed]
        else:
            raise ValueError(f"No elements found. Keys: {list(parsed.keys())}")

    return elements, parsed.get("image_prompt", "").strip(), parsed.get("style_tags", []), parsed.get("palette", {})


def parse_elements_response(response):
    elements, _, _, _ = parse_response(response)
    return elements
