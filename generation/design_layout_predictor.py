"""Design and Layout prediction via vLLM with LoRA routing"""
import re
import json


class DesignPredictor:
    def __init__(self, client, prompts_dir, model=None):
        self.client = client
        self.prompts_dir = prompts_dir
        self.model = model  # LoRA adapter name or None for base

    def predict_design(self, poster_input, temperature=0.8, **kwargs):
        from utilities.config import DESIGN_TOP_P, DESIGN_TOP_K, DESIGN_MAX_TOKENS, DESIGN_PRESENCE_PENALTY
        prompt = (self.prompts_dir / "1_design_prompt.txt").read_text(encoding="utf-8")
        user_message = prompt + "\n\nINPUT:\n" + json.dumps(poster_input, indent=2)
        response = self.client.generate(
            prompt=user_message, model=self.model,
            temperature=temperature, top_p=DESIGN_TOP_P, top_k=DESIGN_TOP_K,
            max_tokens=DESIGN_MAX_TOKENS, presence_penalty=DESIGN_PRESENCE_PENALTY,
            **kwargs,
        )
        return json.loads(response)


class LayoutPredictor:
    def __init__(self, client, prompts_dir, model=None):
        self.client = client
        self.prompts_dir = prompts_dir
        self.model = model

    def predict_layout(self, poster_json, design_data):
        from utilities.config import LAYOUT_TEMPERATURE, LAYOUT_TOP_P, LAYOUT_TOP_K, LAYOUT_MAX_TOKENS
        combined = {"canvas": poster_json["canvas"], "design": design_data, "elements": poster_json["elements"]}
        prompt = (self.prompts_dir / "2_layout_prompt.txt").read_text(encoding="utf-8")
        user_message = prompt + "\n\nINPUT:\n" + json.dumps(combined, indent=2)
        response = self.client.generate(
            prompt=user_message, model=self.model,
            temperature=LAYOUT_TEMPERATURE, top_p=LAYOUT_TOP_P, top_k=LAYOUT_TOP_K,
            max_tokens=LAYOUT_MAX_TOKENS,
        )
        return json.loads(response)["elements"]


def parse_response(response):
    """Parse full model response, return (elements, image_prompt, style_tags, palette)."""
    if "```json" in response:
        content = response.split("```json")[1].split("```")[0].strip()
    elif "```" in response:
        content = response.split("```")[1].split("```")[0].strip()
    else:
        content = response.strip()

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
    for key in ("elements", "layers", "objects", "items", "layout"):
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
