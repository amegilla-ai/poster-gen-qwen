"""Compare LoRA vs base model output using real pipeline input format.

Usage:
    python3 compare_lora.py [N] [temperature] [--stage design|layout]

    --stage design   Compare lora1 (image-prompt) on design stage (default)
    --stage layout   Compare lora2 (layout) on layout stage
"""
import json
import sys
import urllib.request
from pathlib import Path

ENDPOINT = "http://localhost:8004/v1/chat/completions"
BASE_MODEL = "/models/Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"

DESIGN_INPUT = {
    "canvas_width": 1000,
    "canvas_height": 1500,
    "orientation": "portrait",
    "user_subject": "A bold geometric bauhaus-style poster for a modern art exhibition",
    "design_brief": "Bauhaus geometric modernism. Strong primary colours, grid-based composition, sans-serif typography.",
    "typography_requirements": "4 elements: headline (2 words), subheading (4 words), body (12 words), tagline (3 words). Tone: authoritative, minimal.",
}

LAYOUT_INPUT = {
    "canvas": {"width": 1000, "height": 1500},
    "design": {
        "style_tags": ["bauhaus", "geometric", "modern"],
        "font_style_tags": "bold geometric sans-serif",
        "palette": {
            "primary": [0.9, 0.2, 0.1, 1.0],
            "secondary": [0.95, 0.85, 0.7, 1.0],
            "accent": [0.2, 0.2, 0.8, 1.0],
            "background_tone": "dark",
            "font_on_light": [0.1, 0.1, 0.1, 1.0],
            "font_on_dark": [0.95, 0.95, 0.95, 1.0],
        },
    },
    "total_words": 21,
    "total_lines": 7,
    "total_chars": 110,
    "elements": [
        {"order": 0, "role": "headline",   "word_count": 2,  "chars_count": 12, "lines": 1},
        {"order": 1, "role": "subheading", "word_count": 4,  "chars_count": 28, "lines": 2},
        {"order": 2, "role": "body",       "word_count": 12, "chars_count": 65, "lines": 3},
        {"order": 3, "role": "tagline",    "word_count": 3,  "chars_count": 18, "lines": 1},
    ],
}

args = sys.argv[1:]
stage = "design"
if "--stage" in args:
    idx = args.index("--stage")
    stage = args[idx + 1]
    args = args[:idx] + args[idx + 2:]

N = int(args[0]) if len(args) > 0 else 3
TEMP = float(args[1]) if len(args) > 1 else 0.7

if stage == "design":
    LORA_MODEL = "image-prompt"
    SYSTEM = (PROMPTS_DIR / "1_design_prompt.txt").read_text()
    INPUT = DESIGN_INPUT
else:
    LORA_MODEL = "layout"
    SYSTEM = (PROMPTS_DIR / "2_layout_prompt.txt").read_text()
    INPUT = LAYOUT_INPUT


def call(model, temperature=TEMP):
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(INPUT) + " /no_think"},
        ],
        "max_tokens": 1000,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(ENDPOINT, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def summarise(text, stage):
    try:
        data = json.loads(text)
        if stage == "design":
            prompt = data.get("image_prompt", data.get("final_image_prompt", ""))
            tags = data.get("style_tags", [])
            return f"tags={tags} | prompt={prompt[:100]}"
        else:
            return str([(e["order"], e["bbox"]) for e in data["elements"]])
    except Exception:
        return text[:120]


print(f"Stage: {stage} | LoRA: {LORA_MODEL} | N={N} | temp={TEMP}\n")
for i in range(N):
    for label, model in [("lora", LORA_MODEL), ("base", BASE_MODEL)]:
        out = call(model)
        print(f"--- Run {i} | {label} ---")
        print(out)
        print()
