"""Compare layout LoRA vs base model output using real pipeline input format."""
import json
import sys
import urllib.request
from pathlib import Path

ENDPOINT = "http://localhost:8004/v1/chat/completions"
BASE_MODEL = "/models/Qwen3.5-35B-A3B-FP8/snapshots/0b2752837483aa34b3db6e83e151b150c0e00e49"
LORA_MODEL = "layout"

SYSTEM = (Path(__file__).parent.parent / "prompts" / "2_layout_prompt.txt").read_text()

INPUT = {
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

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
TEMP = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7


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


def extract_bboxes(text):
    try:
        data = json.loads(text)
        return [(e["order"], e["bbox"]) for e in data["elements"]]
    except Exception:
        return None


print(f"Comparing {N} samples at temperature={TEMP}\n")
print(f"{'Run':<5} {'Model':<15} {'Bboxes'}")
print("-" * 70)

for i in range(N):
    for label, model in [("lora", LORA_MODEL), ("base", BASE_MODEL)]:
        out = call(model)
        bboxes = extract_bboxes(out)
        bbox_str = str(bboxes) if bboxes else out[:80]
        print(f"{i:<5} {label:<15} {bbox_str}")
