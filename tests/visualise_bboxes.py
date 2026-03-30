#!/usr/bin/env python3
"""Visualise bbox outputs from lora_test_results.json.

Draws bboxes for each input side-by-side: LoRA (left) vs Base (right).
Outputs one PNG per input to tests/bbox_viz/

Usage:
    python tests/visualise_bboxes.py [results_file]
"""
import json
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

RESULTS_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "lora_test_results.json"
OUT_DIR = Path(__file__).parent / "bbox_viz"
OUT_DIR.mkdir(exist_ok=True)

ROLE_COLORS = {
    "headline":   (220, 50,  50),
    "subheading": (50,  150, 220),
    "body":       (80,  180, 80),
    "tagline":    (200, 120, 30),
    "caption":    (150, 80,  180),
}
DEFAULT_COLOR = (120, 120, 120)

INPUTS = [
    {"canvas": {"width": 1080, "height": 1350}},
    {"canvas": {"width": 1080, "height": 1080}},
    {"canvas": {"width": 594,  "height": 841}},
    {"canvas": {"width": 1920, "height": 1080}},
    {"canvas": {"width": 1080, "height": 1350}},
]

LABELS = ["Bauhaus (5 el)", "Art Deco (2 el)", "WPA (4 el)", "Swiss Intl landscape (3 el)", "Psychedelic (5 el)"]

SCALE = 0.35  # Scale down canvas for display


def draw_layout(elements, canvas_w, canvas_h, title):
    w = int(canvas_w * SCALE)
    h = int(canvas_h * SCALE)
    img = Image.new("RGB", (w, h), (245, 245, 240))
    draw = ImageDraw.Draw(img)

    # Canvas border
    draw.rectangle([0, 0, w - 1, h - 1], outline=(180, 180, 180), width=2)

    for el in elements:
        bbox = el.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [int(v * SCALE) for v in bbox]
        role = el.get("role", "body")
        color = ROLE_COLORS.get(role, DEFAULT_COLOR)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2, fill=(*color, 40))

        # Role label
        label = f"{role[:3]} {el.get('order', '')}"
        draw.text((x1 + 4, y1 + 2), label, fill=color)

        # Rotation indicator
        rot = el.get("rotation", 0)
        if rot:
            draw.text((x1 + 4, y1 + 14), f"{rot}°", fill=color)

    # Title bar
    title_h = 28
    full = Image.new("RGB", (w, h + title_h), (30, 30, 30))
    full.paste(img, (0, title_h))
    d = ImageDraw.Draw(full)
    d.text((6, 6), title, fill=(220, 220, 220))
    return full


def make_legend():
    w, h = 200, len(ROLE_COLORS) * 22 + 10
    img = Image.new("RGB", (w, h), (245, 245, 240))
    draw = ImageDraw.Draw(img)
    for i, (role, color) in enumerate(ROLE_COLORS.items()):
        y = 5 + i * 22
        draw.rectangle([6, y, 20, y + 14], fill=color)
        draw.text((26, y), role, fill=(50, 50, 50))
    return img


data = json.load(open(RESULTS_FILE))

def wrap_text(text, max_chars=80):
    """Wrap text to max_chars per line."""
    words = text.split()
    lines, line = [], []
    for word in words:
        if sum(len(w) for w in line) + len(line) + len(word) > max_chars:
            lines.append(" ".join(line))
            line = [word]
        else:
            line.append(word)
    if line:
        lines.append(" ".join(line))
    return lines


def make_prompt_strip(lora_design, base_design, width):
    line_h = 16
    pad = 8

    lora_prompt = lora_design.get("final_image_prompt", lora_design.get("image_prompt", "")) if lora_design else ""
    base_prompt = base_design.get("final_image_prompt", base_design.get("image_prompt", "")) if base_design else ""

    half = width // 2
    lora_lines = ["[LoRA] " + lora_prompt[:300]] if lora_prompt else ["[LoRA] (no prompt)"]
    base_lines = ["[Base] " + base_prompt[:300]] if base_prompt else ["[Base] (no prompt)"]

    lora_wrapped = wrap_text(lora_lines[0], max_chars=half // 7)
    base_wrapped = wrap_text(base_lines[0], max_chars=half // 7)

    n_lines = max(len(lora_wrapped), len(base_wrapped))
    h = n_lines * line_h + pad * 2

    strip = Image.new("RGB", (width, h), (30, 30, 30))
    d = ImageDraw.Draw(strip)

    for j, line in enumerate(lora_wrapped):
        d.text((pad, pad + j * line_h), line, fill=(180, 220, 180))
    for j, line in enumerate(base_wrapped):
        d.text((half + pad, pad + j * line_h), line, fill=(180, 180, 220))

    return strip


for i, (inp, label) in enumerate(zip(INPUTS, LABELS)):
    cw = inp["canvas"]["width"]
    ch = inp["canvas"]["height"]

    lora_layout_run = data["lora"]["layout"][i] if i < len(data["lora"]["layout"]) else None
    base_layout_run = data["base"]["layout"][i] if i < len(data["base"]["layout"]) else None
    lora_design_run = data["lora"]["design"][i] if i < len(data["lora"]["design"]) else None
    base_design_run = data["base"]["design"][i] if i < len(data["base"]["design"]) else None

    lora_els = lora_layout_run["result"] if lora_layout_run and lora_layout_run.get("ok") else []
    base_els = base_layout_run["result"] if base_layout_run and base_layout_run.get("ok") else []
    lora_design = lora_design_run["result"] if lora_design_run and lora_design_run.get("ok") else {}
    base_design = base_design_run["result"] if base_design_run and base_design_run.get("ok") else {}

    lora_img = draw_layout(lora_els, cw, ch, "LoRA")
    base_img = draw_layout(base_els, cw, ch, "Base model")
    legend   = make_legend()

    gap = 20
    canvas_w = lora_img.width + gap + base_img.width + gap + legend.width
    canvas_h = max(lora_img.height, base_img.height, legend.height)

    prompt_strip = make_prompt_strip(lora_design, base_design, lora_img.width + gap + base_img.width)

    total_h = canvas_h + prompt_strip.height
    out = Image.new("RGB", (canvas_w, total_h), (200, 200, 200))
    out.paste(lora_img, (0, 0))
    out.paste(base_img, (lora_img.width + gap, 0))
    out.paste(legend,   (lora_img.width + gap + base_img.width + gap, 10))
    out.paste(prompt_strip, (0, canvas_h))

    path = OUT_DIR / f"input_{i+1}_{label.replace(' ', '_').replace('(', '').replace(')', '')}.png"
    out.save(path)
    print(f"Saved {path}")

print(f"\nAll done — open {OUT_DIR}")
