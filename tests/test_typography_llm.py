"""Test typography LLM call in isolation — prints raw response so we can debug JSON parse errors.

Run from project root:
    python tests/test_typography_llm.py

Uses the same prompt/config as the pipeline's _stage_typography().
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utilities.start_models import load_env
load_env()

from utilities.config import (
    LLM_BASE_MODEL, LORA_LAYOUT, PROMPTS_DIR, FONTS_DIR,
    TYPOGRAPHY_TEMPERATURE, TYPOGRAPHY_MAX_TOKENS,
)
from utilities.llm_client import LLMClient

# --- Minimal poster context that exercises a few elements ---
POSTER_STYLE = "retro, vintage"
FONT_STYLE_TAGS = "serif, elegant"

ELEMENTS = [
    {"order": 0, "text": "SUMMER FESTIVAL", "role": "headline",  "bbox": [0.1, 0.05, 0.9, 0.2],  "color": [1.0, 1.0, 1.0, 1.0]},
    {"order": 1, "text": "July 12–14, 2025", "role": "subheading","bbox": [0.2, 0.22, 0.8, 0.30], "color": [0.9, 0.85, 0.7, 1.0]},
    {"order": 2, "text": "Join us for three days of music, art, and community in the heart of the city.", "role": "body", "bbox": [0.1, 0.32, 0.9, 0.50], "color": [0.95, 0.95, 0.95, 1.0]},
    {"order": 3, "text": "Get tickets now", "role": "tagline",    "bbox": [0.3, 0.55, 0.7, 0.62], "color": [1.0, 0.8, 0.2, 1.0]},
]

# --- Load prompt template ---
prompt_path = Path(PROMPTS_DIR) / "3_fonts_prompt.txt"
tmpl = prompt_path.read_text()
prompt = tmpl.replace("{poster_style}", POSTER_STYLE)
prompt = prompt.replace("{font_style_tags}", FONT_STYLE_TAGS)

# --- Load font info ---
font_info_path = Path(FONTS_DIR) / "font_info_cache.txt"
if font_info_path.exists():
    font_info = font_info_path.read_text()
    print(f"Font info: {len(font_info)} chars from cache")
else:
    print("WARNING: font_info_cache.txt not found — using placeholder")
    font_info = "Archivo Black, Open Sans, Playfair Display"

user_message = prompt + "\n\nFont library:\n" + font_info + "\n\n" + json.dumps({"elements": ELEMENTS}, indent=2)

print(f"\nPrompt length: {len(user_message)} chars")
print(f"Model: {LLM_BASE_MODEL}")
print(f"Temperature: {TYPOGRAPHY_TEMPERATURE}, max_tokens: {TYPOGRAPHY_MAX_TOKENS}")
font_lib_pos = user_message.find("Font library:")
print(f"\nFont library starts at char {font_lib_pos}")
print("\n=== FONT LIBRARY SECTION (first 300 chars) ===")
print(user_message[font_lib_pos:font_lib_pos+300])
print("=== END PREVIEW ===")
print("-" * 60)

client = LLMClient()

SYSTEM_PROMPT = "You are a typography expert. Select fonts for the poster elements provided. Output ONLY valid JSON."

response = client.generate(
    prompt=user_message,
    model=LORA_LAYOUT,
    system_prompt=SYSTEM_PROMPT,
    temperature=TYPOGRAPHY_TEMPERATURE,
    max_tokens=TYPOGRAPHY_MAX_TOKENS,
)

print(f"\n=== RAW RESPONSE ({len(response)} chars) ===\n")
print(response)
print("\n" + "=" * 60)

# Try to parse it the same way the pipeline does
from generation.design_layout_predictor import parse_elements_response
try:
    elements = parse_elements_response(response)
    print(f"\nParsed OK — {len(elements)} elements:")
    for e in elements:
        print(f"  order={e.get('order')} font={e.get('font',{}).get('family')} effects={list(e.get('effects',{}).keys())}")
except Exception as ex:
    print(f"\nPARSE FAILED: {ex}")
    # Show where the error is
    import re
    content = response.strip()
    if "```json" in content:
        content = content.split("```json")[1].split("```")[0].strip()
    elif "```" in content:
        content = content.split("```")[1].split("```")[0].strip()
    print(f"\nContent passed to json.loads ({len(content)} chars):")
    print(content)
