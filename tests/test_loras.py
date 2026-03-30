#!/usr/bin/env python3
"""Quick LoRA comparison test — runs 5 design + 5 layout calls each with and without LoRA.

Usage:
    python tests/test_loras.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utilities.start_models import load_env
load_env()

from utilities.config import VLLM_BASE_MODEL, LORA_IMAGE_PROMPT, LORA_LAYOUT
from utilities.llm_client import LLMClient
from generation.design_layout_predictor import DesignPredictor, LayoutPredictor

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"

# Sample poster inputs for design stage
DESIGN_INPUTS = [
    {
        # Dense: 5 elements, portrait, lots of text
        "canvas": {"width": 1080, "height": 1350, "orientation": "portrait"},
        "style": {"poster_style": ["Bauhaus"], "design_context": "Bold geometric shapes, primary colours"},
        "background_description": "A minimal geometric composition with red and black shapes",
        "elements": [
            {"order": 0, "role": "headline", "text": "Form Follows Function", "word_count": 3, "chars_count": 21, "lines": 1},
            {"order": 1, "role": "subheading", "text": "A century of modern design", "word_count": 5, "chars_count": 26, "lines": 1},
            {"order": 2, "role": "body", "text": "The Bauhaus school changed everything. From furniture to typography, its influence still shapes how we see the world today.", "word_count": 21, "chars_count": 121, "lines": 3},
            {"order": 3, "role": "tagline", "text": "Design is thinking made visual", "word_count": 5, "chars_count": 30, "lines": 1},
            {"order": 4, "role": "body", "text": "Opening night: 14 March 2026 — Gallery One", "word_count": 7, "chars_count": 42, "lines": 1},
        ],
    },
    {
        # Minimal: 2 elements, square canvas
        "canvas": {"width": 1080, "height": 1080, "orientation": "square"},
        "style": {"poster_style": ["Art Deco"], "design_context": "Gilded luxury, symmetry, geometric ornament"},
        "background_description": "Ornate gold and black art deco pattern with fan motifs",
        "elements": [
            {"order": 0, "role": "headline", "text": "The Grand Gala", "word_count": 3, "chars_count": 14, "lines": 1},
            {"order": 1, "role": "tagline", "text": "One night only", "word_count": 3, "chars_count": 14, "lines": 1},
        ],
    },
    {
        # 4 elements, tall portrait, mixed short/long text
        "canvas": {"width": 594, "height": 841, "orientation": "portrait"},
        "style": {"poster_style": ["WPA"], "design_context": "Flat colour, strong silhouettes, national parks"},
        "background_description": "Mountain landscape at dusk with pine trees in silhouette",
        "elements": [
            {"order": 0, "role": "headline", "text": "Explore the Wilderness", "word_count": 3, "chars_count": 22, "lines": 1},
            {"order": 1, "role": "subheading", "text": "Twenty national parks. One summer.", "word_count": 5, "chars_count": 34, "lines": 1},
            {"order": 2, "role": "body", "text": "Guided tours available May through September. Book early to secure your place on the trail.", "word_count": 15, "chars_count": 91, "lines": 2},
            {"order": 3, "role": "tagline", "text": "National Parks Service", "word_count": 3, "chars_count": 22, "lines": 1},
        ],
    },
    {
        # Wide landscape, 3 elements
        "canvas": {"width": 1920, "height": 1080, "orientation": "landscape"},
        "style": {"poster_style": ["Swiss International"], "design_context": "Grid, clean white space, strong typographic hierarchy"},
        "background_description": "Clean white background with a single red horizontal bar across the middle",
        "elements": [
            {"order": 0, "role": "headline", "text": "Typographic Order", "word_count": 2, "chars_count": 17, "lines": 1},
            {"order": 1, "role": "body", "text": "International Design Conference, Zurich 2026", "word_count": 5, "chars_count": 44, "lines": 1},
            {"order": 2, "role": "body", "text": "15–17 October", "word_count": 2, "chars_count": 13, "lines": 1},
        ],
    },
    {
        # 5 elements, Instagram portrait, energetic copy
        "canvas": {"width": 1080, "height": 1350, "orientation": "portrait"},
        "style": {"poster_style": ["Psychedelic"], "design_context": "Swirling colours, hand-lettering, 1960s energy"},
        "background_description": "Swirling rainbow vortex with organic flowing shapes",
        "elements": [
            {"order": 0, "role": "headline", "text": "Summer of Love", "word_count": 3, "chars_count": 14, "lines": 1},
            {"order": 1, "role": "subheading", "text": "Free concert in the park", "word_count": 5, "chars_count": 24, "lines": 1},
            {"order": 2, "role": "body", "text": "Three stages. Twelve bands. All weekend long. Bring your friends, your blankets, and your spirit.", "word_count": 16, "chars_count": 96, "lines": 2},
            {"order": 3, "role": "body", "text": "Saturday 21 June — Doors open at noon", "word_count": 7, "chars_count": 37, "lines": 1},
            {"order": 4, "role": "tagline", "text": "Peace. Music. Love.", "word_count": 3, "chars_count": 19, "lines": 1},
        ],
    },
]


def run_design_tests(client, model_name, label):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    predictor = DesignPredictor(client=client, prompts_dir=PROMPTS_DIR, model=model_name)
    print(f"\n{'='*60}")
    print(f"DESIGN — {label} (model: {model_name})")
    print('='*60)

    def run_one(i, poster_input):
        t0 = time.time()
        try:
            result = predictor.predict_design(poster_input)
            elapsed = time.time() - t0
            print(f"  [{i+1}] OK ({elapsed:.1f}s) — keys: {list(result.keys())}")
            return i, {"ok": True, "result": result, "elapsed": elapsed}
        except Exception as e:
            elapsed = time.time() - t0
            print(f"  [{i+1}] FAIL ({elapsed:.1f}s) — {e}")
            return i, {"ok": False, "error": str(e), "elapsed": elapsed}

    results = [None] * len(DESIGN_INPUTS)
    with ThreadPoolExecutor(max_workers=len(DESIGN_INPUTS)) as ex:
        futures = {ex.submit(run_one, i, inp): i for i, inp in enumerate(DESIGN_INPUTS)}
        for f in as_completed(futures):
            i, result = f.result()
            results[i] = result
    return results


def run_layout_tests(client, model_name, label, design_results):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    predictor = LayoutPredictor(client=client, prompts_dir=PROMPTS_DIR, model=model_name)
    print(f"\n{'='*60}")
    print(f"LAYOUT — {label} (model: {model_name})")
    print('='*60)

    def run_one(i, poster_input, design_run):
        if not design_run["ok"]:
            print(f"  [{i+1}] SKIP — design failed")
            return i, {"ok": False, "error": "design failed"}
        t0 = time.time()
        try:
            layout = predictor.predict_layout(poster_input, design_run["result"])
            elapsed = time.time() - t0
            print(f"  [{i+1}] OK ({elapsed:.1f}s) — {len(layout)} elements")
            return i, {"ok": True, "result": layout, "elapsed": elapsed}
        except Exception as e:
            elapsed = time.time() - t0
            print(f"  [{i+1}] FAIL ({elapsed:.1f}s) — {e}")
            return i, {"ok": False, "error": str(e), "elapsed": elapsed}

    results = [None] * len(DESIGN_INPUTS)
    with ThreadPoolExecutor(max_workers=len(DESIGN_INPUTS)) as ex:
        futures = {ex.submit(run_one, i, inp, design_results[i]): i for i, inp in enumerate(DESIGN_INPUTS)}
        for f in as_completed(futures):
            i, result = f.result()
            results[i] = result
    return results


def summarise(label, design_results, layout_results):
    d_ok = sum(1 for r in design_results if r["ok"])
    l_ok = sum(1 for r in layout_results if r["ok"])
    d_avg = sum(r["elapsed"] for r in design_results) / len(design_results)
    l_avg = sum(r["elapsed"] for r in layout_results if r.get("elapsed")) / max(1, sum(1 for r in layout_results if r.get("elapsed")))
    print(f"\n  {label}: design {d_ok}/5 OK (avg {d_avg:.1f}s), layout {l_ok}/5 OK (avg {l_avg:.1f}s)")


if __name__ == "__main__":
    client = LLMClient()

    print("\nRunning LoRA comparison test...")
    print(f"  Base model:    {VLLM_BASE_MODEL}")
    print(f"  Design LoRA:   {LORA_IMAGE_PROMPT}")
    print(f"  Layout LoRA:   {LORA_LAYOUT}")

    # With LoRA
    lora_design = run_design_tests(client, LORA_IMAGE_PROMPT, "WITH LoRA")
    lora_layout = run_layout_tests(client, LORA_LAYOUT, "WITH LoRA", lora_design)

    # Without LoRA (base model)
    base_design = run_design_tests(client, VLLM_BASE_MODEL, "BASE MODEL")
    base_layout = run_layout_tests(client, VLLM_BASE_MODEL, "BASE MODEL", base_design)

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    summarise("LoRA   ", lora_design, lora_layout)
    summarise("Base   ", base_design, base_layout)

    # Save full results
    out = Path(__file__).parent / "lora_test_results.json"
    out.write_text(json.dumps({
        "lora": {"design": lora_design, "layout": lora_layout},
        "base": {"design": base_design, "layout": base_layout},
    }, indent=2, default=str))
    print(f"\nFull results saved to {out}")
