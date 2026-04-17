"""End-to-end live test of the visual-pick predictor.

Requires A3B running at LAYOUT_VISUAL_PICK_ENDPOINT. Runs one retrieval +
one multimodal VLM ranking call, prints the ranking and produces per-variant
resized layouts. Saves debug artifacts (contact sheet, prompt, result) to
/tmp/visual_pick_debug/.
"""
import json
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generation.visual_pick_layout_predictor import VisualPickLayoutPredictor
from utilities import config


MIDNIGHT_RAMEN = {
    "canvas": {"width": 1000, "height": 1400},
    "elements": [
        {"order": 0, "role": "headline", "text": "Midnight Ramen",
         "word_count": 2, "chars_count": 14, "lines": 1},
        {"order": 1, "role": "subheading", "text": "Shinjuku Golden Gai",
         "word_count": 3, "chars_count": 19, "lines": 1},
        {"order": 2, "role": "body",
         "text": "Eight seats. One chef. No reservations. A bowl of tonkotsu "
                 "that has been simmering for 72 hours.",
         "word_count": 17, "chars_count": 97, "lines": 2},
        {"order": 3, "role": "footer", "text": "Open midnight to dawn",
         "word_count": 4, "chars_count": 21, "lines": 1},
    ],
}
DESIGN = {
    "style_tags": ["japanese", "1970s", "lithograph", "bold", "travel"],
    "font_style_tags": "bold; condensed; hand-cut feel",
}


def main():
    predictor = VisualPickLayoutPredictor(
        endpoint=config.LAYOUT_VISUAL_PICK_ENDPOINT,
        model=config.LAYOUT_VISUAL_PICK_MODEL,
        index_path=config.LAYOUT_INDEX_PATH,
        prompt_path=config.LAYOUT_VISUAL_PICK_PROMPT,
        k=config.LAYOUT_VISUAL_PICK_K,
        debug_dump_dir=Path("/tmp/visual_pick_debug"),
    )
    print(f"endpoint: {config.LAYOUT_VISUAL_PICK_ENDPOINT}")
    print(f"model:    {config.LAYOUT_VISUAL_PICK_MODEL}")
    print(f"index:    {len(predictor.retriever)} templates\n")

    t0 = time.time()
    layouts = predictor.predict_layouts_for_variants(MIDNIGHT_RAMEN, DESIGN, num_variants=3)
    elapsed = time.time() - t0

    if layouts is None:
        print("NO CANDIDATES (Plan B needed)")
        return

    print(f"=== {elapsed:.1f}s for 3 variants ===\n")
    for v, layout in enumerate(layouts):
        print(f"--- variant {v} ({len(layout)} elements) ---")
        for el in layout:
            print(f"  {el.get('role', '?'):<11} bbox={el.get('bbox')} "
                  f"align={el.get('alignment', '-')} rot={el.get('rotation', 0)}")
        print()

    dump = Path("/tmp/visual_pick_debug")
    print(f"debug artifacts in {dump}:")
    for p in sorted(dump.glob("*")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
