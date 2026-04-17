"""Offline test of visual-pick retrieval + thumbnail rendering (no VLM call).

Just verifies: structural filter -> diverse candidates -> contact sheet saved.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generation.layout_visual_retrieval import VisualLayoutRetriever
from generation.layout_thumbnail import (
    render_layout_thumbnail, compose_contact_sheet, save_image,
)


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
DESIGN = {"style_tags": ["japanese", "1970s", "lithograph", "bold", "travel"]}


def main():
    r = VisualLayoutRetriever("data/layout_index.jsonl")
    print(f"loaded {len(r)} templates")
    cands = r.select(MIDNIGHT_RAMEN, DESIGN, k=4)
    if not cands:
        print("NO CANDIDATES - plan B territory")
        return
    print(f"selected {len(cands)}")
    for i, c in enumerate(cands, 1):
        roles = [s["role"] for s in c["slots"]]
        print(f"  #{i} {c['id']} roles={roles} style={c['style_tags']} "
              f"shared={c.get('shared_tags', 0)} "
              f"text_pen={c['text_penalty']:.2f} style_ovlp={c['style_overlap']:.2f}")

    thumbs = [render_layout_thumbnail(c["layout"], c.get("canvas", {})) for c in cands]
    target_style = set(DESIGN.get("style_tags", []))
    tag_lines = [[t.upper() if t in target_style else t for t in c.get("style_tags", [])] for c in cands]
    sheet = compose_contact_sheet(thumbs, tag_lines=tag_lines)
    out = Path("/tmp/visual_pick_sheet.png")
    save_image(sheet, out)
    print(f"\nwrote {out} ({sheet.width}x{sheet.height})")


if __name__ == "__main__":
    main()
