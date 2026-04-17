"""Show the few-shot prompt for a realistic mixed-role input.

Uses the "Midnight Ramen" example (headline + subheading + body + tagline) -
typical of real poster inputs, not a rare 4-headline edge case.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generation.layout_retrieval import LayoutRetriever
from generation.layout_prompt_builder import build_prompt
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
        # Note: training data has no "tagline" role — map to annotation or footer
        {"order": 3, "role": "footer", "text": "Open midnight to dawn",
         "word_count": 4, "chars_count": 21, "lines": 1},
    ],
}
DESIGN = {
    "style_tags": ["japanese", "1970s", "lithograph", "bold", "travel"],
}


def main():
    r = LayoutRetriever(config.LAYOUT_INDEX_PATH)
    templates = r.retrieve_top_k(
        MIDNIGHT_RAMEN, DESIGN, k=config.LAYOUT_FEWSHOT_K,
        sampling_temperature=config.LAYOUT_FEWSHOT_RETRIEVAL_TEMP, seed=0,
    )

    print(f"query: Midnight Ramen (4 elements, mixed roles)")
    print(f"  roles: {[e['role'] for e in MIDNIGHT_RAMEN['elements']]}")
    print(f"  word_counts: {[e['word_count'] for e in MIDNIGHT_RAMEN['elements']]}")
    print(f"  tags: {DESIGN['style_tags']}\n")

    if not templates:
        print("*** NO TEMPLATES RETURNED ***")
        return

    print(f"=== RETRIEVED {len(templates)} ===")
    for i, t in enumerate(templates, 1):
        print(f"\n#{i} {t['id']}  score={t['score']:.3f}  tags={t['style_tags']}")
        for el in t["layout"]:
            print(f"   role={el['role']:<11} bbox={el['bbox']}  rot={el.get('rotation', 0)}  align={el.get('alignment', '-')}")

    print("\n=== PROMPT (first 3000 chars) ===")
    prompt = build_prompt(config.LAYOUT_FEWSHOT_PROMPT, templates, MIDNIGHT_RAMEN, DESIGN)
    print(prompt[:3000] + ("..." if len(prompt) > 3000 else ""))
    print(f"\n[total chars: {len(prompt)}]")


if __name__ == "__main__":
    main()
