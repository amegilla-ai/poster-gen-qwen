"""Quick end-to-end test of the few-shot layout predictor on one held-out record."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generation.fewshot_layout_predictor import FewShotLayoutPredictor
from utilities import config


def main():
    with open(config.LAYOUT_INDEX_PATH) as f:
        entries = [json.loads(l) for l in f]

    q = entries[0]
    poster_json = {
        "canvas": q["canvas"],
        "elements": [dict(s, text="x" * s["chars_count"]) for s in q["slots"]],
    }
    design = {"style_tags": q["style_tags"]}

    p = FewShotLayoutPredictor(
        endpoint=config.LAYOUT_FEWSHOT_ENDPOINT,
        model=config.LAYOUT_FEWSHOT_MODEL,
        index_path=config.LAYOUT_INDEX_PATH,
        prompt_path=config.LAYOUT_FEWSHOT_PROMPT,
        k=4, temperature=0.3, max_tokens=2000,
    )
    p.retriever._entries = [e for e in p.retriever._entries if e["id"] != q["id"]]

    print(f"query: {q['id']} ({q['element_count']} elements, tags={q['style_tags']})")
    print(f"endpoint: {config.LAYOUT_FEWSHOT_ENDPOINT}")

    t0 = time.time()
    result = p.predict_layout(poster_json, design)
    elapsed = time.time() - t0

    print(f"\n=== PREDICTED ({elapsed:.1f}s) ===")
    print(json.dumps(result, indent=2))
    print(f"\n=== GROUND TRUTH ===")
    print(json.dumps(q["layout"], indent=2))


if __name__ == "__main__":
    main()
