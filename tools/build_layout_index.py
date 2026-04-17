"""Build a compact retrieval index over layout training examples.

Reads the LoRA-2 training JSONL (input + output per record), extracts the fields
we need for text-shape retrieval, and writes a flat JSONL index that the
FewShotLayoutPredictor loads at startup.

Usage:
    python tools/build_layout_index.py \
        --src /home/haidij/Projects/poster-train/training/lora2_layout_training.jsonl \
        --dst data/layout_index.jsonl
"""
import argparse
import json
import re
import sys
from pathlib import Path


# Strip "_style" suffix for these specific tags where the bare form is clearly intended
STYLE_SUFFIX_STRIP = {"animation_style", "cartoon_style", "graphic_style"}


def normalize_tag(t: str) -> str:
    if not t:
        return t
    t = t.strip().lower()
    # Replace separators with underscore
    t = re.sub(r"[\s\-]+", "_", t)
    # Collapse multiple underscores
    t = re.sub(r"_+", "_", t)
    if t in STYLE_SUFFIX_STRIP:
        t = t[: -len("_style")]
    return t


def build_index(src_path: Path, dst_path: Path) -> int:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0
    seen_ids = set()
    with src_path.open() as fin, dst_path.open("w") as fout:
        for line_no, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"skip line {line_no}: {e}", file=sys.stderr)
                skipped += 1
                continue

            inp = rec.get("input", {})
            out = rec.get("output", {})
            in_elements = inp.get("elements", [])
            out_elements = out.get("elements", [])

            if not in_elements or not out_elements:
                skipped += 1
                continue

            rid = rec.get("image", f"rec_{line_no}")
            if rid in seen_ids:
                skipped += 1
                continue
            seen_ids.add(rid)

            raw_tags = inp.get("design", {}).get("style_tags", []) or []
            entry = {
                "id": rid,
                "canvas": inp.get("canvas", {}),
                "style_tags": [normalize_tag(t) for t in raw_tags if t],
                "element_count": len(in_elements),
                "slots": [
                    {
                        "order": e.get("order", i),
                        "role": e.get("role", "body"),
                        "word_count": e.get("word_count", 0),
                        "chars_count": e.get("chars_count", 0),
                        "lines": e.get("lines", 1),
                    }
                    for i, e in enumerate(in_elements)
                ],
                "totals": {
                    "total_words": inp.get("total_words", 0),
                    "total_lines": inp.get("total_lines", 0),
                    "total_chars": inp.get("total_chars", 0),
                },
                "layout": out_elements,
            }
            fout.write(json.dumps(entry, separators=(",", ":")) + "\n")
            written += 1
    return written, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/haidij/Projects/poster-train/training/lora2_layout_training.jsonl")
    ap.add_argument("--dst", default="data/layout_index.jsonl")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    if not src.exists():
        print(f"source not found: {src}", file=sys.stderr)
        sys.exit(1)

    written, skipped = build_index(src, dst)
    print(f"wrote {written} entries to {dst} (skipped {skipped})")


if __name__ == "__main__":
    main()
