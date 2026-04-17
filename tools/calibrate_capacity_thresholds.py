"""One-off: compute per-role bbox capacity distributions from the layout index.

Reads data/layout_index.jsonl, for each role prints percentiles of:
  - bbox_area / chars_count  (area per character)
  - bbox_height / lines       (height per line)

Output is used to fill the pass-4 bbox-fallback thresholds in
layout_visual_retrieval.py. Does not run in the pipeline.

Usage:
    python tools/calibrate_capacity_thresholds.py [--index data/layout_index.jsonl]
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/layout_index.jsonl")
    args = ap.parse_args()

    area_per_char = defaultdict(list)
    height_per_line = defaultdict(list)

    with Path(args.index).open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            for el in entry.get("layout", []):
                role = el.get("role", "body")
                bb = el.get("bbox")
                if not bb or len(bb) != 4:
                    continue
                w = max(0, bb[2] - bb[0])
                h = max(0, bb[3] - bb[1])
                area = w * h
                chars = el.get("chars_count", 0) or 0
                lines = el.get("lines", 1) or 1
                if chars > 0 and area > 0:
                    area_per_char[role].append(area / chars)
                if lines > 0 and h > 0:
                    height_per_line[role].append(h / lines)

    def _pcts(values):
        if not values:
            return None
        s = sorted(values)
        n = len(s)
        def at(p):
            i = max(0, min(n - 1, int(round(p * (n - 1)))))
            return s[i]
        return {
            "n": n,
            "p10": at(0.10),
            "p25": at(0.25),
            "p50": at(0.50),
            "p75": at(0.75),
            "mean": statistics.mean(s),
        }

    roles = sorted(set(area_per_char) | set(height_per_line))
    print(f"{'role':16s}  {'stat':16s}  n      p10       p25       p50       p75       mean")
    print("-" * 90)
    for role in roles:
        a = _pcts(area_per_char.get(role, []))
        h = _pcts(height_per_line.get(role, []))
        if a:
            print(f"{role:16s}  {'area/char':16s}  {a['n']:<6d} {a['p10']:<9.1f} {a['p25']:<9.1f} {a['p50']:<9.1f} {a['p75']:<9.1f} {a['mean']:<9.1f}")
        if h:
            print(f"{role:16s}  {'height/line':16s}  {h['n']:<6d} {h['p10']:<9.1f} {h['p25']:<9.1f} {h['p50']:<9.1f} {h['p75']:<9.1f} {h['mean']:<9.1f}")

    print()
    print("Suggested pass-4 thresholds (p25 of area/char, p25 of height/line):")
    for role in roles:
        a = _pcts(area_per_char.get(role, []))
        h = _pcts(height_per_line.get(role, []))
        apc = f"{a['p25']:.0f}" if a else "n/a"
        mhl = f"{h['p25']:.0f}" if h else "n/a"
        print(f"  {role:16s}  area_per_char={apc:<6s}  min_height_per_line={mhl}")


if __name__ == "__main__":
    main()
