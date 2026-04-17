"""Diagnose retrieval behavior: for each query, show sub-score breakdown of the top-N.

Pick a few diverse query records from the index, run retrieval with LOO, and
dump text_fit / role_match / style_overlap for the top-N candidates so we can
see where the signal is (and isn't).

Usage:
    python3 tools/diagnose_retrieval.py --n 10 --top 6
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generation.layout_retrieval import (
    LayoutRetriever, _text_fit, _role_match, _style_overlap,
)


def _slots_from_entry(entry):
    return entry["slots"]


def dump(retriever, query_entry, top_n):
    in_slots = _slots_from_entry(query_entry)
    in_style = query_entry["style_tags"]
    qid = query_entry["id"]

    rows = []
    for t in retriever._entries:
        if t.get("id") == qid:
            continue
        if t.get("element_count") != query_entry["element_count"]:
            continue
        tf = _text_fit(in_slots, t.get("slots", []))
        rm = _role_match(in_slots, t.get("slots", []))
        so = _style_overlap(in_style, t.get("style_tags", []))
        score = retriever.w_text * tf + retriever.w_role * rm + retriever.w_style * so
        rows.append((score, tf, rm, so, t))
    rows.sort(key=lambda r: r[0], reverse=True)

    print(f"\n=== QUERY: {qid} ({query_entry['element_count']} elems, tags={query_entry['style_tags']}) ===")
    print(f"{'rank':<4} {'score':>6} {'text':>6} {'role':>6} {'style':>6}  id / tags")
    for i, (s, tf, rm, so, t) in enumerate(rows[:top_n], 1):
        print(f"{i:<4} {s:>6.3f} {tf:>6.3f} {rm:>6.3f} {so:>6.3f}  {t['id']}  {t['style_tags']}")

    # distribution summary across ALL same-count candidates
    if rows:
        import statistics
        tfs = [r[1] for r in rows]
        rms = [r[2] for r in rows]
        sos = [r[3] for r in rows]
        def rng(v):
            return f"min={min(v):.2f} med={statistics.median(v):.2f} max={max(v):.2f} std={statistics.pstdev(v):.3f}"
        print(f"  distribution over {len(rows)} same-count candidates:")
        print(f"    text_fit:   {rng(tfs)}")
        print(f"    role_match: {rng(rms)}")
        print(f"    style:      {rng(sos)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/layout_index.jsonl")
    ap.add_argument("--n", type=int, default=5, help="number of query examples")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    retriever = LayoutRetriever(args.index)
    print(f"loaded {len(retriever)} templates")
    print(f"weights: text={retriever.w_text} role={retriever.w_role} style={retriever.w_style}")

    # Pick diverse queries: different element counts, different style families
    import random
    rng = random.Random(args.seed)
    picks = []
    seen_counts = set()
    shuffled = list(retriever._entries)
    rng.shuffle(shuffled)
    for e in shuffled:
        c = e["element_count"]
        if c in seen_counts and len(picks) < args.n:
            continue
        seen_counts.add(c)
        picks.append(e)
        if len(picks) >= args.n:
            break

    for q in picks:
        dump(retriever, q, args.top)


if __name__ == "__main__":
    main()
