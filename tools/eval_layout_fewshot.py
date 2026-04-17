"""Evaluate the few-shot layout predictor against held-out training records.

Samples N records from the layout index, runs retrieval (excluding the sampled
record itself), calls the few-shot predictor against the configured A3B
endpoint, and compares the generated bboxes to the ground truth.

Metrics:
    - JSON validity rate
    - Element-count match rate
    - Role composition match rate
    - Bbox IoU per matched slot (order-aligned)
    - Wall-clock per call

Usage:
    python tools/eval_layout_fewshot.py --n 50 --seed 42
"""
import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generation.fewshot_layout_predictor import FewShotLayoutPredictor
from utilities import config


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _poster_json_from_entry(entry):
    return {
        "canvas": entry.get("canvas", {}),
        "elements": [
            {
                "order": s["order"], "role": s["role"],
                "word_count": s["word_count"],
                "chars_count": s["chars_count"],
                "lines": s["lines"],
                "text": "x" * s["chars_count"],
            }
            for s in entry["slots"]
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/eval_layout_fewshot.jsonl")
    args = ap.parse_args()

    index_path = Path(config.LAYOUT_INDEX_PATH)
    entries = [json.loads(l) for l in index_path.open() if l.strip()]
    random.Random(args.seed).shuffle(entries)
    sample = entries[:args.n]

    predictor = FewShotLayoutPredictor(
        endpoint=config.LAYOUT_FEWSHOT_ENDPOINT,
        model=config.LAYOUT_FEWSHOT_MODEL,
        index_path=index_path,
        prompt_path=config.LAYOUT_FEWSHOT_PROMPT,
        k=config.LAYOUT_FEWSHOT_K,
        temperature=config.LAYOUT_TEMPERATURE,
        top_p=config.LAYOUT_TOP_P,
        max_tokens=config.LAYOUT_MAX_TOKENS,
    )
    # Exclude the sampled record from its own retrieval.
    predictor.retriever._entries = [e for e in predictor.retriever._entries]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fout = open(args.out, "w")

    valid_json = 0
    count_matches = 0
    role_matches = 0
    ious = []
    latencies = []

    for i, entry in enumerate(sample):
        poster_json = _poster_json_from_entry(entry)
        design = {"style_tags": entry.get("style_tags", [])}
        gt = entry["layout"]

        # Leave-one-out: temporarily drop this id from the retriever
        all_entries = predictor.retriever._entries
        predictor.retriever._entries = [e for e in all_entries if e.get("id") != entry["id"]]

        t0 = time.time()
        try:
            pred_elements = predictor.predict_layout(poster_json, design)
            elapsed = time.time() - t0
            valid_json += 1
        except Exception as e:
            print(f"[{i+1}/{args.n}] {entry['id']}: ERROR {e}")
            predictor.retriever._entries = all_entries
            continue
        finally:
            predictor.retriever._entries = all_entries

        latencies.append(elapsed)
        count_ok = len(pred_elements) == len(gt)
        if count_ok:
            count_matches += 1
        pairs = min(len(pred_elements), len(gt))
        role_ok = all(pred_elements[j].get("role") == gt[j].get("role")
                      for j in range(pairs))
        if role_ok:
            role_matches += 1
        per_slot_iou = [_iou(pred_elements[j]["bbox"], gt[j]["bbox"])
                        for j in range(pairs) if "bbox" in pred_elements[j]]
        if per_slot_iou:
            ious.extend(per_slot_iou)

        fout.write(json.dumps({
            "id": entry["id"], "elapsed": elapsed,
            "count_ok": count_ok, "role_ok": role_ok,
            "mean_iou": statistics.mean(per_slot_iou) if per_slot_iou else 0.0,
            "pred": pred_elements, "gt": gt,
        }) + "\n")
        print(f"[{i+1}/{args.n}] {entry['id']}: {elapsed:.1f}s count={count_ok} role={role_ok} "
              f"meanIoU={statistics.mean(per_slot_iou) if per_slot_iou else 0:.2f}")

    fout.close()

    n_ok = valid_json
    print(f"\n=== eval summary (n={args.n}) ===")
    print(f"  valid JSON:      {n_ok}/{args.n} ({100*n_ok/args.n:.1f}%)")
    print(f"  count match:     {count_matches}/{n_ok} ({100*count_matches/max(1,n_ok):.1f}%)")
    print(f"  role match:      {role_matches}/{n_ok} ({100*role_matches/max(1,n_ok):.1f}%)")
    if ious:
        print(f"  mean bbox IoU:   {statistics.mean(ious):.3f}")
        print(f"  median bbox IoU: {statistics.median(ious):.3f}")
    if latencies:
        print(f"  mean latency:    {statistics.mean(latencies):.2f}s")
        print(f"  median latency:  {statistics.median(latencies):.2f}s")


if __name__ == "__main__":
    main()
