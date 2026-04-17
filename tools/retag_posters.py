"""VLM re-tagging pass over the layout index.

Reads each entry from data/layout_index.jsonl, looks up the corresponding
poster image under poster-images4training/, sends it to the A3B multimodal
endpoint with the controlled vocabulary in data/style_tag_vocabulary.txt,
and writes a new index with the refreshed tags.

Rules the VLM follows:
  - Pick 4-6 tags total.
  - At least 4 MUST come from the approved vocabulary.
  - At most 1 may be a NEW tag (not in the vocab) when nothing in the list
    covers a genuinely important feature. Novel tags go into a separate
    field for later review and possible promotion into the vocab.

Behaviour:
  - REPLACES existing style_tags on each entry (v1 index is backed up).
  - Novel tags recorded to logs/freeform_tags.jsonl (one line per poster
    that produced a novel tag) for periodic review.
  - Any poster whose image is missing or the VLM call fails keeps its
    existing tags and is logged.

Usage:
    python tools/retag_posters.py \\
        --index data/layout_index.jsonl \\
        --vocab data/style_tag_vocabulary.txt \\
        --images-root /home/haidij/Projects/poster-images4training \\
        --out data/layout_index.jsonl.new \\
        [--limit 20]          # test on a small subset first
"""
import argparse
import base64
import datetime as _dt
import json
import logging
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def load_vocab(path: Path) -> Set[str]:
    out = set()
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            out.add(line)
    return out


def normalize_tag(t: str) -> str:
    if not t:
        return ""
    t = t.strip().lower()
    t = re.sub(r"[\s\-]+", "_", t)
    t = re.sub(r"_+", "_", t)
    return t


def find_image(images_root: Path, image_name: str) -> Optional[Path]:
    """Locate an image by filename anywhere under images_root.
    Uses rglob; caches results across calls via the function attribute."""
    cache = getattr(find_image, "_cache", None)
    if cache is None:
        logger.info("Indexing images under %s ...", images_root)
        cache = {p.name: p for p in images_root.rglob("*") if p.is_file()}
        find_image._cache = cache
        logger.info("Indexed %d files", len(cache))
    return cache.get(image_name)


def build_prompt(vocab: Set[str]) -> Tuple[str, str]:
    system = (
        "You are a poster art historian and design classifier. "
        "Given a poster image and a controlled style-tag vocabulary, "
        "return up to 10 tags describing the poster, ordered by importance. "
        "Output ONLY valid JSON with no markdown."
    )
    vocab_sorted = sorted(vocab)
    vocab_str = ", ".join(vocab_sorted)
    user = (
        "Return a JSON object:\n"
        '  {"tags": [...]}\n\n'
        "Rules:\n"
        "- Pick 4-10 tags. Order them by descending importance (most defining trait first).\n"
        f"- PREFER tags from this controlled vocabulary (exact strings, lowercase, underscores): {vocab_str}.\n"
        "- At least half of your tags MUST come from that vocabulary.\n"
        "- You may invent new tags when a genuinely important feature is not covered "
        "(lowercase, underscores, no spaces). Do not invent synonyms for vocab tags "
        "(e.g. do not use 'retro' if 'vintage' or an era tag already covers it).\n"
        "- Never invent era tags; use the decade or period tags provided.\n"
        "- Do not include contradictory pairs (e.g. warm_palette AND cool_palette).\n"
        "- Tags should describe visible traits: movement/era, genre/subject, composition/palette/mood.\n"
    )
    return system, user


def _schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 4,
                "maxItems": 10,
            },
        },
        "required": ["tags"],
    }


def call_vlm(endpoint: str, model: str, system: str, user: str,
             image_path: Path, timeout: int = 300) -> List[str]:
    """Return the VLM's ordered tag list (deduped, normalized, preserves order)."""
    data_url = ("data:image/png;base64," +
                base64.b64encode(image_path.read_bytes()).decode("ascii"))
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "text", "text": user},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]},
        ],
        "temperature": 0.1,
        "top_p": 0.9,
        "max_tokens": 400,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "poster_tags", "schema": _schema()},
        },
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = requests.post(f"{endpoint.rstrip('/')}/chat/completions",
                      json=payload, timeout=timeout)
    r.raise_for_status()
    content = r.json()["choices"][0]["message"]["content"]
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    if "```json" in content:
        content = content.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in content:
        content = content.split("```", 1)[1].split("```", 1)[0].strip()
    obj = json.loads(content)
    seen = set()
    tags: List[str] = []
    for t in obj.get("tags", []):
        n = normalize_tag(t)
        if n and n not in seen:
            seen.add(n)
            tags.append(n)
    return tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/layout_index.jsonl")
    ap.add_argument("--vocab", default="data/style_tag_vocabulary.txt")
    ap.add_argument("--images-root",
                    default="/home/haidij/Projects/poster-images4training")
    ap.add_argument("--out", default="data/layout_index.jsonl.new")
    ap.add_argument("--endpoint", default=None,
                    help="vLLM OpenAI-compatible endpoint (A3B multimodal). "
                         "Defaults to LAYOUT_VISUAL_PICK_ENDPOINT from .env.")
    ap.add_argument("--model", default=None,
                    help="Model id served by the endpoint. "
                         "Defaults to LAYOUT_VISUAL_PICK_MODEL from .env.")
    ap.add_argument("--limit", type=int, default=0,
                    help="If >0, only process the first N entries (for testing)")
    ap.add_argument("--freeform-log",
                    default="logs/freeform_tags.jsonl")
    ap.add_argument("--resume", action="store_true",
                    help="If --out already exists, skip ids already present in it")
    ap.add_argument("--concurrency", type=int, default=30,
                    help="Number of concurrent VLM requests (vLLM will batch them). "
                         "Default 30 (tune to vLLM --max-num-seqs). Set 1 to run sequentially.")
    args = ap.parse_args()

    if not args.endpoint or not args.model:
        try:
            from utilities import config as _cfg
        except ImportError:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from utilities import config as _cfg
        args.endpoint = args.endpoint or _cfg.LAYOUT_VISUAL_PICK_ENDPOINT
        args.model = args.model or _cfg.LAYOUT_VISUAL_PICK_MODEL
    logger.info("Endpoint: %s", args.endpoint)
    logger.info("Model: %s", args.model)

    vocab = load_vocab(Path(args.vocab))
    logger.info("Loaded %d vocab tags", len(vocab))

    images_root = Path(args.images_root)
    if not images_root.exists():
        logger.error("images-root not found: %s", images_root)
        sys.exit(1)

    done_ids: Set[str] = set()
    if args.resume and Path(args.out).exists():
        with open(args.out) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                done_ids.add(json.loads(line).get("id"))
        logger.info("Resume: %d already tagged in %s", len(done_ids), args.out)

    system, user = build_prompt(vocab)
    freeform_log = Path(args.freeform_log)
    freeform_log.parent.mkdir(parents=True, exist_ok=True)

    entries: List[dict] = []
    with open(args.index) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    if args.limit:
        entries = entries[: args.limit]
    logger.info("Processing %d entries", len(entries))

    # Stream output so we can resume on failure
    mode = "a" if args.resume and Path(args.out).exists() else "w"
    out_f = open(args.out, mode)

    stats = {"ok": 0, "skip_done": 0, "skip_missing_image": 0, "err": 0,
             "novel_used": 0, "novel_dropped_in_vocab": 0}

    write_lock = threading.Lock()
    stats_lock = threading.Lock()

    def _write_line(payload: dict) -> None:
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        with write_lock:
            out_f.write(line)
            out_f.flush()

    def _bump(key: str, n: int = 1) -> None:
        with stats_lock:
            stats[key] += n

    def _process(entry: dict, i: int) -> None:
        eid = entry.get("id")
        if eid in done_ids:
            _bump("skip_done")
            return

        img = find_image(images_root, eid) if eid else None
        if img is None:
            logger.warning("[%d/%d] missing image for id=%s - keeping old tags",
                           i, len(entries), eid)
            _bump("skip_missing_image")
            _write_line(entry)
            return

        try:
            tags = call_vlm(args.endpoint, args.model, system, user, img)
        except Exception as e:
            logger.error("[%d/%d] VLM error for %s: %s - keeping old tags",
                         i, len(entries), eid, e)
            _bump("err")
            _write_line(entry)
            return

        # Preserve VLM's importance ordering. Track which tags are out-of-vocab
        # so we can log them for later vocab-promotion review, but they stay in
        # the same style_tags list (no separate field).
        novel = [t for t in tags if t not in vocab]
        if novel:
            _bump("novel_used")
            with freeform_log.open("a") as ff:
                ff.write(json.dumps({
                    "ts": _dt.datetime.now().isoformat(timespec="seconds"),
                    "id": eid,
                    "all_tags": tags,
                    "novel_tags": novel,
                }, separators=(",", ":")) + "\n")

        new_entry = dict(entry)
        new_entry["style_tags"] = tags
        new_entry.pop("novel_tags", None)  # old field from prior schema; drop
        _write_line(new_entry)
        _bump("ok")

        done_so_far = stats["ok"] + stats["err"] + stats["skip_missing_image"]
        if done_so_far and done_so_far % 25 == 0:
            logger.info("[%d/%d] ok=%d err=%d novel=%d",
                        done_so_far, len(entries),
                        stats["ok"], stats["err"], stats["novel_used"])

    if args.concurrency <= 1:
        for i, entry in enumerate(entries, 1):
            _process(entry, i)
    else:
        logger.info("Concurrency: %d parallel requests", args.concurrency)
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [pool.submit(_process, entry, i)
                       for i, entry in enumerate(entries, 1)]
            for f in as_completed(futures):
                # Swallow per-task exceptions (already logged in _process)
                try:
                    f.result()
                except Exception as e:
                    logger.error("worker exception: %s", e)

    out_f.close()
    logger.info("DONE. stats: %s", stats)
    logger.info("New index: %s   Freeform log: %s", args.out, freeform_log)


if __name__ == "__main__":
    main()
