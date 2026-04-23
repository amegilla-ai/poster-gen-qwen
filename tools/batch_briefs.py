"""Run multiple poster briefs through the pipeline concurrently.

Usage:
    python -m tools.batch_briefs brief1.json brief2.json ...
    python -m tools.batch_briefs test_posters/*.json --variants 3
    python -m tools.batch_briefs briefs.txt              # file-of-paths

Each brief is submitted to its own `Pipeline.generate_batch` on a worker thread.
vLLM handles the concurrent LLM calls on its side (server is async). ComfyUI
remains serialised by its own job queue (one image at a time), so wall-time
scales with the image-generation floor, not linearly with brief count.

This module does NOT modify or replace the existing pipeline. It's a thin
dispatcher - remove the file without breaking anything else.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional


def _load_env_file(project_root: Path) -> None:
    """Minimal .env loader - no external dependency.

    utilities/config.py reads via os.getenv with hardcoded defaults (e.g.
    VLLM_ENDPOINT defaults to :8051). Without exporting .env in the shell
    those defaults leak through and point at nothing.
    """
    env_path = project_root / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "=" not in s:
            continue
        key, _, value = s.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        # Don't clobber values already set in the shell environment.
        if key and key not in os.environ:
            os.environ[key] = value


# Project root is two levels up from this file (tools/batch_briefs.py).
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_load_env_file(_PROJECT_ROOT)

# utilities.logging reads POSTER_LOG_DIR at module import time to freeze
# its LOG_DIR constant. We must set it BEFORE the pipeline import below
# (which transitively imports utilities.logging). Default lands at the
# same fallback the logger uses; the CLI overrides this per-run in
# _setup_run_dir BEFORE the batch worker threads spawn - that re-assigns
# os.environ, but utilities.logging.LOG_DIR was already captured here,
# so we assign it directly after its module is imported too (see below).
_DEFAULT_RUN_DIR = _PROJECT_ROOT / "runs" / "_pending"
os.environ.setdefault("POSTER_LOG_DIR", str(_DEFAULT_RUN_DIR / "logs"))

# Import the heavy pipeline module at module top so that torch/cairo/comfy
# initialisation happens once in the main thread. If deferred into _run_one,
# all 5 worker threads race on Python's import lock at batch start and serialise
# ~15-30s of cold imports before the first LLM call goes out.
from generation.pipeline import main as pipeline_main, Pipeline  # noqa: E402
from utilities.config import PIPELINE_PHASE_GATED  # noqa: E402


def _expand_paths(inputs: List[str]) -> List[Path]:
    """Resolve input args into JSON brief paths.

    Accepts:
    - direct .json paths
    - a .txt file containing one path per line (lines starting with # ignored)
    - glob-expanded shells already pre-expand, so we just keep .json files
    """
    out: List[Path] = []
    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            print(f"[warn] skipping missing path: {raw}", file=sys.stderr)
            continue
        if p.suffix.lower() == ".txt":
            for line in p.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                lp = Path(line)
                if lp.exists() and lp.suffix.lower() == ".json":
                    out.append(lp)
                else:
                    print(f"[warn] in {p}: skipping {line}", file=sys.stderr)
        elif p.suffix.lower() == ".json":
            out.append(p)
        else:
            print(f"[warn] skipping non-JSON, non-TXT: {raw}", file=sys.stderr)
    return out


def _load_brief(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    # Give it a deterministic id based on the filename if none present
    if not data.get("poster_id"):
        data["poster_id"] = f"{path.stem}_{uuid.uuid4().hex[:8]}"
    return data


_STYLE_REGISTRY_CACHE: dict | None = None


def _style_registry() -> dict:
    """Lazy-load the style registry (name -> style dict) from ui/styles.json.

    Used by fan-out so each expanded brief's design_context is rebuilt from
    that brief's single style stack, not the original multi-style bundle.
    """
    global _STYLE_REGISTRY_CACHE
    if _STYLE_REGISTRY_CACHE is not None:
        return _STYLE_REGISTRY_CACHE
    styles_path = _PROJECT_ROOT / "ui" / "styles.json"
    if not styles_path.exists():
        _STYLE_REGISTRY_CACHE = {}
        return _STYLE_REGISTRY_CACHE
    data = json.loads(styles_path.read_text(encoding="utf-8"))
    _STYLE_REGISTRY_CACHE = {s["name"]: s for s in data.get("styles", [])}
    return _STYLE_REGISTRY_CACHE


def _load_and_expand_brief(path: Path) -> List[dict]:
    """Load a brief file and apply per-style fan-out.

    Returns a list of briefs. Length 1 for combine mode or single-stack
    per_style; length N for per_style with 2+ stacks.
    """
    from generation.style_fanout import expand_brief_styles
    data = _load_brief(path)
    return expand_brief_styles(data, style_registry=_style_registry())


def _run_one(brief_path: Path, output_dir: Path, num_variants: int) -> dict:
    """Run one brief through the pipeline. Returns a result record.

    Lives on a worker thread. Pipeline is imported at module top level so that
    the heavy torch/cairo/comfy imports happen once in the main thread before
    workers fan out - not 5x serialized on the import lock at batch start.
    """
    brief = _load_brief(brief_path)
    poster_id = brief["poster_id"]
    t0 = time.time()
    out_path = output_dir / f"{poster_id}.png"
    record: dict = {
        "brief": str(brief_path),
        "poster_id": poster_id,
        "output_base": str(out_path),
        "variants": num_variants,
        "started_at": t0,
    }
    try:
        result = pipeline_main(
            poster_input=brief,
            output_path=str(out_path),
            num_variants=num_variants,
        )
        record["ok"] = True
        record["result"] = str(result) if not isinstance(result, dict) else {
            k: str(v) for k, v in result.items()
        }
    except Exception as e:
        record["ok"] = False
        record["error"] = f"{type(e).__name__}: {e}"
        record["traceback"] = traceback.format_exc()
    record["elapsed_s"] = round(time.time() - t0, 1)
    return record


def run_batch_phased(brief_paths: List[Path], output_dir: Path,
                     num_variants: int = 1,
                     max_workers: int = 5) -> tuple:
    """Batch-level phase-gated runner.

    Three phases across all briefs:
      1. Design + layout concurrently (vLLM-heavy, batches well)
      2. Image gen strictly sequential across all (brief, variant) pairs
         (ComfyUI uncontended because vLLM is idle)
      3. VLM + typography + render + compose concurrently across all variants
         (vLLM uncontended because ComfyUI is done)

    Motivation: on unified-memory GB10, ComfyUI sampling and vLLM inference
    contend for the same GPU. Serialising image gen keeps ComfyUI at bench
    speed (~17s/image at 1080x1350) instead of the contended ~40s.

    Returns (results, total_wall_seconds) in the same shape as run_batch.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[batch-phased] {len(brief_paths)} briefs, {num_variants} variant(s) each, "
          f"workers={max_workers} (for phases 1 and 3)")
    print(f"[batch-phased] output_dir = {output_dir}")
    print(f"[batch-phased] POSTER_LOG_DIR = {os.environ.get('POSTER_LOG_DIR', '(default)')}")
    t_all = time.time()

    # Build one Pipeline + brief record per input up front.
    briefs: List[dict] = []
    for p in brief_paths:
        try:
            brief = _load_brief(p)
            pipe = Pipeline(poster_input=brief)
            briefs.append({
                "path": p,
                "brief": brief,
                "pipeline": pipe,
                "poster_id": brief["poster_id"],
                "out_path": output_dir / f"{brief['poster_id']}.png",
                "started_at": time.time(),
                "designs": None, "layouts": None, "bgs": None,
                "ok": None, "result": None, "error": None, "elapsed_s": None,
            })
        except Exception as e:
            briefs.append({
                "path": p, "brief": None, "pipeline": None,
                "poster_id": p.stem,
                "out_path": output_dir / f"{p.stem}.png",
                "started_at": time.time(),
                "designs": None, "layouts": None, "bgs": None,
                "ok": False, "result": None,
                "error": f"load failed: {type(e).__name__}: {e}",
                "elapsed_s": 0.0,
            })

    active = [b for b in briefs if b["pipeline"] is not None]

    # Phase 1: design + layout concurrently.
    t_phase1 = time.time()
    print(f"[batch-phased] phase 1: design+layout for {len(active)} briefs")
    def _run_phase1(b):
        try:
            d, l = b["pipeline"].phase_design_and_layout(num_variants)
            b["designs"] = d
            b["layouts"] = l
        except Exception as e:
            b["ok"] = False
            b["error"] = f"phase1: {type(e).__name__}: {e}"
            b["_tb"] = traceback.format_exc()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(_run_phase1, active))
    print(f"[batch-phased] phase 1 done in {time.time()-t_phase1:.1f}s")

    # Phase 2: image gen, strictly sequential across every (brief, variant).
    t_phase2 = time.time()
    phase2_active = [b for b in active if b["ok"] is None]
    total_imgs = sum(num_variants for _ in phase2_active)
    print(f"[batch-phased] phase 2: {total_imgs} images sequentially")
    for b in phase2_active:
        bgs = {}
        try:
            for i in range(num_variants):
                bgs[i] = b["pipeline"].phase_image_gen(b["designs"], b["layouts"], i)
            b["bgs"] = bgs
        except Exception as e:
            b["ok"] = False
            b["error"] = f"phase2: {type(e).__name__}: {e}"
            b["_tb"] = traceback.format_exc()
    print(f"[batch-phased] phase 2 done in {time.time()-t_phase2:.1f}s")

    # Phase 3: finish (VLM + typography + render + compose) concurrently
    # across all variants of all briefs.
    t_phase3 = time.time()
    phase3_active = [b for b in active if b["ok"] is None]
    print(f"[batch-phased] phase 3: finish stages for {len(phase3_active)} briefs")
    def _run_phase3(b):
        try:
            res = b["pipeline"].phase_finish(b["designs"], b["layouts"], b["bgs"],
                                              str(b["out_path"]))
            b["ok"] = True
            b["result"] = {k: str(v) for k, v in res.items()}
        except Exception as e:
            b["ok"] = False
            b["error"] = f"phase3: {type(e).__name__}: {e}"
            b["_tb"] = traceback.format_exc()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(_run_phase3, phase3_active))
    print(f"[batch-phased] phase 3 done in {time.time()-t_phase3:.1f}s")

    # Assemble result records in the shape run_batch produces.
    results: List[dict] = []
    for b in briefs:
        elapsed = round(time.time() - b["started_at"], 1)
        rec = {
            "brief": str(b["path"]),
            "poster_id": b["poster_id"],
            "output_base": str(b["out_path"]),
            "variants": num_variants,
            "started_at": b["started_at"],
            "ok": bool(b["ok"]),
            "elapsed_s": elapsed,
        }
        if b["ok"]:
            rec["result"] = b["result"]
        else:
            rec["error"] = b["error"] or "unknown"
            if b.get("_tb"):
                rec["traceback"] = b["_tb"]
        status = "OK" if rec["ok"] else "FAIL"
        print(f"  [{status:4}] {Path(rec['brief']).name}  {elapsed}s  "
              f"-> {rec.get('result') or rec.get('error')}")
        results.append(rec)

    total = time.time() - t_all
    ok = sum(1 for r in results if r.get("ok"))
    print(f"[batch-phased] done in {total:.1f}s — {ok}/{len(results)} succeeded")
    return results, total


def run_batch(brief_paths: List[Path], output_dir: Path,
              num_variants: int = 1,
              max_workers: int = 5) -> tuple:
    """Submit each brief to a worker pool.

    Returns (results, total_wall_seconds).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results: List[dict] = []
    print(f"[batch] {len(brief_paths)} briefs, {num_variants} variant(s) each, "
          f"max_workers={max_workers}")
    print(f"[batch] output_dir = {output_dir}")
    print(f"[batch] POSTER_LOG_DIR = {os.environ.get('POSTER_LOG_DIR', '(default)')}")
    t_all = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_run_one, p, output_dir, num_variants): p
                   for p in brief_paths}
        for f in as_completed(futures):
            rec = f.result()
            status = "OK" if rec.get("ok") else "FAIL"
            print(f"  [{status:4}] {Path(rec['brief']).name}  "
                  f"{rec['elapsed_s']}s  -> {rec.get('result') or rec.get('error')}")
            results.append(rec)
    total = time.time() - t_all
    ok = sum(1 for r in results if r.get("ok"))
    print(f"[batch] done in {total:.1f}s — {ok}/{len(results)} succeeded")
    return results, total


def _setup_run_dir(run_dir: Path) -> Path:
    """Create a timestamped per-run directory with logs/ and posters/ inside.
    Sets POSTER_LOG_DIR so the pipeline's logging module lands logs here.
    Returns the absolute run_dir path.
    """
    run_dir = run_dir.resolve()
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "posters").mkdir(parents=True, exist_ok=True)
    # Must be set before any pipeline import touches utilities.logging.
    os.environ["POSTER_LOG_DIR"] = str(run_dir / "logs")
    return run_dir


def _percentile(values: List[float], pct: float) -> float:
    """Simple percentile with linear interpolation; empty list returns 0."""
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _parse_stage_timings(log_dir: Path, poster_id: str) -> dict:
    """Scan a poster's summary log for stage-done milestones and collect elapsed
    seconds per stage. Returns {stage_name: [seconds_variant_0, ...]}.
    Best-effort - returns {} if the log is absent or unreadable.
    """
    import re
    summary_path = log_dir / f"{poster_id}.summary.log"
    out: dict = {}
    if not summary_path.exists():
        return out
    try:
        text = summary_path.read_text(encoding="utf-8")
    except OSError:
        return out
    # Match common patterns in the summary log like:
    #   Design: done in 38.3s
    #   Visual-pick: done in 2.1s — 4 layouts
    #   Layout: done in 0.0s
    #   Image gen: done in 26.1s
    #   VLM: done in 4.5s
    #   Typography: done in 3.2s
    #   Render: done in 0.8s
    #   Compose: done in 2.5s
    #   Save: done in 0.3s
    pat = re.compile(
        r"\b(Design|Visual-pick|Layout|Image gen|VLM|Typography|Render(?:ing)?|Compose|Save)"
        r"[^0-9]*done in ([0-9]+(?:\.[0-9]+)?)s",
        re.IGNORECASE,
    )
    for m in pat.finditer(text):
        stage = m.group(1)
        low = stage.lower()
        # Normalize names for cleaner rollup
        if low.startswith("render"):
            stage = "Render"
        elif low == "image gen":
            stage = "ImageGen"
        elif low == "visual-pick":
            stage = "VisualPick"
        elif low == "vlm":
            stage = "VLM"
        else:
            stage = stage.title()
        out.setdefault(stage, []).append(float(m.group(2)))
    return out


def _write_summary(run_dir: Path, results: List[dict],
                   num_variants: int, total_wall: float) -> Path:
    """Write a human-readable summary.md into the run directory.

    Captures: success rate, timing percentiles, per-stage timing rollup,
    picked templates per brief (from variants_done records if available).
    """
    summary_path = run_dir / "summary.md"
    log_dir = run_dir / "logs"

    oks = [r for r in results if r.get("ok")]
    fails = [r for r in results if not r.get("ok")]
    wall_times = [r["elapsed_s"] for r in results if r.get("elapsed_s") is not None]

    # Aggregate per-stage timings across all briefs and variants
    stage_totals: dict = {}
    for r in results:
        st = _parse_stage_timings(log_dir, r["poster_id"])
        for stage, seconds in st.items():
            stage_totals.setdefault(stage, []).extend(seconds)

    lines = [
        f"# Batch summary",
        f"",
        f"- **Run dir:** `{run_dir}`",
        f"- **Briefs:** {len(results)}",
        f"- **Variants per brief:** {num_variants}",
        f"- **Images requested:** {len(results) * num_variants}",
        f"- **Succeeded:** {len(oks)} / {len(results)}",
        f"- **Total wall time:** {total_wall:.1f}s ({total_wall/60:.1f} min)",
        f"- **Mean brief time:** {(sum(wall_times)/len(wall_times)):.1f}s" if wall_times else "",
        f"- **Median brief time:** {_percentile(wall_times, 50):.1f}s" if wall_times else "",
        f"- **p95 brief time:** {_percentile(wall_times, 95):.1f}s" if wall_times else "",
        f"",
    ]

    if stage_totals:
        lines.append(f"## Stage timing rollup (across all variants)")
        lines.append(f"")
        lines.append(f"| Stage | Count | Mean (s) | Median (s) | p95 (s) | Total (s) |")
        lines.append(f"|---|---|---|---|---|---|")
        # Sort by total time spent descending - reveals the dominant cost
        sorted_stages = sorted(stage_totals.items(),
                               key=lambda kv: sum(kv[1]), reverse=True)
        for stage, seconds in sorted_stages:
            tot = sum(seconds)
            mean = tot / len(seconds) if seconds else 0
            med = _percentile(seconds, 50)
            p95 = _percentile(seconds, 95)
            lines.append(f"| {stage} | {len(seconds)} | {mean:.1f} | {med:.1f} | "
                         f"{p95:.1f} | {tot:.1f} |")
        lines.append(f"")

    # Per-brief breakdown
    lines.append(f"## Per-brief results")
    lines.append(f"")
    lines.append(f"| Brief | poster_id | status | elapsed (s) | result/error |")
    lines.append(f"|---|---|---|---|---|")
    for r in results:
        status = "ok" if r.get("ok") else "FAIL"
        brief_name = Path(r["brief"]).name
        msg = str(r.get("result") or r.get("error") or "")[:80]
        msg = msg.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {brief_name} | {r['poster_id']} | {status} | "
                     f"{r.get('elapsed_s', 0):.1f} | {msg} |")
    lines.append(f"")

    if fails:
        lines.append(f"## Failures")
        lines.append(f"")
        for r in fails:
            lines.append(f"### {Path(r['brief']).name}")
            lines.append(f"")
            lines.append(f"```")
            lines.append(r.get("error", "(unknown)"))
            lines.append(f"```")
            lines.append(f"")

    summary_path.write_text("\n".join(ln for ln in lines if ln is not None) + "\n",
                            encoding="utf-8")
    return summary_path


def _materialise_expanded_briefs(paths: List[Path], scratch_dir: Path) -> List[Path]:
    """Apply per-style fan-out to each path, writing expanded briefs to disk.

    Paths whose brief has style.style_mode=per_style with 2+ stacks produce
    N files under scratch_dir/. Paths that don't fan out are returned unchanged.
    Returns the new flat path list ready for the existing batch runners.
    """
    scratch_dir.mkdir(parents=True, exist_ok=True)
    out: List[Path] = []
    for p in paths:
        try:
            expanded = _load_and_expand_brief(p)
        except Exception as e:
            print(f"[batch] skipping {p.name} — fan-out failed: "
                  f"{type(e).__name__}: {e}", file=sys.stderr)
            # Keep the original path; _run_one will raise the same error
            # consistently when it loads.
            out.append(p)
            continue
        # No fan-out: reuse the original path (avoids a redundant copy and
        # keeps the filename in logs matching what the user supplied).
        if len(expanded) == 1:
            out.append(p)
            continue
        for sub in expanded:
            sub_path = scratch_dir / f"{sub['poster_id']}.json"
            sub_path.write_text(json.dumps(sub, indent=2), encoding="utf-8")
            out.append(sub_path)
    return out


def _cli(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run multiple poster briefs through the pipeline concurrently."
    )
    ap.add_argument("inputs", nargs="+",
                    help="Brief JSON paths (or a .txt file listing one path per line).")
    ap.add_argument("--variants", type=int, default=1,
                    help="Number of variants per brief (default: 1).")
    ap.add_argument("--workers", type=int, default=5,
                    help="Max concurrent pipelines (default: 5). vLLM handles "
                         "concurrent LLM calls; ComfyUI serialises image gen.")
    ap.add_argument("--run-dir", type=Path,
                    help="Per-run directory. If omitted, creates "
                         "runs/<YYYY-MM-DD_HHMM>/ automatically. Logs land in "
                         "<run-dir>/logs and posters in <run-dir>/posters.")
    ap.add_argument("--output-dir", type=Path,
                    help="Override the posters output dir (default: "
                         "<run-dir>/posters). Rarely needed.")
    ap.add_argument("--manifest", type=Path,
                    help="Override manifest path (default: <run-dir>/manifest.jsonl).")
    args = ap.parse_args(argv)

    paths = _expand_paths(args.inputs)
    if not paths:
        print("No valid briefs to run.", file=sys.stderr)
        return 2

    run_dir = args.run_dir or (
        _PROJECT_ROOT / "runs" / datetime_stamp()
    )
    run_dir = _setup_run_dir(run_dir)
    output_dir = args.output_dir or (run_dir / "posters")
    manifest_path = args.manifest or (run_dir / "manifest.jsonl")

    # Per-style fan-out: a brief with style.style_mode=per_style expands into N
    # in-memory briefs. Materialise the expanded set to a per-run scratch dir
    # so the existing path-driven runners stay unchanged.
    paths = _materialise_expanded_briefs(paths, run_dir / "expanded_briefs")
    print(f"[batch] {len(paths)} brief(s) after per-style fan-out")

    runner = run_batch_phased if PIPELINE_PHASE_GATED else run_batch
    if PIPELINE_PHASE_GATED:
        print("[batch] PIPELINE_PHASE_GATED=true -> using phased batch runner")
    results, total_wall = runner(paths, output_dir,
                                 num_variants=args.variants,
                                 max_workers=args.workers)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"[batch] manifest written to {manifest_path}")

    summary_path = _write_summary(run_dir, results, args.variants, total_wall)
    print(f"[batch] summary written to {summary_path}")
    print(f"[batch] run dir: {run_dir}")

    return 0 if all(r.get("ok") for r in results) else 1


def datetime_stamp() -> str:
    """YYYY-MM-DD_HHMM timestamp for run dir naming."""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d_%H%M")


if __name__ == "__main__":
    sys.exit(_cli())
