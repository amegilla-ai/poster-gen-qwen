"""Amegilla v2 — FastAPI + HTMX"""
import os
import sys
import uuid
import json
import shutil
import subprocess
import socket
import asyncio
import time
from datetime import datetime
from pathlib import Path

root_path = Path(__file__).resolve().parents[1]
if str(root_path) not in sys.path:
    sys.path.insert(0, str(root_path))

# Load .env into environment before importing config
from utilities.start_models import load_env
load_env()

from fastapi import FastAPI, Request, Form, UploadFile, File, BackgroundTasks
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from generation.pipeline import main as pipeline_main
from generation.pipeline_postrender import main as pipeline_postrender

app = FastAPI(title="Amegilla Poster v2")
app.mount("/static", StaticFiles(directory="static"), name="static")
# /posters is served via a route below (not StaticFiles) so we can fall
# through to posters/retained/ when a file has been moved into the
# retained archive. Browsers holding stale gallery HTML keep working.
templates = Jinja2Templates(directory="templates")
templates.env.filters["fromjson"] = json.loads


@app.get("/posters/{subpath:path}")
async def serve_poster(subpath: str):
    """Serve a file from posters/ OR posters/retained/ transparently.

    Browsers may be holding stale gallery HTML that references a variant
    at /posters/<name>.png even after the variant has been moved into
    posters/retained/. Falling through here means those old URLs keep
    working without a page refresh. /posters/retained/<name>.png explicit
    paths still resolve directly.

    Path is constrained to the posters/ tree to block ../ traversal.
    """
    base = root_path / "posters"
    # Resolve and verify containment.
    target = (base / subpath).resolve()
    try:
        target.relative_to(base.resolve())
    except ValueError:
        return HTMLResponse("forbidden", status_code=403)
    if target.is_file():
        return FileResponse(target)
    # Fall through: maybe the file is in retained/ and the caller used the
    # legacy top-level path.
    if "/" not in subpath:  # only rewrite when caller asked for top level
        retained = (base / "retained" / subpath).resolve()
        try:
            retained.relative_to(base.resolve())
        except ValueError:
            return HTMLResponse("forbidden", status_code=403)
        if retained.is_file():
            return FileResponse(retained)
    return HTMLResponse("not found", status_code=404)


from config import STYLES, STYLE_CATEGORIES, STYLES_BY_CATEGORY, SIZE_PRESETS, MODELS

# Name -> full style dict. Used by style_fanout.expand_brief_styles to rebuild
# each expanded brief's design_context from that brief's single style stack,
# so per-style variants actually get per-style creative direction.
_STYLE_REGISTRY = {s["name"]: s for s in STYLES}

JOBS: dict[str, dict] = {}
BATCHES: dict[str, dict] = {}
SUBMIT_TOKENS: dict[str, str] = {}  # idempotency: submit_token -> batch_id


def _migrate_retained_archive() -> None:
    """One-time migration: reshape the old data/kept_posters/ archive into
    posters/retained/, and move any variant in posters/ that has a signal
    (kept / flagged / loved / preferred / rejected) into retained/. Safe
    to call on every startup - each step is idempotent.
    """
    retained_dir = root_path / "posters" / "retained"
    retained_dir.mkdir(parents=True, exist_ok=True)
    retained_index = retained_dir / "index.jsonl"

    # Load any existing retained index entries so we don't duplicate.
    existing_pairs: set = set()
    if retained_index.exists():
        for line in retained_index.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                existing_pairs.add((rec.get("poster_id"), rec.get("variant")))
            except json.JSONDecodeError:
                continue

    new_records: list = []

    # 1. Bring forward records from data/kept_posters/index.jsonl if present.
    legacy_index = root_path / "data" / "kept_posters" / "index.jsonl"
    legacy_dir = root_path / "data" / "kept_posters"
    if legacy_index.exists():
        for line in legacy_index.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            pair = (rec.get("poster_id"), rec.get("variant"))
            if pair in existing_pairs or pair[0] is None:
                continue
            # Rewrite sidecar/bg paths to new location.
            sfx = f"_v{pair[1]}" if pair[1] is not None else ""
            rec["sidecar_path"] = f"posters/retained/{pair[0]}{sfx}.json"
            rec["bg_path"] = f"posters/retained/{pair[0]}{sfx}_bg.png"
            rec["kept"] = True  # explicit-keep is the only legacy signal
            new_records.append(rec)
            existing_pairs.add(pair)

    # 2. Move any files still physically in data/kept_posters/ into retained/.
    if legacy_dir.exists():
        for f in legacy_dir.iterdir():
            if not f.is_file() or f.name == "index.jsonl":
                continue
            dst = retained_dir / f.name
            if dst.exists():
                continue
            try:
                shutil.move(str(f), str(dst))
            except OSError:
                pass

    # 3. Scan posters/ (top-level) for any signal-bearing variant and move it.
    posters_dir = root_path / "posters"
    if posters_dir.exists():
        import re as _re
        candidates: set = set()  # (pid, variant_val)

        # Read signal sources.
        flagged_path = root_path / "data" / "image_good_examples" / "index.jsonl"
        if flagged_path.exists():
            for line in flagged_path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    pid = rec.get("poster_id")
                    if pid:
                        candidates.add((pid, rec.get("variant")))
                except json.JSONDecodeError:
                    continue
        ratings_path = root_path / "logs" / "poster_ratings.jsonl"
        if ratings_path.exists():
            # Latest rating per (pid, variant) wins.
            latest: dict = {}
            for line in ratings_path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                pid = rec.get("poster_id")
                if not pid:
                    continue
                latest[(pid, rec.get("variant"))] = rec.get("rating")
            for pair, r in latest.items():
                if r in ("loved", "preferred", "rejected"):
                    candidates.add(pair)
        # Legacy kept_posters index contributes its pairs too.
        for pair in existing_pairs:
            candidates.add(pair)

        # For each candidate, move files if they still live in posters/ top
        # level. If a same-name file already exists in retained/ (from an
        # earlier partial migration), drop the straggler in posters/ so the
        # main gallery doesn't show a retained variant as disposable.
        for pid, vval in candidates:
            sfx = f"_v{vval}" if vval is not None else ""
            names = [f"{pid}{sfx}.png", f"{pid}{sfx}_bg.png",
                     f"{pid}{sfx}.json", f"{pid}{sfx}.svg"]
            any_moved = False
            for name in names:
                src = posters_dir / name
                dst = retained_dir / name
                if not src.exists():
                    continue
                if dst.exists():
                    # Keep the retained copy; drop the straggler.
                    try:
                        src.unlink()
                    except OSError:
                        pass
                    continue
                try:
                    shutil.move(str(src), str(dst))
                    any_moved = True
                except OSError:
                    pass
            # Make sure an index record exists for this variant.
            if (pid, vval) not in existing_pairs:
                sidecar = retained_dir / f"{pid}{sfx}.json"
                sidecar_data = {}
                if sidecar.exists():
                    try:
                        sidecar_data = json.loads(sidecar.read_text())
                    except json.JSONDecodeError:
                        pass
                new_records.append({
                    "ts": datetime.now().isoformat(timespec="seconds"),
                    "poster_id": pid,
                    "variant": vval,
                    "sidecar_path": f"posters/retained/{pid}{sfx}.json",
                    "bg_path": f"posters/retained/{pid}{sfx}_bg.png",
                    "canvas": sidecar_data.get("canvas", {}),
                    "template_id": sidecar_data.get("template_id"),
                    "template_rating": sidecar_data.get("template_rating"),
                    "brief": None,
                    "design": None,
                    "final_flux_prompt": None,
                    "log_path": None,
                    "kept": False,  # only legacy kept_posters entries set this True above
                })
                existing_pairs.add((pid, vval))

    if new_records:
        with retained_index.open("a") as f:
            for rec in new_records:
                f.write(json.dumps(rec) + "\n")


_migrate_retained_archive()


def _persist_batch(batch_id: str, run_dir) -> None:
    """Dump BATCHES[batch_id] to run_dir/batch.json so it survives a restart.
    Called at end of run_batch_phase_gated. Best-effort - logs but doesn't
    raise."""
    try:
        batch = BATCHES[batch_id]
        path = run_dir / "batch.json"
        # rating_widgets are rendered HTML - drop them; they get recomputed
        # per-request. Everything else is plain JSON-able.
        serialisable = {k: v for k, v in batch.items()}
        briefs = []
        for b in batch.get("briefs") or []:
            cleaned = {k: v for k, v in b.items() if k != "rating_widgets"}
            briefs.append(cleaned)
        serialisable["briefs"] = briefs
        path.write_text(json.dumps(serialisable, indent=2, default=str))
    except Exception as e:
        add_log(f"Batch {batch_id} persist failed: {e}")


def _reconstruct_batch_from_manifest(run_dir) -> dict | None:
    """Fallback: rebuild a minimal batch dict from manifest.jsonl + files in
    runs/<stamp>/. Used for batches that ran before batch.json persistence
    was added, so they still appear in /batches and their thumbnails, svg
    downloads, and ratings work.
    """
    manifest = run_dir / "manifest.jsonl"
    if not manifest.exists():
        return None
    try:
        records = []
        with manifest.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        if not records:
            return None
        # Synthesise a batch id from the run dir name.
        bid = f"legacy-{run_dir.name}"
        # started_at from run_dir name timestamp (format YYYY-MM-DD_HHMM)
        try:
            stamp = run_dir.name
            started_iso = (
                f"{stamp[:4]}-{stamp[5:7]}-{stamp[8:10]}"
                f"T{stamp[11:13]}:{stamp[13:15]}:00"
            )
        except Exception:
            started_iso = ""
        briefs = []
        num_variants = records[0].get("variants", 1) if records else 1
        for r in records:
            briefs.append({
                "filename": Path(r.get("brief", "")).name or r.get("poster_id", ""),
                "poster_id": r.get("poster_id", ""),
                "status": "complete" if r.get("ok") else "failed",
                "stage": "done" if r.get("ok") else None,
                "result": r.get("result") if r.get("ok") else None,
                "error": r.get("error") if not r.get("ok") else None,
            })
        summary_md = run_dir / "summary.md"
        return {
            "id": bid,
            "status": "complete",
            "phase": "done",
            "started_at": started_iso,
            "completed_at": started_iso,
            "num_variants": num_variants,
            "num_briefs": len(briefs),
            "briefs": briefs,
            "parse_errors": [],
            "run_dir": str(run_dir),
            "summary_path": str(summary_md.relative_to(root_path)) if summary_md.exists() else None,
            "manifest_path": str(manifest.relative_to(root_path)),
            "posters_dir": str(root_path / "posters"),
        }
    except Exception as e:
        print(f"[batches] could not reconstruct from {run_dir}: {e}", file=sys.stderr)
        return None


def _load_persisted_batches() -> None:
    """Walk runs/*/ and hydrate BATCHES. Prefers batch.json (faithful
    snapshot) and falls back to reconstruction from manifest.jsonl for older
    runs. Robust to corrupted or missing files.
    """
    runs_root = root_path / "runs"
    if not runs_root.exists():
        return
    loaded = 0
    for run_dir in sorted(runs_root.iterdir(), reverse=True):
        if not run_dir.is_dir():
            continue
        batch_file = run_dir / "batch.json"
        data = None
        if batch_file.exists():
            try:
                data = json.loads(batch_file.read_text())
            except Exception as e:
                print(f"[batches] failed to load {batch_file}: {e}", file=sys.stderr)
        if data is None:
            data = _reconstruct_batch_from_manifest(run_dir)
        if data is None:
            continue
        bid = data.get("id")
        if not bid or bid in BATCHES:
            continue
        BATCHES[bid] = data
        loaded += 1
    if loaded:
        print(f"[batches] loaded {loaded} persisted batch(es) from {runs_root}", file=sys.stderr)


# Hydrate at module import so FastAPI workers see the history immediately.
_load_persisted_batches()
ADMIN_LOG: list[str] = []

STAGE_LABELS = {
    "design":       "Designing visual direction…",
    "image_layout": "Generating image & layout in parallel…",
    "vlm":          "Analysing background…",
    "typography":   "Selecting typography…",
    "rendering":    "Rendering poster…",
    "refining":     "Refining with post-render review…",
    "done":         "Complete",
}


def add_log(msg: str):
    from datetime import datetime
    ADMIN_LOG.insert(0, f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
    if len(ADMIN_LOG) > 100:
        ADMIN_LOG.pop()


def _check_alive(port) -> bool:
    if not port:
        return False
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def _diffusers_loaded() -> bool:
    try:
        from generation.background_generation_diffusers import _PIPELINE
        return _PIPELINE is not None
    except Exception:
        return False


def build_poster_json(data: dict) -> dict:
    elements = []
    for field, role in [("headline", "headline"), ("subheading", "subheading"),
                        ("body", "body"), ("tagline", "tagline")]:
        text = data.get(field, "").strip()
        if text:
            elements.append({"text": text, "order": len(elements), "role": role,
                             "word_count": len(text.split()), "chars_count": len(text),
                             "lines": text.count("\n") + 1})

    size_name = data.get("size_name", "A3")
    cw, ch = data.get("custom_width"), data.get("custom_height")
    if cw and ch:
        width, height = int(cw), int(ch)
        orientation = "landscape" if width > height else ("square" if width == height else "portrait")
    else:
        preset = next((s for s in SIZE_PRESETS if s["name"] == size_name), SIZE_PRESETS[1])
        width, height, orientation = preset["width"], preset["height"], preset["orientation"]

    selected_styles = data.get("styles", [])
    # Preserve the order the user ticked, not styles.json order, so the first
    # selected style is the lead description.
    _styles_by_name = {s["name"]: s for s in STYLES}
    style_objs = [_styles_by_name[n] for n in selected_styles if n in _styles_by_name]
    visual_parts = [f"{s['name']}: {s['visual_prompt']}"
                    for s in style_objs if s.get("visual_prompt")]
    typography_parts = [f"{s['name']}: {s['typography_prompt']}"
                        for s in style_objs if s.get("typography_prompt")]
    visual_desc = "\n".join(visual_parts)
    typography_desc = "\n".join(typography_parts)
    text_styling = data.get("text_style", "").strip()
    custom_direction = data.get("custom_style_desc", "").strip()
    style_mode = (data.get("style_mode") or "combine").lower()
    if style_mode not in ("combine", "per_style"):
        style_mode = "combine"

    design_context = ""
    if visual_desc:
        # Label per-style blocks when >1 style is selected so the design LLM
        # can see each movement's instructions as a distinct voice.
        if len(style_objs) > 1:
            design_context += "Base Styles (combine these):\n" + visual_desc + "\n"
        else:
            design_context += f"Base Style: {visual_desc}\n"
    if typography_desc or text_styling:
        design_context += "Typography Requirements:"
        if typography_desc:
            design_context += "\n" + typography_desc
        if text_styling:
            design_context += f"\nUser note: {text_styling}"
        design_context += "\n"
    if custom_direction:
        design_context += f"Custom User Notes: {custom_direction}"

    return {
        "poster_id": str(uuid.uuid4()),
        "canvas": {"width": width, "height": height, "orientation": orientation},
        "style": {"poster_style": selected_styles, "style_mode": style_mode, "design_context": design_context.strip()},
        "background_description": data.get("description", ""),
        "elements": elements,
    }


# ── User flow routes ──

@app.get("/", response_class=HTMLResponse)
async def step_describe(request: Request):
    return templates.TemplateResponse(request, "step_describe.html", {"request": request})

@app.get("/upload-json", response_class=HTMLResponse)
async def upload_json(request: Request):
    return templates.TemplateResponse(request, "upload_json.html", {"request": request})

@app.get("/styles", response_class=HTMLResponse)
async def styles_reference(request: Request):
    """Full-page reference gallery: every style with thumbnail + prompts.
    Grouped by category, grid reflows to fit viewport width."""
    return templates.TemplateResponse(request, "styles_reference.html", {
        "request": request,
        "categories": STYLE_CATEGORIES,
        "styles_by_category": STYLES_BY_CATEGORY,
        "total": len(STYLES),
    })

@app.get("/step/vibe", response_class=HTMLResponse)
async def step_vibe(request: Request):
    return templates.TemplateResponse(request, "step_vibe.html", {"request": request})

@app.post("/step/vibe/generate", response_class=HTMLResponse)
async def step_vibe_generate(request: Request, vibe: str = Form(""), size_name: str = Form("Instagram Portrait")):
    from utilities.llm_client import LLMClient
    from utilities.config import LLM_BASE_MODEL
    from pathlib import Path

    prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "0_vibe_prompt.txt"
    prompt = prompt_path.read_text(encoding="utf-8")
    user_message = prompt + "\n\nUser input:\n" + vibe

    client = LLMClient()
    response = client.generate(prompt=user_message, model=LLM_BASE_MODEL, temperature=0.8, max_tokens=2000)
    suggested = client.parse_json_response(response)

    return templates.TemplateResponse(request, "step_vibe_result.html", {
        "request": request,
        "vibe": vibe,
        "size_name": size_name,
        "headline":    suggested.get("headline", ""),
        "subheading":  suggested.get("subheading", ""),
        "body":        suggested.get("body", ""),
        "tagline":     suggested.get("tagline", ""),
        "text_style":  suggested.get("text_style", ""),
        "styles":      suggested.get("styles", []),
        "description": suggested.get("description", ""),
        "size_presets": SIZE_PRESETS,
        "styles_config": STYLES,
        "style_categories": STYLE_CATEGORIES,
        "styles_by_category": STYLES_BY_CATEGORY,
    })

@app.post("/step/style", response_class=HTMLResponse)
async def step_style(request: Request, description: str = Form("")):
    return templates.TemplateResponse(request, "step_style.html", {
        "request": request, "description": description,
        "styles_config": STYLES,
        "style_categories": STYLE_CATEGORIES,
        "styles_by_category": STYLES_BY_CATEGORY,
    })

@app.post("/step/size", response_class=HTMLResponse)
async def step_size(request: Request, description: str = Form(""), styles: list[str] = Form(default=[]), custom_style_desc: str = Form(""), style_mode: str = Form("combine")):
    return templates.TemplateResponse(request, "step_size.html", {"request": request, "description": description, "styles": styles, "custom_style_desc": custom_style_desc, "style_mode": style_mode, "size_presets": SIZE_PRESETS})

@app.post("/step/text", response_class=HTMLResponse)
async def step_text(request: Request, description: str = Form(""), styles: list[str] = Form(default=[]), custom_style_desc: str = Form(""), style_mode: str = Form("combine"), size_name: str = Form("A3"), custom_width: str = Form(""), custom_height: str = Form("")):
    return templates.TemplateResponse(request, "step_text.html", {"request": request, "description": description, "styles": styles, "custom_style_desc": custom_style_desc, "style_mode": style_mode, "size_name": size_name, "custom_width": custom_width, "custom_height": custom_height})

@app.post("/step/review", response_class=HTMLResponse)
async def step_review(request: Request, description: str = Form(""), styles: list[str] = Form(default=[]), custom_style_desc: str = Form(""), style_mode: str = Form("combine"), size_name: str = Form("A3"), custom_width: str = Form(""), custom_height: str = Form(""), headline: str = Form(""), subheading: str = Form(""), body: str = Form(""), tagline: str = Form(""), text_style: str = Form("")):
    data = dict(description=description, styles=styles, size_name=size_name, custom_style_desc=custom_style_desc, style_mode=style_mode, custom_width=custom_width, custom_height=custom_height, headline=headline, subheading=subheading, body=body, tagline=tagline, text_style=text_style)
    poster_json = build_poster_json(data)
    return templates.TemplateResponse(request, "step_review.html", {"request": request, **data, "poster_json": json.dumps(poster_json, indent=2), "poster_id": poster_json["poster_id"]})

@app.post("/generate", response_class=HTMLResponse)
async def generate(request: Request, background_tasks: BackgroundTasks,
                   description: str = Form(""), styles: list[str] = Form(default=[]),
                   custom_style_desc: str = Form(""), style_mode: str = Form("combine"),
                   size_name: str = Form("A3"),
                   custom_width: str = Form(""), custom_height: str = Form(""),
                   headline: str = Form(""), subheading: str = Form(""),
                   body: str = Form(""), tagline: str = Form(""),
                   text_style: str = Form(""), pipeline_type: str = Form("standard"),
                   num_variants: int = Form(1), refine_iterations: int = Form(1)):
    data = dict(description=description, styles=styles, size_name=size_name, custom_style_desc=custom_style_desc, style_mode=style_mode, custom_width=custom_width, custom_height=custom_height, headline=headline, subheading=subheading, body=body, tagline=tagline, text_style=text_style)
    poster_json = build_poster_json(data)

    # Per-style fan-out: 2+ style stacks get routed through the batch dashboard.
    # Single-stack (or combine mode) stays on the single-poster path.
    from generation.style_fanout import expand_brief_styles
    expanded = expand_brief_styles(poster_json, style_registry=_STYLE_REGISTRY)

    if len(expanded) > 1:
        batch_id = _queue_fanout_as_batch(expanded, num_variants, background_tasks,
                                          origin="wizard")
        from fastapi.responses import RedirectResponse
        return RedirectResponse(url=f"/batch/{batch_id}", status_code=303)

    single = expanded[0]
    poster_id = single["poster_id"]
    JOBS[poster_id] = {"status": "queued", "stage": None, "poster_json": single, "result": None, "num_variants": num_variants, "variants_done": [], "pipeline_type": pipeline_type, "started_at": datetime.now().isoformat()}
    background_tasks.add_task(run_pipeline, poster_id, single, pipeline_type, num_variants, refine_iterations)
    add_log(f"Job {poster_id[:8]} queued ({num_variants} variant(s), {pipeline_type}, refine={refine_iterations})")

    return templates.TemplateResponse(request, "generating.html", {"request": request, "poster_id": poster_id})

@app.post("/regenerate", response_class=HTMLResponse)
async def regenerate(request: Request, background_tasks: BackgroundTasks,
                     poster_json_str: str = Form(""),
                     pipeline_type: str = Form("standard"),
                     num_variants: int = Form(1), refine_iterations: int = Form(1)):
    poster_json = json.loads(poster_json_str)
    poster_json["poster_id"] = str(uuid.uuid4())

    # Per-style fan-out: JSON may declare style.style_mode=per_style. Expand
    # before queueing; 2+ resulting briefs go to the batch dashboard.
    from generation.style_fanout import expand_brief_styles
    expanded = expand_brief_styles(poster_json, style_registry=_STYLE_REGISTRY)

    if len(expanded) > 1:
        batch_id = _queue_fanout_as_batch(expanded, num_variants, background_tasks,
                                          origin="upload_json")
        from fastapi.responses import RedirectResponse
        return RedirectResponse(url=f"/batch/{batch_id}", status_code=303)

    single = expanded[0]
    poster_id = single["poster_id"]
    JOBS[poster_id] = {"status": "queued", "stage": None, "poster_json": single, "result": None, "num_variants": num_variants, "variants_done": [], "pipeline_type": pipeline_type, "started_at": datetime.now().isoformat()}
    background_tasks.add_task(run_pipeline, poster_id, single, pipeline_type, num_variants, refine_iterations)
    add_log(f"Job {poster_id[:8]} queued (regenerate, {num_variants} variant(s), {pipeline_type}, refine={refine_iterations})")

    return templates.TemplateResponse(request, "generating.html", {"request": request, "poster_id": poster_id})

@app.get("/status/{poster_id}", response_class=HTMLResponse)
async def job_status(request: Request, poster_id: str):
    job = JOBS.get(poster_id, {})
    if job.get("status") == "complete":
        ratings = load_poster_ratings(poster_id)
        num_v = job.get("num_variants", 1)
        widgets = {}
        flagged = load_flagged_variants(poster_id)
        kept = load_kept_variants(poster_id)
        if num_v > 1:
            for i in range(num_v):
                widgets[i] = render_rating_widget(
                    poster_id, i, current=ratings.get(i),
                    flagged=(i in flagged), kept=(i in kept))
        else:
            widgets["single"] = render_rating_widget(
                poster_id, "single", current=ratings.get("single"),
                flagged=("single" in flagged), kept=("single" in kept))
        return templates.TemplateResponse(request, "results.html", {
            "request": request, "poster_id": poster_id,
            "result": job.get("result"), "num_variants": num_v,
            "pipeline_type": job.get("pipeline_type", "standard"),
            "poster_json": json.dumps(job.get("poster_json", {}), indent=2),
            "rating_widgets": widgets,
        })
    return templates.TemplateResponse(request, "status_fragment.html", {
        "request": request,
        "status": job.get("status", "unknown"),
        "stage": job.get("stage"),
        "stage_label": STAGE_LABELS.get(job.get("stage", ""), "Processing…"),
        "variants_done": job.get("variants_done", []),
        "num_variants": job.get("num_variants", 1),
        "poster_id": poster_id,
    })

@app.get("/download/{poster_id}")
async def download_poster(poster_id: str):
    path = root_path / "posters" / f"{poster_id}.png"
    if path.exists():
        return FileResponse(path=path, filename=f"poster_{poster_id}.png", media_type="image/png")
    return {"error": "Poster not found"}

@app.get("/download/{poster_id}/{variant}")
async def download_variant(poster_id: str, variant: int):
    path = root_path / "posters" / f"{poster_id}_v{variant}.png"
    if path.exists():
        return FileResponse(path=path, filename=f"poster_{poster_id}_v{variant}.png", media_type="image/png")
    return {"error": "Variant not found"}


def _serve_inlined_svg(svg_path: Path, download_name: str):
    """Read the pre-built SVG next to its PNG, inline the background image
    as base64 so the downloaded file is portable, return as download.

    Writes the inlined SVG to a temp file so FastAPI's FileResponse handles
    Content-Length + Range correctly. Returning big SVGs as an in-memory
    Response breaks on some browsers: partial download stalls without
    Content-Length, browsers save a truncated file and never finish.
    """
    import tempfile
    from rendering.svg_writer import inline_background
    if not svg_path.exists():
        # Legacy fallback: regenerate from sidecar on the fly.
        sidecar = svg_path.with_suffix(".json")
        if not sidecar.exists():
            return {"error": f"Neither SVG nor sidecar found: {svg_path.name}"}
        from tools.render_svg import render_svg
        render_svg(sidecar, True)
        return FileResponse(path=svg_path, filename=download_name,
                            media_type="image/svg+xml")
    content = inline_background(svg_path)
    # Write to /tmp/<download_name> so the Content-Disposition filename
    # matches and FileResponse can stream with proper headers.
    tmp_dir = Path(tempfile.gettempdir())
    tmp_path = tmp_dir / download_name
    tmp_path.write_text(content, encoding="utf-8")
    return FileResponse(path=tmp_path, filename=download_name,
                        media_type="image/svg+xml")


@app.get("/svg/{poster_id}/{variant}")
async def svg_variant(poster_id: str, variant: int):
    svg_path = root_path / "posters" / f"{poster_id}_v{variant}.svg"
    return _serve_inlined_svg(svg_path, f"poster_{poster_id}_v{variant}.svg")


@app.get("/svg/{poster_id}")
async def svg_single(poster_id: str):
    svg_path = root_path / "posters" / f"{poster_id}.svg"
    return _serve_inlined_svg(svg_path, f"poster_{poster_id}.svg")


RATINGS = ("preferred", "loved", "rejected")
RATING_LABELS = {"preferred": "Good", "loved": "Great", "rejected": "Bad"}
RATING_ICONS = {"preferred": "👍", "loved": "💖", "rejected": "👎"}


def _update_template_rating(template_id: str, rating: str) -> None:
    """Upsert the template's aggregate rating in data/template_ratings.jsonl.
    Stores `loved` / `preferred` / `rejected` verbatim; retrieval treats both
    `loved` and `preferred` as non-excluded (ranking boost uses the distinction
    when it's wired up)."""
    if rating not in RATINGS:
        return
    path = root_path / "data" / "template_ratings.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            tid = d.get("id")
            r = d.get("rating")
            if tid and r in RATINGS:
                existing[tid] = r
    existing[template_id] = rating
    with path.open("w") as f:
        for tid in sorted(existing):
            f.write(json.dumps({"id": tid, "rating": existing[tid]}) + "\n")


def _poster_ratings_path() -> Path:
    return root_path / "logs" / "poster_ratings.jsonl"


def _log_poster_rating(poster_id: str, variant, template_id, rating: str) -> None:
    """Append a full poster-level rating event to logs/poster_ratings.jsonl.
    Each variant keeps its own record so re-rating overwrites only that variant."""
    log_path = _poster_ratings_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as f:
        f.write(json.dumps({
            "ts": datetime.now().isoformat(timespec="seconds"),
            "poster_id": poster_id,
            "variant": variant,
            "template_id": template_id,
            "rating": rating,
        }) + "\n")


def _flagged_images_dir() -> Path:
    return root_path / "data" / "image_good_examples"


def _flagged_images_path() -> Path:
    return _flagged_images_dir() / "index.jsonl"


def _flagged_image_copy_name(poster_id: str, variant_val) -> str:
    """Stable filename used when we copy the flagged background image into the
    good-examples folder. `variant_val` is an int or None (single-variant)."""
    suffix = f"_v{variant_val}" if variant_val is not None else ""
    return f"{poster_id}{suffix}.png"


def _find_log_file(poster_id: str) -> Path | None:
    """Locate the verbose .log for this poster_id. Batch runs put it under
    runs/<stamp>/logs/<poster_id>.log; single runs put it under logs/. Return
    the newest match, or None if not found."""
    candidates = []
    for p in (root_path / "logs").glob(f"{poster_id}.log"):
        candidates.append(p)
    for p in (root_path / "runs").glob(f"*/logs/{poster_id}.log"):
        candidates.append(p)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _extract_image_inputs_from_log(log_path: Path, variant) -> dict:
    """Pull the image-prompt and its upstream inputs out of a job log.

    The pipeline logs per-variant:
      [v<n>] Layout output:\\n{...}
      [v<n>] Image prompt: <final FLUX string>
      [v<n>] Regional calm prompt: <calm sub-prompt>
      [v<n>] VLM output:\\n{...}      (post-image; re-prints the brief +
                                       design JSON that shaped the image,
                                       so it's the convenient single source
                                       for background_description,
                                       brief_anchors, final_image_prompt,
                                       palette, style_tags, mood)

    For single-variant (non-batch) runs there is no [v<n>] tag, and the
    design fields appear in a `Design output:` block instead.
    """
    prefix = f"[v{variant}] " if variant not in (None, "single") else ""
    text = log_path.read_text(errors="replace")
    lines = text.splitlines()

    def _find_line(needle: str) -> str | None:
        for line in lines:
            if prefix and prefix not in line:
                continue
            if needle in line:
                _, _, rest = line.partition(needle)
                return rest.strip()
        return None

    def _find_block_after(header: str) -> str | None:
        for idx, line in enumerate(lines):
            if prefix and prefix not in line:
                continue
            if header not in line:
                continue
            block = []
            for follow in lines[idx + 1:]:
                if not follow.strip():
                    break
                if follow[:4].isdigit() and "-" in follow[:10]:
                    break
                block.append(follow)
            return "\n".join(block).strip() or None
        return None

    def _parse_json_block(block: str | None):
        if not block:
            return None
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            return block

    # VLM output block is the batch-run source for design+brief fields.
    # Design output block is the single-variant-run fallback.
    vlm_block = _parse_json_block(_find_block_after("VLM output:"))
    design_block = _parse_json_block(_find_block_after("Design output:"))
    source = vlm_block if isinstance(vlm_block, dict) else (design_block if isinstance(design_block, dict) else {})

    design_fields = {}
    if source:
        for k in ("background_description", "style", "final_image_prompt",
                 "brief_anchors", "palette", "style_tags", "mood"):
            if k in source:
                design_fields[k] = source[k]

    return {
        "final_flux_prompt": _find_line("Image prompt: "),
        "regional_calm_prompt": _find_line("Regional calm prompt: "),
        "layout": _parse_json_block(_find_block_after("Layout output:")),
        "design": design_fields or None,
    }


def load_flagged_variants(poster_id: str) -> set:
    """Return set of variant keys currently flagged as good examples for this
    poster_id. Variant keys are ints or the string 'single'."""
    out: set = set()
    path = _flagged_images_path()
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("poster_id") != poster_id:
            continue
        v = d.get("variant")
        out.add("single" if v is None else v)
    return out


def _rewrite_flagged(entries: list) -> None:
    path = _flagged_images_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for d in entries:
            f.write(json.dumps(d) + "\n")


def _read_flagged() -> list:
    path = _flagged_images_path()
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


# ── Retained posters: a protected archive of variants with any retention
#    signal (kept / flagged / loved / preferred / rejected). Files physically
#    live under posters/retained/ so the main gallery scan skips them and
#    the flush sweep can never touch them. Each retained variant has one
#    record in posters/retained/index.jsonl with the regenerate payload
#    (full brief, design LLM output, final FLUX prompt) scraped from the
#    run log at the time it first entered retained.

def _retained_dir() -> Path:
    return root_path / "posters" / "retained"


def _retained_index_path() -> Path:
    return _retained_dir() / "index.jsonl"


def _read_retained() -> list:
    path = _retained_index_path()
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _rewrite_retained(entries: list) -> None:
    path = _retained_index_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for d in entries:
            f.write(json.dumps(d) + "\n")


def load_kept_variants(poster_id: str) -> set:
    """Return set of variant keys explicitly kept (📌) for this poster_id.
    Separate from load_retained_variants: a variant can be retained via
    rating or flag without being explicitly kept."""
    out: set = set()
    for d in _read_retained():
        if d.get("poster_id") != poster_id:
            continue
        if not d.get("kept"):
            continue
        v = d.get("variant")
        out.add("single" if v is None else v)
    return out


def load_retained_variants(poster_id: str) -> set:
    """Return set of variant keys currently in the retained archive for
    this poster_id (any retention signal active)."""
    out: set = set()
    for d in _read_retained():
        if d.get("poster_id") != poster_id:
            continue
        v = d.get("variant")
        out.add("single" if v is None else v)
    return out


def _variant_key(variant_val):
    """Normalise variant to the int/'single' key used across the module."""
    return "single" if variant_val is None else variant_val


def _variant_suffix(variant_val) -> str:
    return f"_v{variant_val}" if variant_val is not None else ""


def _variant_filenames(poster_id: str, variant_val) -> list:
    """Return the four filenames that make up a variant on disk."""
    sfx = _variant_suffix(variant_val)
    return [f"{poster_id}{sfx}.png", f"{poster_id}{sfx}_bg.png",
            f"{poster_id}{sfx}.json", f"{poster_id}{sfx}.svg"]


def _resolve_variant_sidecar(poster_id: str, variant_val) -> Path:
    """Return the sidecar Path for this variant, checking retained/ first
    (files there win if both exist - a transient state during migration).
    Returns the posters/ path even if it doesn't exist, so callers can
    .exists()-check."""
    sfx = _variant_suffix(variant_val)
    name = f"{poster_id}{sfx}.json"
    retained = _retained_dir() / name
    if retained.exists():
        return retained
    return root_path / "posters" / name


def _resolve_variant_bg(poster_id: str, variant_val) -> Path:
    sfx = _variant_suffix(variant_val)
    name = f"{poster_id}{sfx}_bg.png"
    retained = _retained_dir() / name
    if retained.exists():
        return retained
    return root_path / "posters" / name


def _is_variant_retained(poster_id: str, variant_val) -> bool:
    """Single source of truth: does a retained/index.jsonl entry exist?"""
    key = _variant_key(variant_val)
    return key in load_retained_variants(poster_id)


def _variant_has_any_signal(poster_id: str, variant_val,
                             kept: bool | None = None,
                             flagged: bool | None = None,
                             rated: bool | None = None) -> bool:
    """True iff any retention signal is active for this variant. Callers
    may pass already-computed booleans to save a few file reads."""
    key = _variant_key(variant_val)
    if kept is None:
        kept = key in load_kept_variants(poster_id)
    if flagged is None:
        flagged = key in load_flagged_variants(poster_id)
    if rated is None:
        rated = load_poster_ratings(poster_id).get(key) in RATINGS
    return bool(kept or flagged or rated)


def _build_retained_payload(poster_id: str, variant_val) -> dict:
    """Build the self-sufficient record written to retained/index.jsonl.
    Scrapes brief + design + final FLUX prompt from the run log so the
    payload survives any later log rotation."""
    sidecar = _resolve_variant_sidecar(poster_id, variant_val)
    sidecar_data = {}
    if sidecar.exists():
        try:
            sidecar_data = json.loads(sidecar.read_text())
        except json.JSONDecodeError:
            sidecar_data = {}
    log_path = _find_log_file(poster_id)
    log_inputs = {}
    if log_path is not None:
        log_inputs = _extract_image_inputs_from_log(log_path, variant_val)
    sfx = _variant_suffix(variant_val)
    return {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "poster_id": poster_id,
        "variant": variant_val,
        "sidecar_path": f"posters/retained/{poster_id}{sfx}.json",
        "bg_path": f"posters/retained/{poster_id}{sfx}_bg.png",
        "canvas": sidecar_data.get("canvas", {}),
        "template_id": sidecar_data.get("template_id"),
        "template_rating": sidecar_data.get("template_rating"),
        "brief": log_inputs.get("brief"),
        "design": log_inputs.get("design"),
        "final_flux_prompt": log_inputs.get("final_flux_prompt"),
        "log_path": str(log_path.relative_to(root_path)) if log_path else None,
    }


def _move_variant_files(poster_id: str, variant_val, direction: str) -> list:
    """Move PNG / bg PNG / sidecar / SVG between posters/ and posters/retained/.
    direction is 'to_retained' or 'from_retained'. Returns list of moved
    filenames (for logging). Missing files are skipped silently."""
    posters = root_path / "posters"
    retained = _retained_dir()
    retained.mkdir(parents=True, exist_ok=True)
    moved = []
    for name in _variant_filenames(poster_id, variant_val):
        if direction == "to_retained":
            src, dst = posters / name, retained / name
        else:
            src, dst = retained / name, posters / name
        if src.exists():
            try:
                shutil.move(str(src), str(dst))
                moved.append(name)
            except OSError as e:
                add_log(f"Retained move failed ({direction}) {name}: {e}")
    return moved


def _sync_variant_location(poster_id: str, variant_val,
                             kept: bool | None = None,
                             flagged: bool | None = None,
                             rated: bool | None = None,
                             kept_toggle_active: bool = False) -> None:
    """Reconcile a variant's location + index entry with its current signals.
    Call after any rating / flag / keep toggle.

    - If any signal is active: files move to retained/, index gets a record
      (new or updated with current kept/flagged/rated flags).
    - If no signal is active: files move back to posters/, index entry removed.

    kept_toggle_active is the explicit 📌 state for this variant - it is
    persisted on the retained index record so the gallery widget can render
    the right state without scraping logs.
    """
    has_signal = _variant_has_any_signal(poster_id, variant_val,
                                          kept=kept, flagged=flagged, rated=rated)
    currently_retained = _is_variant_retained(poster_id, variant_val)

    entries = _read_retained()
    match = [e for e in entries
             if e.get("poster_id") == poster_id and e.get("variant") == variant_val]
    others = [e for e in entries
              if not (e.get("poster_id") == poster_id and e.get("variant") == variant_val)]

    if has_signal:
        if not currently_retained:
            moved = _move_variant_files(poster_id, variant_val, "to_retained")
            add_log(f"Retained: moved {poster_id}{_variant_suffix(variant_val)} "
                    f"to retained ({len(moved)} files)")
            record = _build_retained_payload(poster_id, variant_val)
        else:
            # Preserve existing payload (ts, brief, design) but refresh kept flag.
            record = match[0] if match else _build_retained_payload(poster_id, variant_val)
        record["kept"] = bool(kept_toggle_active)
        others.append(record)
        _rewrite_retained(others)
    else:
        if currently_retained:
            moved = _move_variant_files(poster_id, variant_val, "from_retained")
            add_log(f"Retained: moved {poster_id}{_variant_suffix(variant_val)} "
                    f"back to posters/ ({len(moved)} files)")
        _rewrite_retained(others)


def load_poster_ratings(poster_id: str) -> dict:
    """Return {variant_key: rating} for the given poster. variant_key is the
    integer variant index, or the string 'single' for non-batch runs. Uses
    the LATEST event per (poster, variant)."""
    out: dict = {}
    path = _poster_ratings_path()
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("poster_id") != poster_id:
            continue
        r = d.get("rating")
        if r not in RATINGS:
            continue
        v = d.get("variant")
        key = "single" if v is None else v
        out[key] = r
    return out


def render_rating_widget(poster_id: str, variant_key, current: str = None,
                         flagged: bool = False, kept: bool = False) -> str:
    """Render the rating-buttons + flag + keep toggles + status-line HTML used
    by both the initial page render and the POST response. `variant_key` is an
    int or 'single'."""
    container_id = f"rate-wrap-{variant_key}"
    btns = []
    for r in ("loved", "preferred", "rejected"):
        selected = (current == r)
        bg = {
            "loved": "#ff2e7a",
            "preferred": "#2e8b57",
            "rejected": "#a83232",
        }[r] if selected else "transparent"
        fg = "#fff" if selected else "inherit"
        border = f"1.5px solid {bg if selected else 'var(--rule)'}"
        btns.append(
            f'<button type="button" class="btn" '
            f'style="flex:1 1 33%; font-size:0.66rem; padding:0.3rem 0.2rem; '
            f'background:{bg}; color:{fg}; border:{border}; '
            f'white-space:nowrap; text-align:center; overflow:hidden;" '
            f'hx-post="/rate/{poster_id}/{variant_key}/{r}" '
            f'hx-target="#{container_id}" hx-swap="outerHTML" '
            f'hx-trigger="click consume">'
            f'{RATING_ICONS[r]} {RATING_LABELS[r]}</button>'
        )
    flag_bg = "#d4a017" if flagged else "transparent"
    flag_fg = "#fff" if flagged else "inherit"
    flag_border = f"1.5px solid {flag_bg if flagged else 'var(--rule)'}"
    flag_label = "🚩🖼 flagged as good image" if flagged else "🚩🖼 flag as good image"
    flag_btn = (
        f'<button type="button" class="btn" '
        f'style="width:100%; font-size:0.66rem; padding:0.3rem 0.2rem; margin-top:0.3rem; '
        f'background:{flag_bg}; color:{flag_fg}; border:{flag_border}; '
        f'white-space:nowrap; text-align:center; overflow:hidden;" '
        f'hx-post="/flag-good-image/{poster_id}/{variant_key}" '
        f'hx-target="#{container_id}" hx-swap="outerHTML" '
        f'hx-trigger="click consume">'
        f'{flag_label}</button>'
    )
    # Keep toggle: marks the variant as explicitly kept. The move into
    # posters/retained/ is driven by _sync_variant_location and also
    # happens for any rating or flag.
    keep_bg = "#1a6fd4" if kept else "transparent"
    keep_fg = "#fff" if kept else "inherit"
    keep_border = f"1.5px solid {keep_bg if kept else 'var(--rule)'}"
    keep_label = "📌 kept (in retained archive)" if kept else "📌 keep (move to retained)"
    keep_btn = (
        f'<button type="button" class="btn" '
        f'style="width:100%; font-size:0.66rem; padding:0.3rem 0.2rem; margin-top:0.3rem; '
        f'background:{keep_bg}; color:{keep_fg}; border:{keep_border}; '
        f'white-space:nowrap; text-align:center; overflow:hidden;" '
        f'hx-post="/keep/{poster_id}/{variant_key}" '
        f'hx-target="#{container_id}" hx-swap="outerHTML" '
        f'hx-trigger="click consume">'
        f'{keep_label}</button>'
    )
    status = ""
    if current:
        status = (f'<div style="font-size:0.65rem; color:var(--muted); margin-top:0.3rem;">'
                  f'Rated as <strong>{RATING_LABELS[current]}</strong> &middot; '
                  f'template-level stored in data/template_ratings.jsonl</div>')
    return (
        f'<div id="{container_id}">'
        f'<div style="display:flex; gap:0.3rem; align-items:center; margin-top:0.2rem;">'
        f'{"".join(btns)}</div>{flag_btn}{keep_btn}{status}</div>'
    )


@app.post("/rate/{poster_id}/{variant}/{rating}")
async def rate_variant(poster_id: str, variant: str, rating: str):
    """Rate a generated poster variant. Rating flows both to the template
    aggregate (data/template_ratings.jsonl) and the per-variant log
    (logs/poster_ratings.jsonl). Variant is an integer index or 'single'.
    Any rating (including rejected) moves the variant into retained/."""
    if rating not in RATINGS:
        return HTMLResponse(f"Invalid rating: {rating}", status_code=400)

    if variant == "single":
        variant_val = None
        variant_key = "single"
    else:
        try:
            variant_val = int(variant)
        except ValueError:
            return HTMLResponse("Invalid variant", status_code=400)
        variant_key = variant_val

    sidecar = _resolve_variant_sidecar(poster_id, variant_val)
    if not sidecar.exists():
        return HTMLResponse(f"Sidecar not found: {sidecar.name}", status_code=404)

    data = json.loads(sidecar.read_text())
    template_id = data.get("template_id")
    if not template_id:
        return HTMLResponse("No template_id recorded for this variant", status_code=400)

    _update_template_rating(template_id, rating)
    _log_poster_rating(poster_id, variant_val, template_id, rating)

    flagged = variant_key in load_flagged_variants(poster_id)
    kept = variant_key in load_kept_variants(poster_id)
    _sync_variant_location(poster_id, variant_val,
                           kept=kept, flagged=flagged, rated=True,
                           kept_toggle_active=kept)
    return HTMLResponse(render_rating_widget(
        poster_id, variant_key, current=rating, flagged=flagged, kept=kept))


@app.post("/flag-good-image/{poster_id}/{variant}")
async def flag_good_image(poster_id: str, variant: str):
    """Toggle the 'good image' flag for a poster variant. When flagged, copies
    the raw background image into data/image_good_examples/ and appends a record
    to data/image_good_examples/index.jsonl containing the final FLUX prompt
    and every upstream input that shaped it (design input, system prompt,
    design LLM output, regional calm prompt). Re-clicking unflags and removes
    both the record and the image copy."""
    if variant == "single":
        variant_val = None
        variant_key = "single"
    else:
        try:
            variant_val = int(variant)
        except ValueError:
            return HTMLResponse("Invalid variant", status_code=400)
        variant_key = variant_val

    sidecar = _resolve_variant_sidecar(poster_id, variant_val)

    entries = _read_flagged()
    already = [e for e in entries if e.get("poster_id") == poster_id
               and (e.get("variant") == variant_val)]
    ratings = load_poster_ratings(poster_id)
    current_rating = ratings.get(variant_key)

    flagged_dir = _flagged_images_dir()

    if already:
        # Toggle off - remove the copied image too
        for e in already:
            rel = e.get("image")
            if rel:
                copy_path = flagged_dir / rel
                if copy_path.exists():
                    try:
                        copy_path.unlink()
                    except OSError:
                        pass
        remaining = [e for e in entries
                     if not (e.get("poster_id") == poster_id
                             and e.get("variant") == variant_val)]
        _rewrite_flagged(remaining)
        add_log(f"Gallery: unflagged good-image {poster_id} v{variant}")
        kept = variant_key in load_kept_variants(poster_id)
        _sync_variant_location(poster_id, variant_val,
                               kept=kept, flagged=False,
                               rated=current_rating in RATINGS,
                               kept_toggle_active=kept)
        return HTMLResponse(render_rating_widget(
            poster_id, variant_key, current=current_rating, flagged=False, kept=kept))

    # Toggle on - gather payload
    sidecar_data = {}
    if sidecar.exists():
        try:
            sidecar_data = json.loads(sidecar.read_text())
        except json.JSONDecodeError:
            sidecar_data = {}

    log_path = _find_log_file(poster_id)
    log_inputs = {}
    if log_path is not None:
        log_inputs = _extract_image_inputs_from_log(log_path, variant_val)

    # Copy the raw background image (no text overlay) into the good-examples
    # folder so the JSONL and its images travel together.
    src_bg = _resolve_variant_bg(poster_id, variant_val)
    copied_rel = None
    if src_bg.exists():
        flagged_dir.mkdir(parents=True, exist_ok=True)
        copy_name = _flagged_image_copy_name(poster_id, variant_val)
        try:
            shutil.copy2(src_bg, flagged_dir / copy_name)
            copied_rel = copy_name
        except OSError as e:
            add_log(f"Gallery: flag copy failed {src_bg.name}: {e}")

    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "poster_id": poster_id,
        "variant": variant_val,
        "image": copied_rel,
        "source_background_path": str(src_bg),
        "canvas": sidecar_data.get("canvas", {}),
        "template_id": sidecar_data.get("template_id"),
        "log_path": str(log_path) if log_path else None,
        **log_inputs,
    }
    entries.append(record)
    _rewrite_flagged(entries)
    add_log(f"Gallery: flagged good-image {poster_id} v{variant}")
    kept = variant_key in load_kept_variants(poster_id)
    _sync_variant_location(poster_id, variant_val,
                           kept=kept, flagged=True,
                           rated=current_rating in RATINGS,
                           kept_toggle_active=kept)
    return HTMLResponse(render_rating_widget(
        poster_id, variant_key, current=current_rating, flagged=True, kept=kept))


@app.post("/keep/{poster_id}/{variant}")
async def keep_variant(poster_id: str, variant: str):
    """Toggle the 'keep' flag for a poster variant. Sets/clears the `kept`
    flag on the retained/index.jsonl record for this variant. Moves the
    variant into posters/retained/ if it isn't there already, or back out
    to posters/ if this toggle-off was the last retention signal."""
    if variant == "single":
        variant_val = None
        variant_key = "single"
    else:
        try:
            variant_val = int(variant)
        except ValueError:
            return HTMLResponse("Invalid variant", status_code=400)
        variant_key = variant_val

    ratings = load_poster_ratings(poster_id)
    current_rating = ratings.get(variant_key)
    flagged = variant_key in load_flagged_variants(poster_id)
    currently_kept = variant_key in load_kept_variants(poster_id)
    new_kept = not currently_kept

    _sync_variant_location(poster_id, variant_val,
                           kept=new_kept, flagged=flagged,
                           rated=current_rating in RATINGS,
                           kept_toggle_active=new_kept)
    add_log(f"Gallery: {'kept' if new_kept else 'unkept'} {poster_id} v{variant}")
    return HTMLResponse(render_rating_widget(
        poster_id, variant_key, current=current_rating,
        flagged=flagged, kept=new_kept))


# Pipeline options — UI currently only exposes "standard" (visual-pick multi-variant with
# sidecar + SVG export). The other branches below are retained for developer/debug use
# but are not offered in the UI forms as of 2026-04-16:
#   - "postrender": pipeline_postrender.py — has VLM refinement loop; superseded by the
#     SVG + Inkscape workflow. Does NOT write sidecars, so the SVG button will 404.
#   - "compare": runs LoRA + base model side-by-side. LoRA path is stale (see
#     memory/project_lora_training_status.md). Kept for future A/B work if LoRA returns.
# To re-enable either, add the corresponding <option> back to step_review.html,
# upload_json.html, and results.html regenerate form.
async def run_pipeline(poster_id: str, poster_json: dict, pipeline_type: str, num_variants: int, refine_iterations: int = 1):
    JOBS[poster_id]["status"] = "running"
    add_log(f"Job {poster_id[:8]} started")

    def on_stage(stage: str):
        JOBS[poster_id]["stage"] = stage

    def on_variant_done(variant_idx: int, path: str):
        JOBS[poster_id]["variants_done"].append({"idx": variant_idx, "path": path})

    try:
        if pipeline_type == "postrender":
            result = await asyncio.to_thread(
                pipeline_postrender, poster_input=poster_json,
                output_path=str(root_path / "posters" / f"{poster_id}.png"), on_stage=on_stage,
                num_variants=num_variants, on_variant_done=on_variant_done,
                refine_iterations=refine_iterations,
            )
        elif pipeline_type == "compare":
            # Run LoRA then base model sequentially to avoid concurrent diffusers OOM
            from utilities.config import LLM_BASE_MODEL
            results = []
            for kwargs in [
                dict(poster_input={**poster_json, "poster_id": poster_id + "_lora"},
                     output_path=str(root_path / "posters" / f"{poster_id}_lora.png"),
                     on_stage=on_stage, on_variant_done=on_variant_done),
                dict(poster_input={**poster_json, "poster_id": poster_id + "_base"},
                     output_path=str(root_path / "posters" / f"{poster_id}_base.png"),
                     on_stage=on_stage, on_variant_done=on_variant_done,
                     design_model=LLM_BASE_MODEL, layout_model=LLM_BASE_MODEL),
            ]:
                try:
                    r = await asyncio.to_thread(pipeline_main, **kwargs)
                    results.append(str(r))
                except Exception as e:
                    results.append(str(e))
            result = results
        elif num_variants > 1:
            result = await asyncio.to_thread(
                pipeline_main, poster_input=poster_json,
                output_path=str(root_path / "posters" / f"{poster_id}.png"),
                num_variants=num_variants, on_stage=on_stage,
                on_variant_done=on_variant_done,
            )
        else:
            result = await asyncio.to_thread(
                pipeline_main, poster_input=poster_json,
                output_path=str(root_path / "posters" / f"{poster_id}.png"), on_stage=on_stage,
            )

        JOBS[poster_id]["status"] = "complete"
        JOBS[poster_id]["stage"] = "done"
        JOBS[poster_id]["result"] = str(result)
        add_log(f"Job {poster_id[:8]} completed")
    except Exception as e:
        JOBS[poster_id]["status"] = "error"
        import traceback
        print(traceback.format_exc())
        add_log(f"ERROR Job {poster_id[:8]} failed — {e}")


def _queue_fanout_as_batch(expanded_briefs: list[dict], num_variants: int,
                           background_tasks, origin: str) -> str:
    """Route an expanded per-style brief set through the batch dashboard.

    Wizard and upload-JSON paths call this when style fan-out produced 2+ briefs.
    Reuses run_batch_phase_gated so the dashboard, persistence, and summary
    writing all work identically to a CLI-uploaded batch.
    """
    parsed = [{"filename": f"{b['poster_id']}.json", "poster_json": b}
              for b in expanded_briefs]
    batch_id = uuid.uuid4().hex[:12]
    BATCHES[batch_id] = {
        "id": batch_id,
        "status": "queued",
        "started_at": datetime.now().isoformat(),
        "num_variants": num_variants,
        "num_briefs": len(parsed),
        "briefs": [
            {"filename": b["filename"], "poster_id": b["poster_json"]["poster_id"],
             "status": "pending", "stage": None, "result": None, "error": None}
            for b in parsed
        ],
        "parse_errors": [],
        "run_dir": None,
        "phase": None,
        "phase_started_at": None,
        "origin": origin,  # "wizard" | "upload_json" — trace where the batch came from
    }
    background_tasks.add_task(run_batch_phase_gated, batch_id, parsed, num_variants)
    add_log(f"Batch {batch_id} queued from {origin} fan-out "
            f"({len(parsed)} styles x {num_variants} variants)")
    return batch_id


# ── Batch upload (phase-gated runner) ──

@app.get("/upload-batch-json", response_class=HTMLResponse)
async def upload_batch_page(request: Request):
    return templates.TemplateResponse(request, "upload_batch.html", {
        "request": request,
        "submit_token": uuid.uuid4().hex,
    })


@app.post("/upload-batch-json", response_class=HTMLResponse)
async def upload_batch_submit(request: Request, background_tasks: BackgroundTasks,
                              briefs: list[UploadFile] = File(...),
                              num_variants: int = Form(2),
                              submit_token: str = Form("")):
    """Accept N JSON files, validate them, queue a phase-gated batch run."""
    from fastapi.responses import RedirectResponse
    # Idempotency: if this form's token already produced a batch, redirect to
    # it instead of queueing a duplicate. Guards browser refresh replay.
    if submit_token and submit_token in SUBMIT_TOKENS:
        existing_batch_id = SUBMIT_TOKENS[submit_token]
        return RedirectResponse(url=f"/batch/{existing_batch_id}", status_code=303)

    from generation.style_fanout import expand_brief_styles
    parsed: list[dict] = []
    errors: list[str] = []
    for f in briefs:
        try:
            raw = await f.read()
            data = json.loads(raw.decode("utf-8"))
            if not data.get("poster_id"):
                data["poster_id"] = f"{Path(f.filename).stem}-{uuid.uuid4().hex[:8]}"
            # Minimal shape check
            for key in ("canvas", "style", "elements"):
                if key not in data:
                    raise ValueError(f"missing required key: {key}")
            # Per-style fan-out: expand before queueing. One uploaded file may
            # produce N briefs if its style.style_mode=per_style.
            for sub in expand_brief_styles(data, style_registry=_STYLE_REGISTRY):
                # Label expanded children with the original filename + style slug
                # so the dashboard still traces back to the source file.
                sub_filename = f.filename
                if sub["poster_id"] != data["poster_id"]:
                    stem = Path(f.filename).stem
                    suffix = sub["poster_id"].rsplit("__", 1)[-1]
                    sub_filename = f"{stem}__{suffix}.json"
                parsed.append({"filename": sub_filename, "poster_json": sub})
        except Exception as e:
            errors.append(f"{f.filename}: {type(e).__name__}: {e}")

    if not parsed:
        return templates.TemplateResponse(request, "upload_batch.html", {
            "request": request, "errors": errors,
            "error_summary": "No valid briefs - fix and resubmit.",
            "submit_token": submit_token or uuid.uuid4().hex,
        })

    batch_id = uuid.uuid4().hex[:12]
    started_at = datetime.now().isoformat()
    BATCHES[batch_id] = {
        "id": batch_id,
        "status": "queued",
        "started_at": started_at,
        "num_variants": num_variants,
        "num_briefs": len(parsed),
        "briefs": [
            {"filename": b["filename"], "poster_id": b["poster_json"]["poster_id"],
             "status": "pending", "stage": None, "result": None, "error": None}
            for b in parsed
        ],
        "parse_errors": errors,
        "run_dir": None,
        "phase": None,
        "phase_started_at": None,
    }
    if submit_token:
        SUBMIT_TOKENS[submit_token] = batch_id
    background_tasks.add_task(run_batch_phase_gated, batch_id, parsed, num_variants)
    add_log(f"Batch {batch_id} queued ({len(parsed)} briefs x {num_variants} variants)")
    # Redirect so the dashboard URL is bookmarkable and browser refresh doesn't
    # resubmit the form.
    return RedirectResponse(url=f"/batch/{batch_id}", status_code=303)


def _attach_batch_rating_widgets(batch: dict) -> None:
    """Compute rating widgets per variant per brief. Mutates batch in place
    so both the dashboard and status-fragment routes render identically.
    """
    for b in batch.get("briefs") or []:
        result = b.get("result") or {}
        if not result:
            b["rating_widgets"] = {}
            continue
        ratings = load_poster_ratings(b["poster_id"])
        flagged = load_flagged_variants(b["poster_id"])
        kept = load_kept_variants(b["poster_id"])
        widgets = {}
        for vidx in result.keys():
            # ratings keys are ints from load_poster_ratings
            try:
                key_int = int(vidx)
            except (TypeError, ValueError):
                key_int = vidx
            widgets[vidx] = render_rating_widget(
                b["poster_id"], key_int, current=ratings.get(key_int),
                flagged=(key_int in flagged), kept=(key_int in kept))
        b["rating_widgets"] = widgets


@app.get("/batch/{batch_id}", response_class=HTMLResponse)
async def batch_dashboard(request: Request, batch_id: str):
    batch = BATCHES.get(batch_id)
    if not batch:
        return HTMLResponse("<p>Batch not found</p>", status_code=404)
    _attach_batch_rating_widgets(batch)
    return templates.TemplateResponse(request, "batch_dashboard.html", {
        "request": request, "batch": batch,
    })


@app.get("/batches", response_class=HTMLResponse)
async def batches_list(request: Request):
    """List the ten most recent batches from this server-process lifetime."""
    items = sorted(
        BATCHES.values(),
        key=lambda b: b.get("started_at", ""),
        reverse=True,
    )[:10]
    return templates.TemplateResponse(request, "batches_list.html", {
        "request": request, "batches": items,
    })


def _scan_poster_dir(scan_dir: Path, url_prefix: str) -> list:
    """Return a list of poster groups found in scan_dir. Shared by the main
    gallery and the retained page. url_prefix is the static-mount path each
    filename should hang off (e.g. '/posters' or '/posters/retained')."""
    groups: dict[str, list[dict]] = {}
    if not scan_dir.exists():
        return []
    for png in scan_dir.glob("*.png"):
        if not png.is_file():
            continue
        name = png.stem
        if name.endswith("_bg"):
            continue
        if "_v" in name:
            pid, _, vstr = name.rpartition("_v")
            try:
                vidx = int(vstr)
            except ValueError:
                continue
        else:
            pid, vidx = name, 0
        mtime = png.stat().st_mtime
        sidecar_path = scan_dir / f"{name}.json"
        has_sidecar = sidecar_path.exists()
        template_id = None
        template_rating = None
        if has_sidecar:
            try:
                side = json.loads(sidecar_path.read_text())
                template_id = side.get("template_id")
                template_rating = side.get("template_rating")
            except (json.JSONDecodeError, OSError):
                pass
        groups.setdefault(pid, []).append({
            "variant": vidx,
            "filename": png.name,
            "url_prefix": url_prefix,
            "has_sidecar": has_sidecar,
            "template_id": template_id,
            "template_rating": template_rating,
            "mtime": mtime,
        })
    for pid, variants in groups.items():
        variants.sort(key=lambda v: v["variant"])
    posters = []
    for pid, variants in groups.items():
        if "__" in pid:
            display, _, run_suffix = pid.rpartition("__")
        else:
            display, run_suffix = pid, ""
        posters.append({
            "poster_id": pid,
            "display_name": display,
            "run_suffix": run_suffix,
            "variants": variants,
            "mtime": max(v["mtime"] for v in variants),
        })
    posters.sort(key=lambda p: p["mtime"], reverse=True)
    for p in posters:
        ratings = load_poster_ratings(p["poster_id"])
        flagged = load_flagged_variants(p["poster_id"])
        kept = load_kept_variants(p["poster_id"])
        for v in p["variants"]:
            v["rating_widget"] = render_rating_widget(
                p["poster_id"], v["variant"], current=ratings.get(v["variant"]),
                flagged=(v["variant"] in flagged), kept=(v["variant"] in kept))
    return posters


@app.get("/gallery", response_class=HTMLResponse)
async def gallery(request: Request):
    """Show every disposable poster variant in the posters/ dir (retained
    variants live under posters/retained/ and appear on /retained instead).
    Filesystem is source of truth - no JOBS/BATCHES dependency."""
    posters = _scan_poster_dir(root_path / "posters", "/posters")
    return templates.TemplateResponse(request, "gallery.html", {
        "request": request, "posters": posters,
    })


@app.get("/retained", response_class=HTMLResponse)
async def retained_gallery(request: Request):
    """Show every retained poster variant (kept / flagged / rated). Same
    widgets as /gallery, minus the flush button. Files live under
    posters/retained/ with a per-variant record in retained/index.jsonl
    carrying the regenerate payload (brief, design, final FLUX prompt)."""
    posters = _scan_poster_dir(_retained_dir(), "/posters/retained")
    return templates.TemplateResponse(request, "retained.html", {
        "request": request, "posters": posters,
    })


def _remove_retained_index_entries(poster_id: str, variant_val=None) -> int:
    """Drop retained/index.jsonl entries for a poster_id (all variants if
    variant_val is unset, else just that variant). Returns count removed."""
    entries = _read_retained()
    if variant_val is None:
        keep = [e for e in entries if e.get("poster_id") != poster_id]
    else:
        keep = [e for e in entries
                if not (e.get("poster_id") == poster_id
                        and e.get("variant") == variant_val)]
    removed = len(entries) - len(keep)
    if removed:
        _rewrite_retained(keep)
    return removed


@app.post("/gallery/delete-variant")
async def gallery_delete_variant(request: Request, poster_id: str = Form(...),
                                 variant: int = Form(...),
                                 source: str = Form("gallery")):
    """Delete a single variant: its PNG, _bg PNG, sidecar JSON, SVG - from
    whichever location it lives in. `source` controls the redirect target
    so the retained page doesn't bounce users to /gallery."""
    removed = []
    for name in _variant_filenames(poster_id, variant):
        for directory in (root_path / "posters", _retained_dir()):
            p = directory / name
            if p.exists():
                p.unlink()
                removed.append(name)
    _remove_retained_index_entries(poster_id, variant)
    add_log(f"Gallery: deleted variant {poster_id}_v{variant} ({len(removed)} files)")
    redirect = "/retained" if source == "retained" else "/gallery"
    return HTMLResponse("", status_code=200, headers={"HX-Redirect": redirect})


@app.post("/gallery/delete-poster")
async def gallery_delete_poster(request: Request, poster_id: str = Form(...),
                                source: str = Form("gallery")):
    """Delete every file for a poster_id from posters/ and posters/retained/."""
    removed = []
    for directory in (root_path / "posters", _retained_dir()):
        if not directory.exists():
            continue
        for p in directory.glob(f"{poster_id}_v*"):
            if p.is_file():
                p.unlink()
                removed.append(p.name)
        for name in (f"{poster_id}.png", f"{poster_id}_bg.png",
                     f"{poster_id}.json", f"{poster_id}.svg"):
            p = directory / name
            if p.exists():
                p.unlink()
                removed.append(name)
    _remove_retained_index_entries(poster_id)
    add_log(f"Gallery: deleted poster {poster_id} ({len(removed)} files)")
    redirect = "/retained" if source == "retained" else "/gallery"
    return HTMLResponse("", status_code=200, headers={"HX-Redirect": redirect})


def _plan_flush(keep_days: int = 2) -> dict:
    """Build a plan for /gallery flush without deleting anything.

    Returns {
      delete: list[Path],   # paths that would be removed
      keep:   dict,         # reason -> count (fresh / retained_dir)
      bytes:  int,          # total bytes that would be freed
    }

    Retention signals (kept / flagged / loved / preferred / rejected) no
    longer need survival checks here - those variants live under
    posters/retained/ and this sweep only touches posters/ (top level),
    ui/rendered/, runs/, and legacy logs/. Files in retained/ are
    untouched.
    """
    import time
    cutoff = time.time() - keep_days * 86400

    delete: list = []
    total_bytes = 0
    kept = {"fresh": 0, "retained_dir": 0}

    # Posters dir (top level only - posters/retained/ is skipped).
    posters_dir = root_path / "posters"
    retained_root = _retained_dir()
    if posters_dir.exists():
        for p in posters_dir.iterdir():
            if p == retained_root:
                kept["retained_dir"] += 1
                continue
            if not p.is_file():
                continue
            if p.stat().st_mtime >= cutoff:
                kept["fresh"] += 1
                continue
            delete.append(p)
            total_bytes += p.stat().st_size

    # Rendered text-layer intermediates: no survival criteria other than fresh.
    rendered_dir = root_path / "ui" / "rendered"
    if rendered_dir.exists():
        for p in rendered_dir.iterdir():
            if not p.is_file():
                continue
            if p.stat().st_mtime >= cutoff:
                kept["fresh"] += 1
                continue
            delete.append(p)
            total_bytes += p.stat().st_size

    # Per-run log dirs: same cutoff.
    runs_dir = root_path / "runs"
    if runs_dir.exists():
        for run in runs_dir.iterdir():
            if not run.is_dir():
                continue
            if run.stat().st_mtime >= cutoff:
                kept["fresh"] += 1
                continue
            # Walk this run dir - delete all files inside
            for p in run.rglob("*"):
                if p.is_file():
                    delete.append(p)
                    total_bytes += p.stat().st_size

    # Top-level logs/ (legacy + wizard single-poster runs)
    legacy_logs = root_path / "logs"
    if legacy_logs.exists():
        for p in legacy_logs.iterdir():
            if not p.is_file():
                continue
            # Preserve the aggregated jsonl files (template_ratings, poster_ratings, etc)
            if p.suffix == ".jsonl":
                continue
            if p.stat().st_mtime >= cutoff:
                kept["fresh"] += 1
                continue
            delete.append(p)
            total_bytes += p.stat().st_size

    retained_count = len(_read_retained())
    return {"delete": delete, "keep": kept, "bytes": total_bytes,
            "keep_days": keep_days,
            "retained_count": retained_count}


@app.post("/gallery/flush/preview", response_class=HTMLResponse)
async def gallery_flush_preview(request: Request, keep_days: int = Form(2)):
    """Dry-run: show what the flush would delete. No files removed."""
    plan = _plan_flush(keep_days=keep_days)
    mb = plan["bytes"] / (1024 * 1024)
    html = (
        f'<div style="padding:0.75rem; background:#fff8eb; border:1.5px solid var(--accent); '
        f'border-radius:4px; font-size:0.7rem; line-height:1.6;">'
        f'<b>Flush preview (keeping last {keep_days} day(s))</b><br>'
        f'Would delete <b>{len(plan["delete"])}</b> files '
        f'(<b>{mb:.1f} MB</b>).<br>'
        f'Preserved: <b>{plan["keep"]["fresh"]}</b> fresh (within cutoff).<br>'
        f'Retained archive (posters/retained/): <b>{plan["retained_count"]}</b> variant(s), '
        f'untouched.<br><br>'
        f'<button class="btn" style="background:var(--error,#c0392b); color:white; '
        f'border-color:var(--error,#c0392b); font-size:0.65rem;" '
        f'hx-post="/gallery/flush" hx-vals=\'{{"keep_days": {keep_days}}}\' '
        f'hx-confirm="Permanently delete {len(plan["delete"])} files ({mb:.1f} MB)?" '
        f'hx-target="#flush-panel" hx-swap="innerHTML">Confirm delete</button> '
        f'<button class="btn ghost" style="font-size:0.65rem;" '
        f'hx-get="/gallery/flush/clear" hx-target="#flush-panel" hx-swap="innerHTML">Cancel</button>'
        f'</div>'
    )
    return HTMLResponse(html)


@app.post("/gallery/flush", response_class=HTMLResponse)
async def gallery_flush(request: Request, keep_days: int = Form(2)):
    """Actually delete. Returns a summary fragment."""
    plan = _plan_flush(keep_days=keep_days)
    deleted = 0
    failed = 0
    for p in plan["delete"]:
        try:
            p.unlink()
            deleted += 1
        except OSError:
            failed += 1
    # Sweep empty run subdirs (logs/ and the run itself).
    runs_dir = root_path / "runs"
    if runs_dir.exists():
        for run in list(runs_dir.iterdir()):
            if not run.is_dir():
                continue
            try:
                # Remove nested empty dirs first
                for sub in sorted(run.rglob("*"), reverse=True):
                    if sub.is_dir() and not any(sub.iterdir()):
                        sub.rmdir()
                if not any(run.iterdir()):
                    run.rmdir()
            except OSError:
                pass

    mb = plan["bytes"] / (1024 * 1024)
    add_log(f"Gallery flush: deleted {deleted} files ({mb:.1f} MB), "
            f"{failed} failed, kept {keep_days} days (retained/ untouched)")
    html = (
        f'<div style="padding:0.75rem; background:#e8f5e9; border:1.5px solid #2e7d32; '
        f'border-radius:4px; font-size:0.7rem;">'
        f'Flushed <b>{deleted}</b> files (<b>{mb:.1f} MB</b>). '
        f'{f"<b>{failed}</b> failed." if failed else ""} '
        f'<a href="/gallery" style="margin-left:0.5rem;">Refresh gallery</a>'
        f'</div>'
    )
    return HTMLResponse(html)


@app.get("/gallery/flush/clear", response_class=HTMLResponse)
async def gallery_flush_clear(request: Request):
    return HTMLResponse("")


@app.get("/batch/{batch_id}/summary")
async def batch_summary_download(batch_id: str):
    """Serve the batch's summary.md file."""
    batch = BATCHES.get(batch_id)
    if not batch or not batch.get("summary_path"):
        return HTMLResponse("<p>Summary not available yet</p>", status_code=404)
    path = root_path / batch["summary_path"]
    if not path.exists():
        return HTMLResponse("<p>Summary file missing</p>", status_code=404)
    return FileResponse(path=path, filename=f"batch_{batch_id}_summary.md",
                        media_type="text/markdown")


@app.get("/batch/{batch_id}/status", response_class=HTMLResponse)
async def batch_status_fragment(request: Request, batch_id: str):
    batch = BATCHES.get(batch_id)
    if not batch:
        return HTMLResponse("")
    _attach_batch_rating_widgets(batch)
    response = templates.TemplateResponse(request, "batch_dashboard_fragment.html", {
        "request": request, "batch": batch,
    })
    # Once the batch reaches a terminal state, tell HTMX to stop polling by
    # removing the triggering element's interval via HX-Reswap header. The
    # dashboard template also re-renders without the trigger on a full page
    # load, so this covers the case where the user is watching live.
    if batch.get("status") in ("complete", "error"):
        # 'none swap:0s' effectively cancels further auto-triggered polls by
        # the surrounding hx-trigger="every 2s" when combined with the
        # dashboard template's condition on page reload.
        response.headers["HX-Trigger-After-Swap"] = "batch-terminal"
    return response


def run_batch_phase_gated(batch_id: str, parsed: list[dict], num_variants: int):
    """Background task: drive all briefs through the three phases.
    Reuses Pipeline.phase_* methods directly to avoid shelling out.
    Updates BATCHES[batch_id] as progress advances.

    Declared sync so FastAPI's BackgroundTasks runs it in a threadpool rather
    than awaiting it on the main event loop. The phase_* methods block on
    HTTP/disk/CPU, so running them as async would freeze every other request
    for the duration of the batch.
    """
    from generation.pipeline import Pipeline
    from concurrent.futures import ThreadPoolExecutor, as_completed

    batch = BATCHES[batch_id]
    batch["status"] = "running"
    run_dir = root_path / "runs" / datetime.now().strftime("%Y-%m-%d_%H%M")
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    os.environ["POSTER_LOG_DIR"] = str(run_dir / "logs")
    # Write poster outputs to the standard posters/ dir so the existing
    # /posters static mount serves them. run_dir only holds the logs.
    posters_dir = root_path / "posters"
    posters_dir.mkdir(parents=True, exist_ok=True)
    batch["run_dir"] = str(run_dir)
    batch["posters_dir"] = str(posters_dir)

    def _set_brief_status(match_id: str, **updates):
        # `match_id` is whatever poster_id the brief currently has in the
        # dict - i.e. the id used to *find* the brief. `updates` may include
        # a new `poster_id` to rename the brief going forward.
        for b in batch["briefs"]:
            if b["poster_id"] == match_id:
                b.update(updates)
                return

    try:
        # Build one Pipeline per brief up front, carry its slot through phases.
        pipes: list[dict] = []
        # Prefix poster_ids with a short batch-id slug so successive runs
        # of the same brief don't overwrite each other's PNGs/sidecars and
        # every run is preserved in the gallery.
        run_prefix = batch_id[:6]
        for p in parsed:
            brief = p["poster_json"]
            original_poster_id = brief["poster_id"]
            # Tag a unique, collision-free poster_id onto this run's pipeline.
            unique_poster_id = f"{original_poster_id}__{run_prefix}"
            brief["poster_id"] = unique_poster_id
            pipe = Pipeline(poster_input=brief)
            # Keep the original poster_id discoverable on the batch briefs
            # list so the dashboard shows the name the user actually typed.
            _set_brief_status(original_poster_id,
                              status="queued",
                              poster_id=unique_poster_id,
                              original_poster_id=original_poster_id)
            pipes.append({
                "pipeline": pipe,
                "poster_id": unique_poster_id,
                "original_poster_id": original_poster_id,
                "brief": brief,
                "out_path": posters_dir / f"{unique_poster_id}.png",
                "designs": None, "layouts": None, "bgs": None,
            })

        # Phase 1: design + visual-pick layout, concurrent across briefs.
        batch["phase"] = "design+layout"
        batch["phase_started_at"] = datetime.now().isoformat()
        add_log(f"Batch {batch_id} phase 1 (design+layout)")

        def _phase1(p):
            _set_brief_status(p["poster_id"], status="design+layout", stage="design")
            d, l = p["pipeline"].phase_design_and_layout(num_variants)
            p["designs"] = d
            p["layouts"] = l
            _set_brief_status(p["poster_id"], status="layout_done", stage="image_pending")

        def _run_p1(p):
            # Swallow the failure locally so one bad brief doesn't abort the
            # phase. The brief is already marked failed and will be skipped
            # by phase 2's `if not p.get("designs")` gate.
            try:
                _phase1(p)
            except Exception as e:
                import traceback
                _set_brief_status(p["poster_id"], status="failed",
                                  error=f"phase1: {type(e).__name__}: {e}")
                add_log(f"Batch {batch_id} phase1 FAIL {p['poster_id']}: {type(e).__name__}: {e}")
                print(f"[batch {batch_id}] phase1 FAIL {p['poster_id']}", file=sys.stderr)
                print(traceback.format_exc(), file=sys.stderr)

        with ThreadPoolExecutor(max_workers=max(1, len(pipes))) as pool:
            list(pool.map(lambda p: (_run_p1(p) if p.get("pipeline") else None), pipes))

        # Phase 2: image gen sequentially across all (brief, variant) pairs.
        batch["phase"] = "image_gen"
        batch["phase_started_at"] = datetime.now().isoformat()
        add_log(f"Batch {batch_id} phase 2 (image gen, sequential)")

        for p in pipes:
            if not p.get("designs"):
                continue  # earlier failure; skip
            _set_brief_status(p["poster_id"], status="image_gen", stage="image")
            bgs = {}
            try:
                for i in range(num_variants):
                    bgs[i] = p["pipeline"].phase_image_gen(p["designs"], p["layouts"], i)
                p["bgs"] = bgs
                _set_brief_status(p["poster_id"], status="image_done", stage="finish_pending")
            except Exception as e:
                import traceback
                _set_brief_status(p["poster_id"], status="failed",
                                  error=f"phase2: {type(e).__name__}: {e}")
                add_log(f"Batch {batch_id} phase2 FAIL {p['poster_id']}: {type(e).__name__}: {e}")
                print(f"[batch {batch_id}] phase2 FAIL {p['poster_id']}", file=sys.stderr)
                print(traceback.format_exc(), file=sys.stderr)

        # Phase 3: VLM + typography + render + compose, concurrent across all variants.
        batch["phase"] = "finish"
        batch["phase_started_at"] = datetime.now().isoformat()
        add_log(f"Batch {batch_id} phase 3 (finish)")

        def _phase3(p):
            _set_brief_status(p["poster_id"], status="finish", stage="vlm+typo+render")
            try:
                res = p["pipeline"].phase_finish(p["designs"], p["layouts"], p["bgs"],
                                                  str(p["out_path"]))
                _set_brief_status(p["poster_id"], status="complete", stage="done",
                                  result={k: str(v) for k, v in res.items()})
            except Exception as e:
                import traceback
                _set_brief_status(p["poster_id"], status="failed",
                                  error=f"phase3: {type(e).__name__}: {e}")
                add_log(f"Batch {batch_id} phase3 FAIL {p['poster_id']}: {type(e).__name__}: {e}")
                print(f"[batch {batch_id}] phase3 FAIL {p['poster_id']}", file=sys.stderr)
                print(traceback.format_exc(), file=sys.stderr)

        ready = [p for p in pipes if p.get("bgs")]
        with ThreadPoolExecutor(max_workers=max(1, len(ready))) as pool:
            list(pool.map(_phase3, ready))

        batch["status"] = "complete"
        batch["phase"] = "done"
        batch["completed_at"] = datetime.now().isoformat()
        add_log(f"Batch {batch_id} complete")
    except Exception as e:
        import traceback
        print(traceback.format_exc())
        batch["status"] = "error"
        batch["phase"] = "error"
        batch["error"] = f"{type(e).__name__}: {e}"
        add_log(f"ERROR Batch {batch_id} — {e}")

    # Write batch-level summary.md and manifest.jsonl into run_dir so the
    # dashboard can link to them and the run leaves the same artifacts as
    # the CLI batch_briefs path. Best-effort; failures here are non-fatal.
    try:
        started = datetime.fromisoformat(batch["started_at"]).timestamp()
        total_wall = time.time() - started
        result_records = []
        for b in batch["briefs"]:
            ok = b.get("status") == "complete"
            rec = {
                "brief": b.get("filename", b["poster_id"]),
                "poster_id": b["poster_id"],
                "ok": ok,
                "elapsed_s": 0.0,  # per-brief not tracked in UI path; leave 0
                "variants": num_variants,
            }
            if ok:
                rec["result"] = b.get("result") or {}
            else:
                rec["error"] = b.get("error") or "unknown"
            result_records.append(rec)

        from tools.batch_briefs import _write_summary as _bb_write_summary
        summary_path = _bb_write_summary(run_dir, result_records, num_variants, total_wall)
        batch["summary_path"] = str(summary_path.relative_to(root_path))

        manifest_path = run_dir / "manifest.jsonl"
        with manifest_path.open("w", encoding="utf-8") as f:
            for r in result_records:
                f.write(json.dumps(r, default=str) + "\n")
        batch["manifest_path"] = str(manifest_path.relative_to(root_path))
        add_log(f"Batch {batch_id} summary written to {summary_path}")

        # Persist the full BATCHES[batch_id] dict so it can be reloaded after
        # a server restart. We strip non-serialisable fields.
        _persist_batch(batch_id, run_dir)
    except Exception as e:
        add_log(f"Batch {batch_id} summary write failed: {e}")


# ── Admin ──

SETTINGS_KEYS = [
    "LLM_BACKEND",
    "VLLM_ENDPOINT", "VLLM_BASE_MODEL",
    "VLLM_GPU_MEMORY_UTILIZATION", "VLLM_MAX_MODEL_LEN", "VLLM_MAX_NUM_SEQS", "VLLM_MAX_NUM_BATCHED_TOKENS", "VLLM_QUANTIZATION", "VLLM_DTYPE", "VLLM_ATTENTION_BACKEND",
    "LLAMACPP_ENDPOINT", "LLAMACPP_MODEL", "LLAMACPP_MMPROJ", "LLAMACPP_HOST", "LLAMACPP_PORT",
    "LLAMACPP_N_GPU_LAYERS", "LLAMACPP_CTX_SIZE", "LLAMACPP_BATCH_SIZE", "LLAMACPP_UB_SIZE",
    "LLAMACPP_N_PARALLEL", "LLAMACPP_FLASH_ATTN", "LLAMACPP_NO_MMAP", "LLAMACPP_K_CACHE", "LLAMACPP_V_CACHE",
    "LORA_IMAGE_PROMPT", "LORA_LAYOUT",
    "LORA_IMAGE_PROMPT_ENABLED", "LORA_LAYOUT_ENABLED",
    "IMAGE_BACKEND", "COMFYUI_URL", "DIFFUSERS_MODEL_ID", "DIFFUSERS_NUM_STEPS", "DIFFUSERS_FP8_TRANSFORMER_REPO", "PARALLEL_IMAGE_LAYOUT",
    "DESIGN_TEMPERATURE", "DESIGN_TOP_P", "DESIGN_TOP_K", "DESIGN_MAX_TOKENS", "DESIGN_PRESENCE_PENALTY",
    "LAYOUT_TEMPERATURE", "LAYOUT_TOP_P", "LAYOUT_TOP_K", "LAYOUT_MAX_TOKENS",
    "TYPOGRAPHY_TEMPERATURE", "TYPOGRAPHY_MAX_TOKENS", "LLM_BASE_MODEL",
    "VLM_ENDPOINT", "VLM_TEMPERATURE", "VLM_TOP_P", "VLM_TOP_K", "VLM_MAX_TOKENS",
    "ENABLE_CACHE", "ENABLE_VLM", "LLM_REQUEST_TIMEOUT", "COMFYUI_REQUEST_TIMEOUT",
    "VLM_REQUEST_TIMEOUT", "MULTIMODAL_MAX_IMAGE_SIZE", "MULTIMODAL_IMAGE_QUALITY",
]

def _current_settings() -> dict:
    import utilities.config as cfg
    return {k: str(getattr(cfg, k, os.getenv(k, ""))) for k in SETTINGS_KEYS}

@app.get("/admin", response_class=HTMLResponse)
async def admin(request: Request):
    from utilities.start_models import load_lora_config
    for m_id, m in MODELS.items():
        if m_id == "diffusers":
            m["status"] = "running" if _diffusers_loaded() else "stopped"
        else:
            m["status"] = "running" if _check_alive(m["port"]) else "stopped"
    import utilities.config as cfg
    return templates.TemplateResponse(request, "admin.html", {
        "request": request, "models": MODELS, "log": ADMIN_LOG,
        "stage_options": list(MODELS.keys()), "lora": load_lora_config(),
        "lora_image_prompt_enabled": cfg.LORA_IMAGE_PROMPT_ENABLED,
        "lora_layout_enabled": cfg.LORA_LAYOUT_ENABLED,
        "settings": _current_settings(), "jobs": dict(sorted(JOBS.items(), key=lambda x: x[1].get("started_at", ""), reverse=True)),
    })

@app.get("/admin/model/status", response_class=HTMLResponse)
async def model_status_refresh(request: Request):
    for m_id, m in MODELS.items():
        if m_id == "diffusers":
            m["status"] = "running" if _diffusers_loaded() else "stopped"
        else:
            m["status"] = "running" if _check_alive(m["port"]) else "stopped"
    return templates.TemplateResponse(request, "model_list_fragment.html", {"request": request, "models": MODELS})

@app.post("/admin/model/{model_id}/{action}", response_class=HTMLResponse)
async def model_action(request: Request, model_id: str, action: str):
    if model_id in MODELS:
        model = MODELS[model_id]
        if action == "start":
            from utilities.start_models import START_FNS
            fn = START_FNS.get(model_id)
            if fn:
                fn()
                model["status"] = "starting"
                add_log(f"Starting {model['name']} on port {model['port']}")
        elif action == "stop":
            from utilities.start_models import STOP_FNS
            stop_fn = STOP_FNS.get(model_id)
            if stop_fn:
                stop_fn()
            elif model_id == "diffusers":
                from generation.background_generation_diffusers import unload_pipeline
                unload_pipeline()
            elif model["port"]:
                subprocess.run(["fuser", "-k", f"{model['port']}/tcp"], capture_output=True)
            model["status"] = "stopped"
            add_log(f"Stopped {model['name']}")
    for m_id, m in MODELS.items():
        if m["status"] not in ("stopped", "starting"):
            if m_id == "diffusers":
                m["status"] = "running" if _diffusers_loaded() else "stopped"
            else:
                m["status"] = "running" if _check_alive(m["port"]) else "stopped"
    return templates.TemplateResponse(request, "model_list_fragment.html", {"request": request, "models": MODELS})

@app.get("/admin/job/{poster_id}/log", response_class=HTMLResponse)
async def job_log(request: Request, poster_id: str):
    from pathlib import Path
    summary_file = Path(__file__).resolve().parents[1] / "logs" / f"{poster_id}.summary.log"
    lines = summary_file.read_text().splitlines() if summary_file.exists() else ["No log yet"]
    job = JOBS.get(poster_id, {})
    still_running = job.get("status") not in ("done", "error", None)
    return templates.TemplateResponse(request, "job_log_fragment.html", {
        "request": request, "lines": lines, "poster_id": poster_id, "still_running": still_running,
    })

@app.get("/admin/log", response_class=HTMLResponse)
async def admin_log(request: Request):
    return templates.TemplateResponse(request, "log_fragment.html", {"request": request, "log": ADMIN_LOG})

@app.post("/admin/log/clear", response_class=HTMLResponse)
async def clear_log(request: Request):
    ADMIN_LOG.clear()
    add_log("Log cleared")
    return templates.TemplateResponse(request, "log_fragment.html", {"request": request, "log": ADMIN_LOG})

@app.post("/admin/settings/save", response_class=HTMLResponse)
async def settings_save(request: Request):
    from utilities.start_models import save_env_vars
    form = await request.form()
    # Only save keys that were actually submitted with a non-empty value
    updates = {k: v for k in SETTINGS_KEYS if (v := form.get(k, "")) != ""}
    save_env_vars(updates)
    # Reload config module so values take effect without restart
    import importlib, utilities.config as cfg
    importlib.reload(cfg)
    add_log("Settings saved")
    return templates.TemplateResponse(request, "settings_fragment.html", {
        "request": request, "s": _current_settings(), "saved": True,
    })

@app.post("/admin/lora/save", response_class=HTMLResponse)
async def lora_save(request: Request,
                    image_prompt_path: str = Form(""),
                    layout_path: str = Form(""),
                    vlm_path: str = Form("")):
    from utilities.start_models import save_lora_config
    config = {
        "image_prompt": image_prompt_path.strip(),
        "layout":       layout_path.strip(),
        "vlm":          vlm_path.strip(),
    }
    save_lora_config(config)
    add_log("LoRA config saved")
    import utilities.config as cfg
    return templates.TemplateResponse(request, "lora_config_fragment.html", {
        "request": request, "lora": config, "saved": True,
        "lora_image_prompt_enabled": cfg.LORA_IMAGE_PROMPT_ENABLED,
        "lora_layout_enabled": cfg.LORA_LAYOUT_ENABLED,
    })

@app.post("/admin/lora/toggle/{adapter}", response_class=HTMLResponse)
async def lora_toggle(request: Request, adapter: str):
    from utilities.start_models import save_env_vars, load_lora_config
    import importlib, utilities.config as cfg
    key_map = {"image_prompt": "LORA_IMAGE_PROMPT_ENABLED", "layout": "LORA_LAYOUT_ENABLED"}
    env_key = key_map.get(adapter)
    if env_key:
        current = getattr(cfg, env_key, True)
        save_env_vars({env_key: "false" if current else "true"})
        importlib.reload(cfg)
        add_log(f"LoRA {adapter} {'disabled' if current else 'enabled'}")
    import utilities.config as cfg2
    return templates.TemplateResponse(request, "lora_config_fragment.html", {
        "request": request, "lora": load_lora_config(), "saved": False,
        "lora_image_prompt_enabled": cfg2.LORA_IMAGE_PROMPT_ENABLED,
        "lora_layout_enabled": cfg2.LORA_LAYOUT_ENABLED,
    })

@app.get("/admin/browse", response_class=HTMLResponse)
async def browse(request: Request, path: str = "/", field: str = ""):
    import os
    p = Path(path).expanduser().resolve()
    if not p.exists() or not p.is_dir():
        p = Path.home()
    entries = []
    try:
        for item in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            entries.append({"name": item.name, "path": str(item), "is_dir": item.is_dir()})
    except PermissionError:
        pass
    parent = str(p.parent) if p != p.parent else str(p)
    return templates.TemplateResponse(request, "browse_fragment.html", {
        "request": request,
        "current": str(p),
        "parent": parent,
        "entries": entries,
        "field": field,
    })
