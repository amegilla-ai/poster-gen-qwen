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
app.mount("/posters", StaticFiles(directory=str(root_path / "posters")), name="posters")
templates = Jinja2Templates(directory="templates")
templates.env.filters["fromjson"] = json.loads

from config import STYLES, SIZE_PRESETS, MODELS

JOBS: dict[str, dict] = {}
BATCHES: dict[str, dict] = {}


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
    style_obj = next((s for s in STYLES if s["name"] in selected_styles), None)
    visual_desc = style_obj.get("visual_prompt", "") if style_obj else ""
    typography_desc = style_obj.get("typography_prompt", "") if style_obj else ""
    text_styling = data.get("text_style", "").strip()
    custom_direction = data.get("custom_style_desc", "").strip()

    design_context = f"Base Style: {visual_desc}\n"
    if typography_desc or text_styling:
        design_context += f"Typography Requirements: {typography_desc}"
        if text_styling:
            design_context += f" {text_styling}"
        design_context += "\n"
    if custom_direction:
        design_context += f"Custom User Notes: {custom_direction}"

    return {
        "poster_id": str(uuid.uuid4()),
        "canvas": {"width": width, "height": height, "orientation": orientation},
        "style": {"poster_style": selected_styles, "design_context": design_context.strip()},
        "background_description": data.get("description", ""),
        "elements": elements,
    }


# ── User flow routes ──

@app.get("/", response_class=HTMLResponse)
async def step_describe(request: Request):
    return templates.TemplateResponse("step_describe.html", {"request": request})

@app.get("/upload-json", response_class=HTMLResponse)
async def upload_json(request: Request):
    return templates.TemplateResponse("upload_json.html", {"request": request})

@app.get("/step/vibe", response_class=HTMLResponse)
async def step_vibe(request: Request):
    return templates.TemplateResponse("step_vibe.html", {"request": request})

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

    return templates.TemplateResponse("step_vibe_result.html", {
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
    })

@app.post("/step/style", response_class=HTMLResponse)
async def step_style(request: Request, description: str = Form("")):
    return templates.TemplateResponse("step_style.html", {"request": request, "description": description, "styles_config": STYLES})

@app.post("/step/size", response_class=HTMLResponse)
async def step_size(request: Request, description: str = Form(""), styles: list[str] = Form(default=[]), custom_style_desc: str = Form("")):
    return templates.TemplateResponse("step_size.html", {"request": request, "description": description, "styles": styles, "custom_style_desc": custom_style_desc, "size_presets": SIZE_PRESETS})

@app.post("/step/text", response_class=HTMLResponse)
async def step_text(request: Request, description: str = Form(""), styles: list[str] = Form(default=[]), custom_style_desc: str = Form(""), size_name: str = Form("A3"), custom_width: str = Form(""), custom_height: str = Form("")):
    return templates.TemplateResponse("step_text.html", {"request": request, "description": description, "styles": styles, "custom_style_desc": custom_style_desc, "size_name": size_name, "custom_width": custom_width, "custom_height": custom_height})

@app.post("/step/review", response_class=HTMLResponse)
async def step_review(request: Request, description: str = Form(""), styles: list[str] = Form(default=[]), custom_style_desc: str = Form(""), size_name: str = Form("A3"), custom_width: str = Form(""), custom_height: str = Form(""), headline: str = Form(""), subheading: str = Form(""), body: str = Form(""), tagline: str = Form(""), text_style: str = Form("")):
    data = dict(description=description, styles=styles, size_name=size_name, custom_style_desc=custom_style_desc, custom_width=custom_width, custom_height=custom_height, headline=headline, subheading=subheading, body=body, tagline=tagline, text_style=text_style)
    poster_json = build_poster_json(data)
    return templates.TemplateResponse("step_review.html", {"request": request, **data, "poster_json": json.dumps(poster_json, indent=2), "poster_id": poster_json["poster_id"]})

@app.post("/generate", response_class=HTMLResponse)
async def generate(request: Request, background_tasks: BackgroundTasks,
                   description: str = Form(""), styles: list[str] = Form(default=[]),
                   custom_style_desc: str = Form(""), size_name: str = Form("A3"),
                   custom_width: str = Form(""), custom_height: str = Form(""),
                   headline: str = Form(""), subheading: str = Form(""),
                   body: str = Form(""), tagline: str = Form(""),
                   text_style: str = Form(""), pipeline_type: str = Form("standard"),
                   num_variants: int = Form(1), refine_iterations: int = Form(1)):
    data = dict(description=description, styles=styles, size_name=size_name, custom_style_desc=custom_style_desc, custom_width=custom_width, custom_height=custom_height, headline=headline, subheading=subheading, body=body, tagline=tagline, text_style=text_style)
    poster_json = build_poster_json(data)
    poster_id = poster_json["poster_id"]

    JOBS[poster_id] = {"status": "queued", "stage": None, "poster_json": poster_json, "result": None, "num_variants": num_variants, "variants_done": [], "pipeline_type": pipeline_type, "started_at": datetime.now().isoformat()}
    background_tasks.add_task(run_pipeline, poster_id, poster_json, pipeline_type, num_variants, refine_iterations)
    add_log(f"Job {poster_id[:8]} queued ({num_variants} variant(s), {pipeline_type}, refine={refine_iterations})")

    return templates.TemplateResponse("generating.html", {"request": request, "poster_id": poster_id})

@app.post("/regenerate", response_class=HTMLResponse)
async def regenerate(request: Request, background_tasks: BackgroundTasks,
                     poster_json_str: str = Form(""),
                     pipeline_type: str = Form("standard"),
                     num_variants: int = Form(1), refine_iterations: int = Form(1)):
    poster_json = json.loads(poster_json_str)
    poster_json["poster_id"] = str(uuid.uuid4())
    poster_id = poster_json["poster_id"]

    JOBS[poster_id] = {"status": "queued", "stage": None, "poster_json": poster_json, "result": None, "num_variants": num_variants, "variants_done": [], "pipeline_type": pipeline_type, "started_at": datetime.now().isoformat()}
    background_tasks.add_task(run_pipeline, poster_id, poster_json, pipeline_type, num_variants, refine_iterations)
    add_log(f"Job {poster_id[:8]} queued (regenerate, {num_variants} variant(s), {pipeline_type}, refine={refine_iterations})")

    return templates.TemplateResponse("generating.html", {"request": request, "poster_id": poster_id})

@app.get("/status/{poster_id}", response_class=HTMLResponse)
async def job_status(request: Request, poster_id: str):
    job = JOBS.get(poster_id, {})
    if job.get("status") == "complete":
        ratings = load_poster_ratings(poster_id)
        num_v = job.get("num_variants", 1)
        widgets = {}
        flagged = load_flagged_variants(poster_id)
        if num_v > 1:
            for i in range(num_v):
                widgets[i] = render_rating_widget(
                    poster_id, i, current=ratings.get(i), flagged=(i in flagged))
        else:
            widgets["single"] = render_rating_widget(
                poster_id, "single", current=ratings.get("single"),
                flagged=("single" in flagged))
        return templates.TemplateResponse("results.html", {
            "request": request, "poster_id": poster_id,
            "result": job.get("result"), "num_variants": num_v,
            "pipeline_type": job.get("pipeline_type", "standard"),
            "poster_json": json.dumps(job.get("poster_json", {}), indent=2),
            "rating_widgets": widgets,
        })
    return templates.TemplateResponse("status_fragment.html", {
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


@app.get("/svg/{poster_id}/{variant}")
async def svg_variant(poster_id: str, variant: int):
    sidecar = root_path / "posters" / f"{poster_id}_v{variant}.json"
    if not sidecar.exists():
        return {"error": f"Sidecar not found: {sidecar.name}"}
    from tools.render_svg import render_svg
    svg_path = await asyncio.to_thread(render_svg, sidecar, True)
    return FileResponse(path=svg_path, filename=f"poster_{poster_id}_v{variant}.svg",
                        media_type="image/svg+xml")


@app.get("/svg/{poster_id}")
async def svg_single(poster_id: str):
    sidecar = root_path / "posters" / f"{poster_id}.json"
    if not sidecar.exists():
        return {"error": f"Sidecar not found: {sidecar.name}"}
    from tools.render_svg import render_svg
    svg_path = await asyncio.to_thread(render_svg, sidecar, True)
    return FileResponse(path=svg_path, filename=f"poster_{poster_id}.svg",
                        media_type="image/svg+xml")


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


def render_rating_widget(poster_id: str, variant_key, current: str = None, flagged: bool = False) -> str:
    """Render the rating-buttons + flag toggle + status-line HTML used by both
    the initial page render and the POST response. `variant_key` is an int or
    'single'."""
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
    status = ""
    if current:
        status = (f'<div style="font-size:0.65rem; color:var(--muted); margin-top:0.3rem;">'
                  f'Rated as <strong>{RATING_LABELS[current]}</strong> &middot; '
                  f'template-level stored in data/template_ratings.jsonl</div>')
    return (
        f'<div id="{container_id}">'
        f'<div style="display:flex; gap:0.3rem; align-items:center; margin-top:0.2rem;">'
        f'{"".join(btns)}</div>{flag_btn}{status}</div>'
    )


@app.post("/rate/{poster_id}/{variant}/{rating}")
async def rate_variant(poster_id: str, variant: str, rating: str):
    """Rate a generated poster variant. Rating flows both to the template
    aggregate (data/template_ratings.jsonl) and the per-variant log
    (logs/poster_ratings.jsonl). Variant is an integer index or 'single'."""
    if rating not in RATINGS:
        return HTMLResponse(f"Invalid rating: {rating}", status_code=400)

    if variant == "single":
        sidecar = root_path / "posters" / f"{poster_id}.json"
        variant_val = None
        variant_key = "single"
    else:
        try:
            variant_val = int(variant)
        except ValueError:
            return HTMLResponse("Invalid variant", status_code=400)
        sidecar = root_path / "posters" / f"{poster_id}_v{variant_val}.json"
        variant_key = variant_val

    if not sidecar.exists():
        return HTMLResponse(f"Sidecar not found: {sidecar.name}", status_code=404)

    data = json.loads(sidecar.read_text())
    template_id = data.get("template_id")
    if not template_id:
        return HTMLResponse("No template_id recorded for this variant", status_code=400)

    _update_template_rating(template_id, rating)
    _log_poster_rating(poster_id, variant_val, template_id, rating)

    flagged = variant_key in load_flagged_variants(poster_id)
    return HTMLResponse(render_rating_widget(poster_id, variant_key, current=rating, flagged=flagged))


@app.post("/flag-good-image/{poster_id}/{variant}")
async def flag_good_image(poster_id: str, variant: str):
    """Toggle the 'good image' flag for a poster variant. When flagged, copies
    the raw background image into data/image_good_examples/ and appends a record
    to data/image_good_examples/index.jsonl containing the final FLUX prompt
    and every upstream input that shaped it (design input, system prompt,
    design LLM output, regional calm prompt). Re-clicking unflags and removes
    both the record and the image copy."""
    if variant == "single":
        sidecar = root_path / "posters" / f"{poster_id}.json"
        variant_val = None
        variant_key = "single"
    else:
        try:
            variant_val = int(variant)
        except ValueError:
            return HTMLResponse("Invalid variant", status_code=400)
        sidecar = root_path / "posters" / f"{poster_id}_v{variant_val}.json"
        variant_key = variant_val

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
        return HTMLResponse(render_rating_widget(
            poster_id, variant_key, current=current_rating, flagged=False))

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
    src_bg = root_path / "posters" / f"{sidecar.stem}_bg.png"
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
    return HTMLResponse(render_rating_widget(
        poster_id, variant_key, current=current_rating, flagged=True))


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


# ── Batch upload (phase-gated runner) ──

@app.get("/upload-batch-json", response_class=HTMLResponse)
async def upload_batch_page(request: Request):
    return templates.TemplateResponse("upload_batch.html", {"request": request})


@app.post("/upload-batch-json", response_class=HTMLResponse)
async def upload_batch_submit(request: Request, background_tasks: BackgroundTasks,
                              briefs: list[UploadFile] = File(...),
                              num_variants: int = Form(2)):
    """Accept N JSON files, validate them, queue a phase-gated batch run."""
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
            parsed.append({"filename": f.filename, "poster_json": data})
        except Exception as e:
            errors.append(f"{f.filename}: {type(e).__name__}: {e}")

    if not parsed:
        return templates.TemplateResponse("upload_batch.html", {
            "request": request, "errors": errors,
            "error_summary": "No valid briefs — fix and resubmit.",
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
    background_tasks.add_task(run_batch_phase_gated, batch_id, parsed, num_variants)
    add_log(f"Batch {batch_id} queued ({len(parsed)} briefs x {num_variants} variants)")
    # Redirect so the dashboard URL is bookmarkable and browser refresh doesn't
    # resubmit the form.
    from fastapi.responses import RedirectResponse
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
        widgets = {}
        for vidx in result.keys():
            # ratings keys are ints from load_poster_ratings
            try:
                key_int = int(vidx)
            except (TypeError, ValueError):
                key_int = vidx
            widgets[vidx] = render_rating_widget(
                b["poster_id"], key_int, current=ratings.get(key_int),
                flagged=(key_int in flagged))
        b["rating_widgets"] = widgets


@app.get("/batch/{batch_id}", response_class=HTMLResponse)
async def batch_dashboard(request: Request, batch_id: str):
    batch = BATCHES.get(batch_id)
    if not batch:
        return HTMLResponse("<p>Batch not found</p>", status_code=404)
    _attach_batch_rating_widgets(batch)
    return templates.TemplateResponse("batch_dashboard.html", {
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
    return templates.TemplateResponse("batches_list.html", {
        "request": request, "batches": items,
    })


@app.get("/gallery", response_class=HTMLResponse)
async def gallery(request: Request):
    """Show every poster variant in the posters/ dir grouped by poster_id,
    with thumbnails, SVG download and rating widget per variant. Works
    regardless of whether the batch is in-memory - the filesystem is source
    of truth.
    """
    posters_dir = root_path / "posters"
    groups: dict[str, list[dict]] = {}
    for png in posters_dir.glob("*.png"):
        name = png.stem
        # Skip the _bg side files
        if name.endswith("_bg"):
            continue
        # Expect <poster_id>_v<n>.png or just <poster_id>.png
        if "_v" in name:
            pid, _, vstr = name.rpartition("_v")
            try:
                vidx = int(vstr)
            except ValueError:
                continue
        else:
            pid, vidx = name, 0
        mtime = png.stat().st_mtime
        groups.setdefault(pid, []).append({
            "variant": vidx,
            "filename": png.name,
            "has_sidecar": (posters_dir / f"{name}.json").exists(),
            "mtime": mtime,
        })
    # Sort variants inside each group, and groups by most recent variant mtime
    for pid, variants in groups.items():
        variants.sort(key=lambda v: v["variant"])
    posters = []
    for pid, variants in groups.items():
        # If batch prefix suffix present (e.g. "foo__abc123"), display the
        # clean name and keep the full id for rating / download paths.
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

    # Attach rating widgets per variant
    for p in posters:
        ratings = load_poster_ratings(p["poster_id"])
        flagged = load_flagged_variants(p["poster_id"])
        for v in p["variants"]:
            v["rating_widget"] = render_rating_widget(
                p["poster_id"], v["variant"], current=ratings.get(v["variant"]),
                flagged=(v["variant"] in flagged))

    return templates.TemplateResponse("gallery.html", {
        "request": request, "posters": posters,
    })


@app.post("/gallery/delete-variant")
async def gallery_delete_variant(request: Request, poster_id: str = Form(...), variant: int = Form(...)):
    """Delete a single variant: its PNG, _bg PNG, and sidecar JSON. Ratings log
    is append-only and left alone."""
    posters_dir = root_path / "posters"
    removed = []
    for name in (f"{poster_id}_v{variant}.png",
                 f"{poster_id}_v{variant}_bg.png",
                 f"{poster_id}_v{variant}.json"):
        p = posters_dir / name
        if p.exists():
            p.unlink()
            removed.append(name)
    add_log(f"Gallery: deleted variant {poster_id}_v{variant} ({len(removed)} files)")
    return HTMLResponse("", status_code=200, headers={"HX-Redirect": "/gallery"})


@app.post("/gallery/delete-poster")
async def gallery_delete_poster(request: Request, poster_id: str = Form(...)):
    """Delete every file for a poster_id: all variants' PNGs, _bg PNGs and JSONs."""
    posters_dir = root_path / "posters"
    removed = []
    for p in posters_dir.glob(f"{poster_id}_v*"):
        p.unlink()
        removed.append(p.name)
    # Also handle the no-variant case (just <poster_id>.png / .json)
    for name in (f"{poster_id}.png", f"{poster_id}_bg.png", f"{poster_id}.json"):
        p = posters_dir / name
        if p.exists():
            p.unlink()
            removed.append(name)
    add_log(f"Gallery: deleted poster {poster_id} ({len(removed)} files)")
    return HTMLResponse("", status_code=200, headers={"HX-Redirect": "/gallery"})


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
    response = templates.TemplateResponse("batch_dashboard_fragment.html", {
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


async def run_batch_phase_gated(batch_id: str, parsed: list[dict], num_variants: int):
    """Background task: drive all briefs through the three phases.
    Reuses Pipeline.phase_* methods directly to avoid shelling out.
    Updates BATCHES[batch_id] as progress advances."""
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
            try:
                _phase1(p)
            except Exception as e:
                _set_brief_status(p["poster_id"], status="failed",
                                  error=f"phase1: {type(e).__name__}: {e}")
                raise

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
                _set_brief_status(p["poster_id"], status="failed",
                                  error=f"phase2: {type(e).__name__}: {e}")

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
                _set_brief_status(p["poster_id"], status="failed",
                                  error=f"phase3: {type(e).__name__}: {e}")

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
    return templates.TemplateResponse("admin.html", {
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
    return templates.TemplateResponse("model_list_fragment.html", {"request": request, "models": MODELS})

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
    return templates.TemplateResponse("model_list_fragment.html", {"request": request, "models": MODELS})

@app.get("/admin/job/{poster_id}/log", response_class=HTMLResponse)
async def job_log(request: Request, poster_id: str):
    from pathlib import Path
    summary_file = Path(__file__).resolve().parents[1] / "logs" / f"{poster_id}.summary.log"
    lines = summary_file.read_text().splitlines() if summary_file.exists() else ["No log yet"]
    job = JOBS.get(poster_id, {})
    still_running = job.get("status") not in ("done", "error", None)
    return templates.TemplateResponse("job_log_fragment.html", {
        "request": request, "lines": lines, "poster_id": poster_id, "still_running": still_running,
    })

@app.get("/admin/log", response_class=HTMLResponse)
async def admin_log(request: Request):
    return templates.TemplateResponse("log_fragment.html", {"request": request, "log": ADMIN_LOG})

@app.post("/admin/log/clear", response_class=HTMLResponse)
async def clear_log(request: Request):
    ADMIN_LOG.clear()
    add_log("Log cleared")
    return templates.TemplateResponse("log_fragment.html", {"request": request, "log": ADMIN_LOG})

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
    return templates.TemplateResponse("settings_fragment.html", {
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
    return templates.TemplateResponse("lora_config_fragment.html", {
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
    return templates.TemplateResponse("lora_config_fragment.html", {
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
    return templates.TemplateResponse("browse_fragment.html", {
        "request": request,
        "current": str(p),
        "parent": parent,
        "entries": entries,
        "field": field,
    })
