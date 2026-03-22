"""Amegilla v2 — FastAPI + HTMX"""
import sys
import uuid
import json
import subprocess
import socket
import asyncio
from pathlib import Path

root_path = Path(__file__).resolve().parents[1]
if str(root_path) not in sys.path:
    sys.path.insert(0, str(root_path))

from fastapi import FastAPI, Request, Form, UploadFile, File, BackgroundTasks
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from generation.pipeline import main as pipeline_main
from generation.pipeline_postrender import main as pipeline_postrender

app = FastAPI(title="Amegilla Poster v2")
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/posters", StaticFiles(directory="posters"), name="posters")
templates = Jinja2Templates(directory="templates")

from config import STYLES, SIZE_PRESETS, MODELS

JOBS: dict[str, dict] = {}
ADMIN_LOG: list[str] = []


def add_log(msg: str):
    from datetime import datetime
    ADMIN_LOG.insert(0, f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
    if len(ADMIN_LOG) > 100:
        ADMIN_LOG.pop()


def _check_alive(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def build_poster_json(data: dict) -> dict:
    elements = []
    for order, (field, role) in enumerate([("headline", "headline"), ("subheading", "subheading"),
                                            ("body", "body"), ("tagline", "tagline")]):
        text = data.get(field, "").strip()
        if text:
            elements.append({"text": text, "order": order, "role": role,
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
                   num_variants: int = Form(1)):
    data = dict(description=description, styles=styles, size_name=size_name, custom_style_desc=custom_style_desc, custom_width=custom_width, custom_height=custom_height, headline=headline, subheading=subheading, body=body, tagline=tagline, text_style=text_style)
    poster_json = build_poster_json(data)
    poster_id = poster_json["poster_id"]

    JOBS[poster_id] = {"status": "queued", "poster_json": poster_json, "result": None, "num_variants": num_variants}
    background_tasks.add_task(run_pipeline, poster_id, poster_json, pipeline_type, num_variants)
    add_log(f"Job {poster_id[:8]} queued ({num_variants} variant(s), {pipeline_type})")

    return templates.TemplateResponse("generating.html", {"request": request, "poster_id": poster_id})

@app.get("/status/{poster_id}", response_class=HTMLResponse)
async def job_status(request: Request, poster_id: str):
    job = JOBS.get(poster_id, {})
    if job.get("status") == "complete":
        return templates.TemplateResponse("results.html", {
            "request": request, "poster_id": poster_id,
            "result": job.get("result"), "num_variants": job.get("num_variants", 1),
            "poster_json": json.dumps(job.get("poster_json", {}), indent=2),
        })
    return templates.TemplateResponse("status_fragment.html", {"request": request, "status": job.get("status", "unknown"), "poster_id": poster_id})

@app.get("/download/{poster_id}")
async def download_poster(poster_id: str):
    path = Path(f"posters/{poster_id}.png")
    if path.exists():
        return FileResponse(path=path, filename=f"poster_{poster_id}.png", media_type="image/png")
    return {"error": "Poster not found"}

@app.get("/download/{poster_id}/{variant}")
async def download_variant(poster_id: str, variant: int):
    path = Path(f"posters/{poster_id}_v{variant}.png")
    if path.exists():
        return FileResponse(path=path, filename=f"poster_{poster_id}_v{variant}.png", media_type="image/png")
    return {"error": "Variant not found"}


async def run_pipeline(poster_id: str, poster_json: dict, pipeline_type: str, num_variants: int):
    JOBS[poster_id]["status"] = "running"
    add_log(f"Job {poster_id[:8]} started")
    try:
        if pipeline_type == "postrender":
            result = await asyncio.to_thread(pipeline_postrender, poster_input=poster_json, output_path=f"posters/{poster_id}.png")
        elif num_variants > 1:
            result = await asyncio.to_thread(pipeline_main, poster_input=poster_json, output_path=f"posters/{poster_id}.png", num_variants=num_variants)
        else:
            result = await asyncio.to_thread(pipeline_main, poster_input=poster_json, output_path=f"posters/{poster_id}.png")

        JOBS[poster_id]["status"] = "complete"
        JOBS[poster_id]["result"] = str(result)
        add_log(f"Job {poster_id[:8]} completed")
    except Exception as e:
        JOBS[poster_id]["status"] = "error"
        import traceback
        print(traceback.format_exc())
        add_log(f"ERROR Job {poster_id[:8]} failed — {e}")


# ── Admin ──

@app.get("/admin", response_class=HTMLResponse)
async def admin(request: Request):
    for m in MODELS.values():
        m["status"] = "running" if _check_alive(m["port"]) else "stopped"
    return templates.TemplateResponse("admin.html", {"request": request, "models": MODELS, "log": ADMIN_LOG, "stage_options": list(MODELS.keys())})

@app.get("/admin/model/status", response_class=HTMLResponse)
async def model_status_refresh(request: Request):
    for m in MODELS.values():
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
            subprocess.run(["fuser", "-k", f"{model['port']}/tcp"], capture_output=True)
            model["status"] = "stopped"
            add_log(f"Stopped {model['name']}")
    for m in MODELS.values():
        if m["status"] not in ("stopped", "starting"):
            m["status"] = "running" if _check_alive(m["port"]) else "stopped"
    return templates.TemplateResponse("model_list_fragment.html", {"request": request, "models": MODELS})

@app.get("/admin/log", response_class=HTMLResponse)
async def admin_log(request: Request):
    return templates.TemplateResponse("log_fragment.html", {"request": request, "log": ADMIN_LOG})

@app.post("/admin/log/clear", response_class=HTMLResponse)
async def clear_log(request: Request):
    ADMIN_LOG.clear()
    add_log("Log cleared")
    return templates.TemplateResponse("log_fragment.html", {"request": request, "log": ADMIN_LOG})
