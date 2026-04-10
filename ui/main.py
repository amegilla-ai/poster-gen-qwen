"""Amegilla v2 — FastAPI + HTMX"""
import os
import sys
import uuid
import json
import subprocess
import socket
import asyncio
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
        return templates.TemplateResponse("results.html", {
            "request": request, "poster_id": poster_id,
            "result": job.get("result"), "num_variants": job.get("num_variants", 1),
            "pipeline_type": job.get("pipeline_type", "standard"),
            "poster_json": json.dumps(job.get("poster_json", {}), indent=2),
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
            if model_id == "diffusers":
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
