"""Direct ComfyUI micro-benchmark — bypasses the poster pipeline entirely.

Submits simple text-to-image workflows to ComfyUI's /prompt endpoint, one at
a time, and reports per-job timing. Used to isolate whether observed speed
differences come from the pipeline or from ComfyUI/GPU behaviour.

Usage:
    # quick sanity — 3 repeats at 1024x1024 with NVFP4
    python -m tools.comfy_bench --weights nvfp4 --repeats 3

    # BF16 baseline, same prompt, same canvas, 5 repeats
    python -m tools.comfy_bench --weights bf16 --repeats 5

    # Run a canvas sweep at both weight formats
    python -m tools.comfy_bench --sweep

Each run builds a minimal workflow graph (no regional mask, no calm prompt
overlay, fixed neutral prompt). Results are printed to stdout and optionally
written to a JSONL so successive runs can be compared.

Not a replacement for the main workflows - this is a diagnostic tool.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import List, Optional

import requests

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_env_file(project_root: Path) -> None:
    env_path = project_root / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, _, value = s.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


_load_env_file(_PROJECT_ROOT)


# Candidate weight files known to exist on disk in ComfyUI's unet dir.
# Values map from a short label to (unet filename, clip filename, notes).
WEIGHT_PROFILES = {
    "nvfp4":   ("flux2-klein-4b-nvfp4.safetensors", "qwen3_klein_4b.safetensors",
                "NVFP4-quantized 4B klein. Requires FP4-aware loader; "
                "on unsupported hardware falls back to BF16 dequantize."),
    "bf16":    ("flux2-klein-4b.safetensors",       "qwen3_klein_4b.safetensors",
                "Full BF16 4B klein. Baseline for comparison."),
    "fp8-9b":  ("flux-2-klein-9b-fp8.safetensors",  "qwen3_klein_4b.safetensors",
                "FP8-quantized 9B klein. Bigger model, different quantisation."),
    "base-fp8-9b": ("flux-2-klein-base-9b-fp8.safetensors", "qwen3_klein_4b.safetensors",
                   "FP8 9B base variant (non-distilled)."),
}


DEFAULT_POSITIVE_PROMPT = (
    "A serene mountain lake at sunrise, vintage travel poster style, "
    "muted warm palette, flat color blocks, lithograph texture, calm composition"
)

# Pool of poster-shaped prompts used with --vary-prompts. Different enough
# to give distinct CLIP encodings; all roughly the same length so timing
# differences reflect model state, not token count.
VARIED_PROMPTS = [
    "A serene mountain lake at sunrise, vintage travel poster style, "
    "muted warm palette, flat color blocks, lithograph texture, calm composition",
    "An art deco jazz club exterior at night, neon signage glow, "
    "geometric gold accents on deep navy, stylised figures in silhouette",
    "A dense tropical rainforest canopy, botanical illustration, "
    "layered greens and violets, intricate fern detail, museum plate aesthetic",
    "A retro-futurist city skyline, 1970s sci-fi paperback cover, "
    "orange and magenta gradient sky, chrome towers, visible grid horizon",
    "A rustic bread loaf on a wooden board, warm kitchen light, "
    "editorial food photography style, shallow depth, soft beige tones",
]


def _build_workflow(unet_name: str, clip_name: str, vae_name: str,
                    width: int, height: int, steps: int, guidance: float,
                    positive_prompt: str, seed: Optional[int] = None) -> dict:
    """Build a minimal text-to-image BasicGuider+FluxGuidance workflow.

    Mirrors the shape of Flux2-Klein-4B-NVFP.json (the template BFL ships)
    but stripped of reference-image nodes. No regional mask, no calm overlay.
    """
    if seed is None:
        seed = int.from_bytes(os.urandom(7), "big")
    return {
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": positive_prompt, "clip": ["38", 0]},
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["13", 0], "vae": ["10", 0]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "comfy_bench", "images": ["8", 0]},
        },
        "10": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_name},
        },
        "12": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "13": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise":   ["25", 0],
                "guider":  ["22", 0],
                "sampler": ["16", 0],
                "sigmas":  ["48", 0],
                "latent_image": ["47", 0],
            },
        },
        "16": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "euler"},
        },
        "22": {
            "class_type": "BasicGuider",
            "inputs": {"model": ["12", 0], "conditioning": ["26", 0]},
        },
        "25": {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": seed},
        },
        "26": {
            "class_type": "FluxGuidance",
            "inputs": {"guidance": guidance, "conditioning": ["6", 0]},
        },
        "38": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "flux2", "device": "default"},
        },
        "47": {
            "class_type": "EmptyFlux2LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
        "48": {
            "class_type": "Flux2Scheduler",
            "inputs": {"steps": steps, "width": width, "height": height},
        },
    }


def _probe_stats(comfyui_url: str) -> Optional[dict]:
    """Hit /system_stats. Returns a flat dict of headline memory fields, or None on error."""
    try:
        s = requests.get(f"{comfyui_url}/system_stats", timeout=5).json()
        d = (s.get("devices") or [{}])[0]
        sy = s.get("system") or {}
        return {
            "vram_total_gb": round((d.get("vram_total") or 0) / 1e9, 2),
            "vram_free_gb":  round((d.get("vram_free")  or 0) / 1e9, 2),
            "torch_vram_total_gb": round((d.get("torch_vram_total") or 0) / 1e9, 2),
            "torch_vram_free_gb":  round((d.get("torch_vram_free")  or 0) / 1e9, 2),
            "ram_free_gb":   round((sy.get("ram_free")   or 0) / 1e9, 2),
        }
    except Exception:
        return None


def _fmt_stats(label: str, stats: Optional[dict]) -> str:
    if not stats:
        return f"  {label}: probe failed"
    return (f"  {label}: "
            f"vram_free={stats['vram_free_gb']:.1f}GB  "
            f"torch_vram_total={stats['torch_vram_total_gb']:.2f}GB  "
            f"torch_vram_free={stats['torch_vram_free_gb']:.2f}GB  "
            f"ram_free={stats['ram_free_gb']:.1f}GB")


def _submit(comfyui_url: str, workflow: dict, client_id: str) -> str:
    resp = requests.post(
        f"{comfyui_url}/prompt",
        json={"prompt": workflow, "client_id": client_id},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    prompt_id = data.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"No prompt_id in response: {data}")
    return prompt_id


def _wait(comfyui_url: str, prompt_id: str, timeout: float = 600) -> dict:
    """Poll /queue and /history. Returns (queue_wait_s, execution_s, completed_at)."""
    submitted_at = time.time()
    running_at = None
    deadline = submitted_at + timeout
    while time.time() < deadline:
        if running_at is None:
            try:
                q = requests.get(f"{comfyui_url}/queue", timeout=5).json()
                for entry in q.get("queue_running", []) or []:
                    if len(entry) >= 2 and entry[1] == prompt_id:
                        running_at = time.time()
                        break
            except Exception:
                pass
        try:
            h = requests.get(f"{comfyui_url}/history/{prompt_id}", timeout=5).json()
            if prompt_id in h:
                finished_at = time.time()
                entry = h[prompt_id]
                status = (entry.get("status") or {})
                status_str = status.get("status_str")
                if status_str == "error":
                    # Extract the first execution_error message for a clean raise.
                    msgs = status.get("messages") or []
                    err = "execution error (no message)"
                    for m in msgs:
                        if isinstance(m, (list, tuple)) and len(m) >= 2 and m[0] == "execution_error":
                            data = m[1] or {}
                            err = f"{data.get('exception_type','?')}: {data.get('exception_message','?')}"
                            break
                    raise RuntimeError(f"ComfyUI job {prompt_id} failed - {err}")
                if running_at is None:
                    running_at = submitted_at
                return {
                    "queue_wait_s": max(0.0, running_at - submitted_at),
                    "execution_s": finished_at - running_at,
                    "submitted_at": submitted_at,
                    "finished_at": finished_at,
                }
        except RuntimeError:
            raise
        except Exception:
            pass
        time.sleep(0.3)
    raise TimeoutError(f"ComfyUI job {prompt_id} timed out after {timeout}s")


def run_one(comfyui_url: str, profile: str, width: int, height: int,
            steps: int, guidance: float, prompt: str,
            vae_name: str = "flux2-vae.safetensors",
            client_id: Optional[str] = None,
            repeat_idx: int = 0) -> dict:
    unet_name, clip_name, profile_notes = WEIGHT_PROFILES[profile]
    wf = _build_workflow(unet_name, clip_name, vae_name,
                         width, height, steps, guidance, prompt)
    cid = client_id or f"bench-{uuid.uuid4().hex[:8]}"
    t0 = time.time()
    prompt_id = _submit(comfyui_url, wf, cid)
    timing = _wait(comfyui_url, prompt_id)
    total_s = time.time() - t0
    record = {
        "profile": profile,
        "unet": unet_name,
        "clip": clip_name,
        "canvas": f"{width}x{height}",
        "width": width,
        "height": height,
        "steps": steps,
        "guidance": guidance,
        "prompt_id": prompt_id,
        "repeat_idx": repeat_idx,
        "queue_wait_s": round(timing["queue_wait_s"], 2),
        "execution_s": round(timing["execution_s"], 2),
        "total_s": round(total_s, 2),
        "per_step_approx_ms": round(
            (timing["execution_s"] * 1000.0) / max(1, steps), 0
        ),
    }
    return record


def _upload_mask(comfyui_url: str, mask_path: Path, filename: str) -> str:
    """Upload a mask PNG to ComfyUI's /upload/image. Returns the server-side name."""
    with mask_path.open("rb") as f:
        mask_bytes = f.read()
    resp = requests.post(
        f"{comfyui_url}/upload/image",
        files={"image": (filename, mask_bytes, "image/png")},
        data={"overwrite": "true"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("name", filename)


def _patch_workflow_nvfp(wf: dict, width: int, height: int, steps: int,
                         positive_prompt: str, seed: int,
                         calm_prompt: Optional[str],
                         mask_filename: Optional[str]) -> dict:
    """Patch the NVFP-layout workflow (node ids 6, 25, 47, 48, 100, 102).

    Mirrors local_image_gen.set_parameters for the NVFP branch, so the bench
    submits exactly the same graph shape the production pipeline does.
    """
    wf = {k: dict(v) for k, v in wf.items()}  # shallow-copy nodes
    for nid in wf:
        wf[nid]["inputs"] = dict(wf[nid].get("inputs") or {})

    if "48" in wf and wf["48"].get("class_type") == "Flux2Scheduler":
        wf["48"]["inputs"]["steps"] = steps
        wf["48"]["inputs"]["width"] = width
        wf["48"]["inputs"]["height"] = height
    if "47" in wf:
        wf["47"]["inputs"]["width"] = width
        wf["47"]["inputs"]["height"] = height
    if "6" in wf:
        wf["6"]["inputs"]["text"] = positive_prompt
    if "25" in wf:
        wf["25"]["inputs"]["noise_seed"] = seed
    if "9" in wf:
        wf["9"]["inputs"]["filename_prefix"] = "comfy_bench_wf"
    if calm_prompt and "102" in wf:
        wf["102"]["inputs"]["value"] = calm_prompt
    if mask_filename and "100" in wf:
        wf["100"]["inputs"]["image"] = mask_filename
    return wf


def run_one_workflow(comfyui_url: str, workflow: dict, label: str,
                     width: int, height: int, steps: int, prompt: str,
                     calm_prompt: Optional[str],
                     mask_path: Optional[Path], mask_filename: Optional[str],
                     repeat_idx: int = 0,
                     client_id: Optional[str] = None) -> dict:
    """Submit a pre-loaded workflow JSON, patched for this specific bench run.

    If mask_path is given, uploads it with mask_filename (UUID by default;
    fixed when --fixed-mask-name is set by caller) and patches node 100.
    """
    seed = int.from_bytes(os.urandom(7), "big")
    final_mask_name = None
    if mask_path is not None:
        name = mask_filename or f"bench_mask_{uuid.uuid4().hex[:12]}.png"
        final_mask_name = _upload_mask(comfyui_url, mask_path, name)

    wf = _patch_workflow_nvfp(
        workflow, width, height, steps, prompt, seed,
        calm_prompt, final_mask_name,
    )
    cid = client_id or f"bench-wf-{uuid.uuid4().hex[:8]}"
    t0 = time.time()
    prompt_id = _submit(comfyui_url, wf, cid)
    timing = _wait(comfyui_url, prompt_id)
    total_s = time.time() - t0
    return {
        "profile": label,
        "canvas": f"{width}x{height}",
        "width": width,
        "height": height,
        "steps": steps,
        "prompt_id": prompt_id,
        "mask_name": final_mask_name,
        "repeat_idx": repeat_idx,
        "queue_wait_s": round(timing["queue_wait_s"], 2),
        "execution_s": round(timing["execution_s"], 2),
        "total_s": round(total_s, 2),
        "per_step_approx_ms": round(
            (timing["execution_s"] * 1000.0) / max(1, steps), 0
        ),
    }


def _print_row(r: dict) -> None:
    print(
        f"  [{r['repeat_idx']+1:2}] {r['profile']:>12s}  {r['canvas']:>10s}  "
        f"steps={r['steps']}  g={r.get('guidance', float('nan')):.1f}  "
        f"queue={r['queue_wait_s']:>5.2f}s  "
        f"exec={r['execution_s']:>6.2f}s  "
        f"≈{r['per_step_approx_ms']:>5.0f}ms/step  "
        f"total={r['total_s']:>6.2f}s"
    )


def _run_series(comfyui_url: str, profile: str, width: int, height: int,
                steps: int, guidance: float, prompt: str,
                repeats: int, label: str,
                vary_prompts: bool = False) -> List[dict]:
    print(f"\n=== {label} ===")
    print(f"profile={profile}  unet={WEIGHT_PROFILES[profile][0]}  "
          f"canvas={width}x{height}  steps={steps}  guidance={guidance}  "
          f"repeats={repeats}  vary_prompts={vary_prompts}")
    results = []
    for i in range(repeats):
        run_prompt = VARIED_PROMPTS[i % len(VARIED_PROMPTS)] if vary_prompts else prompt
        try:
            r = run_one(comfyui_url, profile, width, height, steps, guidance,
                        run_prompt, repeat_idx=i)
            _print_row(r)
            results.append(r)
        except Exception as e:
            print(f"  [{i+1:2}] FAILED: {type(e).__name__}: {e}")
            results.append({"profile": profile, "repeat_idx": i,
                            "error": f"{type(e).__name__}: {e}"})
    oks = [r for r in results if "error" not in r]
    if oks:
        execs = [r["execution_s"] for r in oks]
        steps_ms = [r["per_step_approx_ms"] for r in oks]
        print(f"  stats: mean_exec={sum(execs)/len(execs):.2f}s  "
              f"mean_per_step={sum(steps_ms)/len(steps_ms):.0f}ms  "
              f"min={min(execs):.2f}s  max={max(execs):.2f}s")
    return results


def _make_default_mask(width: int, height: int) -> bytes:
    """Build a simple greyscale mask PNG - one rectangle in the bottom third
    emulating a text zone. Used when --workflow needs a mask but none is
    provided via --mask. Keeps the bench self-contained.
    """
    from PIL import Image
    from io import BytesIO
    img = Image.new("L", (width, height), 0)
    # One rectangle in the bottom third, ~60% wide, medium strength 180.
    x0 = int(width * 0.2)
    x1 = int(width * 0.8)
    y0 = int(height * 0.7)
    y1 = int(height * 0.92)
    for y in range(y0, y1):
        for x in range(x0, x1):
            img.putpixel((x, y), 180)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _run_series_workflow(comfyui_url: str, workflow_path: Path,
                         width: int, height: int, steps: int,
                         prompt: str, calm_prompt: Optional[str],
                         mask_path: Optional[Path], fixed_mask_name: bool,
                         repeats: int, label: str,
                         vary_prompts: bool = False) -> List[dict]:
    """Submit the SAME workflow JSON multiple times. Diagnoses whether the
    graph shape (rather than the Python pipeline wrapping it) is what causes
    the model-residency issue.
    """
    print(f"\n=== {label} ===")
    print(f"workflow={workflow_path.name}  canvas={width}x{height}  "
          f"steps={steps}  repeats={repeats}  "
          f"mask={'yes' if mask_path else 'none'}  "
          f"fixed_name={fixed_mask_name}")
    with workflow_path.open() as f:
        wf_base = json.load(f)

    # Auto-generate a mask if the workflow has node 100 but no --mask arg
    tmp_mask: Optional[Path] = None
    effective_mask = mask_path
    if "100" in wf_base and mask_path is None:
        import tempfile
        tmp = tempfile.NamedTemporaryFile(
            prefix="comfy_bench_mask_", suffix=".png", delete=False)
        tmp.write(_make_default_mask(width, height))
        tmp.close()
        tmp_mask = Path(tmp.name)
        effective_mask = tmp_mask
        print(f"  (generated default mask at {tmp_mask})")

    # With fixed_mask_name, reuse a single filename across all repeats so
    # we can test whether UUID churn on LoadImage is the cache-invalidator.
    fixed_name = f"bench_fixed_mask.png" if fixed_mask_name else None

    results = []
    baseline_stats = _probe_stats(comfyui_url)
    print(_fmt_stats("baseline", baseline_stats))
    for i in range(repeats):
        run_prompt = VARIED_PROMPTS[i % len(VARIED_PROMPTS)] if vary_prompts else prompt
        pre = _probe_stats(comfyui_url)
        try:
            r = run_one_workflow(
                comfyui_url, wf_base, label,
                width, height, steps, run_prompt, calm_prompt,
                effective_mask,
                mask_filename=fixed_name,
                repeat_idx=i,
            )
            post = _probe_stats(comfyui_url)
            r["pre_stats"] = pre
            r["post_stats"] = post
            _print_row(r)
            print(_fmt_stats(f"post[{i+1}]", post))
            if pre and post:
                tvt_delta = post["torch_vram_total_gb"] - pre["torch_vram_total_gb"]
                ram_delta = post["ram_free_gb"] - pre["ram_free_gb"]
                print(f"    deltas: torch_vram_total={tvt_delta:+.2f}GB  ram_free={ram_delta:+.2f}GB")
            results.append(r)
        except Exception as e:
            print(f"  [{i+1:2}] FAILED: {type(e).__name__}: {e}")
            results.append({"profile": label, "repeat_idx": i,
                            "error": f"{type(e).__name__}: {e}"})

    oks = [r for r in results if "error" not in r]
    if oks:
        execs = [r["execution_s"] for r in oks]
        steps_ms = [r["per_step_approx_ms"] for r in oks]
        print(f"  stats: mean_exec={sum(execs)/len(execs):.2f}s  "
              f"mean_per_step={sum(steps_ms)/len(steps_ms):.0f}ms  "
              f"min={min(execs):.2f}s  max={max(execs):.2f}s")

    if tmp_mask is not None:
        try:
            tmp_mask.unlink()
        except OSError:
            pass
    return results


def cli(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="ComfyUI direct benchmark.")
    ap.add_argument("--url", default=os.environ.get("COMFYUI_URL", "http://127.0.0.1:8189"))
    ap.add_argument("--weights", choices=list(WEIGHT_PROFILES),
                    help="Weight profile to bench (builds a minimal workflow).")
    ap.add_argument("--workflow", type=Path,
                    help="Submit an existing workflow JSON file (e.g. the "
                         "regional production workflow). Mutually exclusive "
                         "with --weights. Loaders are honoured as-is; this "
                         "bench only patches width/height/steps/prompt/seed "
                         "and optionally the mask.")
    ap.add_argument("--mask", type=Path,
                    help="Path to a mask PNG to upload for LoadImage node 100. "
                         "If the workflow has node 100 and --mask is omitted, "
                         "a default rectangular mask is generated.")
    ap.add_argument("--calm-prompt",
                    help="Override the calm-region prompt (node 102) when "
                         "running --workflow with regional conditioning.")
    ap.add_argument("--fixed-mask-name", action="store_true",
                    help="Reuse the same uploaded mask filename across all "
                         "repeats (test whether UUID-filename churn is the "
                         "cache-invalidator).")
    ap.add_argument("--repeats", type=int, default=5,
                    help="Jobs in the series (default: 5).")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--prompt", default=DEFAULT_POSITIVE_PROMPT)
    ap.add_argument("--vary-prompts", action="store_true",
                    help="Use a different prompt from VARIED_PROMPTS for each "
                         "repeat instead of the same prompt throughout. Tests "
                         "whether prompt text change alone causes model reload.")
    ap.add_argument("--sweep", action="store_true",
                    help="Run a preset comparison across profiles and canvases. "
                         "Overrides --weights/--width/--height/--repeats.")
    ap.add_argument("--out", type=Path,
                    help="Append all result records to this JSONL file.")
    args = ap.parse_args(argv)

    url = args.url.rstrip("/")
    print(f"ComfyUI URL: {url}")

    # Fail fast if unreachable
    try:
        s = requests.get(f"{url}/system_stats", timeout=5)
        s.raise_for_status()
    except Exception as e:
        print(f"Cannot reach ComfyUI at {url}: {e}", file=sys.stderr)
        return 2

    if args.workflow and args.weights:
        print("--workflow and --weights are mutually exclusive.", file=sys.stderr)
        return 2

    all_results: List[dict] = []
    if args.workflow:
        if not args.workflow.exists():
            print(f"Workflow file not found: {args.workflow}", file=sys.stderr)
            return 2
        label = f"workflow={args.workflow.name}"
        rs = _run_series_workflow(
            url, args.workflow,
            args.width, args.height, args.steps,
            args.prompt, args.calm_prompt,
            args.mask, args.fixed_mask_name,
            args.repeats, label,
            vary_prompts=args.vary_prompts,
        )
        all_results.extend(rs)
    elif args.sweep:
        # A compact preset: same canvas, both weight formats, 5 repeats each.
        # First the BF16 baseline, then NVFP4, so warm-up bias is consistent.
        canvases = [(1024, 1024), (1000, 1500), (1200, 1800)]
        for prof in ("bf16", "nvfp4"):
            for w, h in canvases:
                label = f"profile={prof}  canvas={w}x{h}"
                rs = _run_series(url, prof, w, h, args.steps, args.guidance,
                                 args.prompt, args.repeats, label,
                                 vary_prompts=args.vary_prompts)
                all_results.extend(rs)
    else:
        if not args.weights:
            print("Either --weights, --workflow, or --sweep must be set.", file=sys.stderr)
            return 2
        label = f"profile={args.weights}  canvas={args.width}x{args.height}"
        rs = _run_series(url, args.weights, args.width, args.height,
                         args.steps, args.guidance, args.prompt,
                         args.repeats, label,
                         vary_prompts=args.vary_prompts)
        all_results.extend(rs)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as f:
            for r in all_results:
                f.write(json.dumps(r) + "\n")
        print(f"\nAppended {len(all_results)} records to {args.out}")

    # Summary table
    print("\n=== summary ===")
    by_profile: dict = {}
    for r in all_results:
        if "error" in r:
            continue
        key = (r["profile"], r["canvas"])
        by_profile.setdefault(key, []).append(r)
    print(f"  {'profile':>12s}  {'canvas':>10s}  {'n':>2s}  "
          f"{'mean_exec':>10s}  {'mean/step':>10s}  {'min':>6s}  {'max':>6s}")
    for (profile, canvas), rs in sorted(by_profile.items()):
        execs = [r["execution_s"] for r in rs]
        per_step = [r["per_step_approx_ms"] for r in rs]
        print(f"  {profile:>12s}  {canvas:>10s}  {len(rs):>2d}  "
              f"{sum(execs)/len(execs):>9.2f}s  "
              f"{sum(per_step)/len(per_step):>8.0f}ms  "
              f"{min(execs):>5.2f}s  {max(execs):>5.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(cli())
