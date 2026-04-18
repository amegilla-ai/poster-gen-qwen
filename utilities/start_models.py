#!/usr/bin/env python3
"""Start vLLM + ComfyUI for Amegilla v2"""
import os
import subprocess
import sys
import time
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_env():
    """Load .env into os.environ (simple key=value, no quotes required).

    Commented-out keys (#KEY=value) are explicitly unset from os.environ so that
    a previously loaded value doesn't persist after a key is disabled.
    """
    if not ENV_PATH.exists():
        return
    active = {}
    commented = []
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#") and "=" in line:
            commented.append(line[1:].partition("=")[0].strip())
            continue
        if line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        active[key.strip()] = val.strip()
    for key, val in active.items():
        os.environ[key] = val
    for key in commented:
        if key not in active:
            os.environ.pop(key, None)


def save_env_vars(updates: dict):
    """Write/update specific keys in .env, preserving other lines."""
    lines = ENV_PATH.read_text().splitlines() if ENV_PATH.exists() else []
    existing = {}
    for i, line in enumerate(lines):
        if "=" in line and not line.strip().startswith("#"):
            key = line.partition("=")[0].strip()
            existing[key] = i

    for key, val in updates.items():
        if key in existing:
            lines[existing[key]] = f"{key}={val}"
        else:
            lines.append(f"{key}={val}")

    ENV_PATH.write_text("\n".join(lines) + "\n")
    # Reflect changes into current process
    for key, val in updates.items():
        os.environ[key] = val


def load_lora_config() -> dict:
    load_env()
    return {
        "image_prompt": os.environ.get("LORA_IMAGE_PROMPT_PATH", ""),
        "layout":       os.environ.get("LORA_LAYOUT_PATH", ""),
    }


def save_lora_config(config: dict):
    save_env_vars({
        "LORA_IMAGE_PROMPT_PATH": config.get("image_prompt", ""),
        "LORA_LAYOUT_PATH":       config.get("layout", ""),
    })


def build_lora_modules_flag() -> str:
    load_env()
    lora_image_prompt_name = os.environ.get("LORA_IMAGE_PROMPT", "image-prompt")
    lora_layout_name = os.environ.get("LORA_LAYOUT", "layout")
    image_prompt_enabled = os.environ.get("LORA_IMAGE_PROMPT_ENABLED", "true").lower() == "true"
    layout_enabled = os.environ.get("LORA_LAYOUT_ENABLED", "true").lower() == "true"
    config = load_lora_config()
    mapping = [
        (config["image_prompt"], lora_image_prompt_name, image_prompt_enabled),
        (config["layout"],       lora_layout_name,       layout_enabled),
    ]
    parts = [f"{name}={path}" for path, name, enabled in mapping if path.strip() and enabled]
    if not parts:
        return ""
    return "--lora-modules " + " ".join(parts)


def _start_vllm_terminal():
    load_env()
    base_model    = os.environ.get("VLLM_BASE_MODEL",                "Qwen/Qwen3.5-9B")
    gpu_mem       = os.environ.get("VLLM_GPU_MEMORY_UTILIZATION",   "0.5")
    max_model_len = os.environ.get("VLLM_MAX_MODEL_LEN",            "16384")
    max_num_seqs  = os.environ.get("VLLM_MAX_NUM_SEQS",             "40")
    max_batched   = os.environ.get("VLLM_MAX_NUM_BATCHED_TOKENS",   "16384")
    quantization  = os.environ.get("VLLM_QUANTIZATION",             "")
    dtype         = os.environ.get("VLLM_DTYPE",                    "float16" if quantization == "awq" else "bfloat16")
    attention     = os.environ.get("VLLM_ATTENTION_BACKEND",        "")
    lora_flag = build_lora_modules_flag()
    enable_lora = "--enable-lora " if lora_flag else ""

    # Mount LoRA paths into the container via VLLM_SPARK_EXTRA_DOCKER_ARGS
    lora_config = load_lora_config()
    extra_mounts = []
    for path in [lora_config.get("image_prompt", ""), lora_config.get("layout", "")]:
        path = path.strip()
        if path:
            # Mount the parent directory so the checkpoint folder is accessible
            parent = str(Path(path).parent)
            mount = f"-v {parent}:{parent}"
            if mount not in extra_mounts:
                extra_mounts.append(mount)
    extra_docker_args = " ".join(extra_mounts)

    print(f"Starting vLLM ({base_model}) on port 8051 in new terminal...")
    env_prefix = f"VLLM_SPARK_EXTRA_DOCKER_ARGS='{extra_docker_args}' " if extra_docker_args else ""
    cmd = (
        f"{env_prefix}~/vllm/spark-vllm-docker/launch-cluster.sh --solo exec "
        f"vllm serve {base_model} "
        f"{'--quantization ' + quantization + ' ' if quantization.strip() else ''}"
        f"--gpu-memory-utilization {gpu_mem} "
        f"--max-model-len {max_model_len} "
        f"--max-num-seqs {max_num_seqs} "
        f"--max-num-batched-tokens {max_batched} "
        "--enable-prefix-caching "
        "--enable-chunked-prefill "
        f"{enable_lora}"
        "--trust-remote-code "
        f"--dtype {dtype} "
        f"{'--attention-backend ' + attention + ' ' if attention.strip() else ''}"
        "--uvicorn-log-level info "
        f"{lora_flag} "
        "--port 8051; "
        "exec bash"
    )
    subprocess.Popen(["gnome-terminal", "--", "bash", "-c", cmd])



def _build_llamacpp_lora_flags() -> str:
    """Build --lora flag for llama-server (index order: image-prompt=0, layout=1).

    Uses comma-separated paths for multiple adapters (new llama-server format).
    No --lora-alias needed — adapters are selected per-request by index via the
    lora field: [{"id": 0, "scale": 1.0}]. Order here must match LlamaCppBackend._build_lora_map().
    """
    load_env()
    image_prompt_enabled = os.environ.get("LORA_IMAGE_PROMPT_ENABLED", "true").lower() == "true"
    layout_enabled = os.environ.get("LORA_LAYOUT_ENABLED", "true").lower() == "true"
    config = load_lora_config()
    paths = [
        p for p, enabled in [
            (config["image_prompt"], image_prompt_enabled),
            (config["layout"],       layout_enabled),
        ] if p.strip() and enabled
    ]
    if not paths:
        return ""
    return f"--lora {','.join(paths)}"


def _start_llamacpp_terminal():
    load_env()
    model      = os.environ.get("LLAMACPP_MODEL", "")
    mmproj     = os.environ.get("LLAMACPP_MMPROJ", "").strip()
    host       = os.environ.get("LLAMACPP_HOST", "0.0.0.0")
    port       = os.environ.get("LLAMACPP_PORT", "8004")
    n_gpu      = os.environ.get("LLAMACPP_N_GPU_LAYERS", "999")
    ctx        = os.environ.get("LLAMACPP_CTX_SIZE", "128000")
    batch      = os.environ.get("LLAMACPP_BATCH_SIZE", "8096")
    ub         = os.environ.get("LLAMACPP_UB_SIZE", "8096")
    n_parallel = os.environ.get("LLAMACPP_N_PARALLEL", "4")
    flash_attn = os.environ.get("LLAMACPP_FLASH_ATTN", "true")
    no_mmap    = os.environ.get("LLAMACPP_NO_MMAP", "true")
    k_quant   = os.environ.get("LLAMACPP_K_CACHE","q8_0")
    v_quant   = os.environ.get("LLAMACPP_V_CACHE","q8_0")
    lora_flags = _build_llamacpp_lora_flags()

    if not model:
        print("ERROR: LLAMACPP_MODEL is not set. Set it in admin settings.")
        return

    print(f"Starting llama-server ({model}) on port {port} in new terminal...")
    cmd = (
        f"LD_LIBRARY_PATH=/home/haidij/.unsloth/llama.cpp/build/bin "
        f"/home/haidij/.unsloth/llama.cpp/build/bin/llama-server "
        f"-m {model} "
        f"{'--mmproj ' + mmproj + ' ' if mmproj else ''}"
        f"--host {host} "
        f"--port {port} "
        f"-ngl {n_gpu} "
        f"-c {ctx} "
        f"-b {batch} "
        f"-ub {ub} "
        f"--parallel {n_parallel} "
        f"{'--flash-attn on ' if flash_attn == 'true' else ''}"
        f"{'--no-mmap ' if no_mmap == 'true' else ''}"
        f"--cache-type-k {k_quant} "
        f"--cache-type-v {v_quant} "
        "--jinja "
        f"{'--lora-init-without-apply ' if lora_flags else ''}"
        f"{lora_flags}; "
        "exec bash"
    )
    subprocess.Popen(["gnome-terminal", "--", "bash", "-c", cmd])



COMFY_COMPOSE_DIR = Path.home() / "DGX-Spark-ComfyUI"


def start_comfyui_terminal():
    """Start the DGX-Spark-ComfyUI container via docker compose.

    The canonical ComfyUI setup on this machine is the `comfyui-spark` container
    built from ~/DGX-Spark-ComfyUI/ (CUDA 13.1, PyTorch cu130, SageAttention
    compiled for sm_121, comfy_kitchen NVFP4 wheel + unified-memory patch).
    See docs/comfy-mem.md for the patch rationale.
    """
    compose_file = COMFY_COMPOSE_DIR / "docker-compose.yml"
    if not compose_file.exists():
        print(f"error: {compose_file} not found. Is ~/DGX-Spark-ComfyUI/ cloned?")
        return
    print("Starting comfyui-spark container on port 8188...")
    subprocess.Popen(
        ["docker", "compose", "-f", str(compose_file), "up", "-d"],
        cwd=str(COMFY_COMPOSE_DIR),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def stop_comfyui_container():
    compose_file = COMFY_COMPOSE_DIR / "docker-compose.yml"
    if not compose_file.exists():
        return
    subprocess.run(
        ["docker", "compose", "-f", str(compose_file), "down"],
        cwd=str(COMFY_COMPOSE_DIR),
        capture_output=True,
    )


def start_diffusers_warmup():
    """Pre-load the diffusers pipeline into VRAM in a background thread."""
    import threading
    load_env()
    model_id = os.environ.get("DIFFUSERS_MODEL_ID", "black-forest-labs/FLUX.1-schnell")
    print(f"Pre-loading diffusers model ({model_id}) in background...")

    def _load():
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
            from generation.background_generation_diffusers import _get_pipeline
            _get_pipeline()
            print(f"Diffusers model ready: {model_id}")
        except Exception as e:
            print(f"Diffusers warmup failed: {e}")

    threading.Thread(target=_load, daemon=True).start()


def _compose_path(name: str) -> Path:
    """Return absolute path to a docker-compose file under models/."""
    return Path(__file__).resolve().parents[1] / "models" / name


def _compose_up(filename: str):
    """Bring up a compose stack in detached mode. Non-blocking — the container
    loads weights on its own schedule; admin UI polls /health via _check_alive."""
    path = _compose_path(filename)
    subprocess.Popen(
        ["docker", "compose", "-f", str(path), "up", "-d"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _compose_down(filename: str):
    path = _compose_path(filename)
    subprocess.run(
        ["docker", "compose", "-f", str(path), "down"],
        capture_output=True,
    )


def _start_vllm_a3b():
    """Qwen3.5-35B-A3B-FP8 MoE on port 8005 — current production path."""
    _compose_up("docker-compose.vllm-a3b.yml")


def _stop_vllm_a3b():
    _compose_down("docker-compose.vllm-a3b.yml")


def _start_vllm_27b_lora():
    """Qwen3.5-27B-FP8 + layout LoRA on port 8004 — legacy LoRA path, kept for A/B."""
    _compose_up("docker-compose.vllm.yml")


def _stop_vllm_27b_lora():
    _compose_down("docker-compose.vllm.yml")


START_FNS = {
    "vllm-a3b": _start_vllm_a3b,
    "vllm-27b-lora": _start_vllm_27b_lora,
    "vllm": _start_vllm_terminal,  # legacy terminal launch — not wired into UI admin anymore
    "llamacpp": _start_llamacpp_terminal,
    "comfy-ui": start_comfyui_terminal,
    "diffusers": start_diffusers_warmup,
}

STOP_FNS = {
    "vllm-a3b": _stop_vllm_a3b,
    "vllm-27b-lora": _stop_vllm_27b_lora,
    "comfy-ui": stop_comfyui_container,
}


def start_all():
    load_env()
    image_backend = os.environ.get("IMAGE_BACKEND", "comfyui")
    print("Starting all services...")
    if image_backend == "comfyui":
        start_comfyui_terminal()
        time.sleep(1)
    elif image_backend == "diffusers":
        start_diffusers_warmup()
        time.sleep(1)
    llm_backend = os.environ.get("LLM_BACKEND", "vllm")
    if llm_backend == "vllm":
        _start_vllm_a3b()
    else:
        _start_llamacpp_terminal()
    print("All services started")


def stop_all():
    print("Stopping all services...")
    stop_comfyui_container()
    _stop_vllm_a3b()
    # fuser calls kept as a belt-and-braces cleanup for legacy terminal-launched
    # processes (llama.cpp, old non-docker ComfyUI). Docker containers above
    # are the preferred path now.
    for port in (8004, 8005, 8051, 8188):
        subprocess.run(["fuser", "-k", f"{port}/tcp"], capture_output=True)
    print("Stopped")


if __name__ == "__main__":
    if "stop" in sys.argv:
        stop_all()
    else:
        start_all()
