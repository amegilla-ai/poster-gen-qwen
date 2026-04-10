from datetime import datetime
from pathlib import Path

LOG_DIR = Path(__file__).parent.parent / "logs"


def _config_summary() -> str:
    import os
    lines = []
    backend = os.getenv('LLM_BACKEND', 'llamacpp')
    if backend == 'vllm':
        llm_id = os.getenv('LLM_BASE_MODEL', os.getenv('VLLM_BASE_MODEL', '?'))
        lines.append(f"  LLM:         vllm / {llm_id}")
    else:
        llm_id = os.getenv('LLAMACPP_MODEL', '').split('/')[-1] or os.getenv('LLM_BASE_MODEL', '?')
        lines.append(f"  LLM:         llamacpp / {llm_id}")
    lines.append(f"  Image:       {os.getenv('IMAGE_BACKEND', 'comfyui')} / {os.getenv('DIFFUSERS_MODEL_ID', '') or os.getenv('COMFYUI_WORKFLOW', '?')}")
    fp8 = os.getenv('DIFFUSERS_FP8_TRANSFORMER_REPO', '')
    if fp8:
        lines.append(f"  FP8:         {fp8}")
    lines.append(f"  VLM:         {'enabled' if os.getenv('ENABLE_VLM', 'true').lower() == 'true' else 'disabled'} / {os.getenv('VLM_ENDPOINT', '?')}")
    lora_ip = os.getenv('LORA_IMAGE_PROMPT', '')
    lora_ip_on = os.getenv('LORA_IMAGE_PROMPT_ENABLED', 'false').lower() == 'true'
    lora_lo = os.getenv('LORA_LAYOUT', '')
    lora_lo_on = os.getenv('LORA_LAYOUT_ENABLED', 'false').lower() == 'true'
    lines.append(f"  LoRA design: {lora_ip or '-'} ({'on' if lora_ip_on else 'off'})")
    lines.append(f"  LoRA layout: {lora_lo or '-'} ({'on' if lora_lo_on else 'off'})")
    return '\n'.join(lines)


def log_config_with_refine(id: str, refine_iterations: int):
    """Append refine_iterations to an already-started log."""
    import os
    log_file = LOG_DIR / f"{id}.log"
    summary_file = LOG_DIR / f"{id}.summary.log"
    line = f"  Refine passes: {refine_iterations}\n"
    with open(log_file, 'a') as f:
        f.write(line)
    with open(summary_file, 'a') as f:
        f.write(f"[config] refine_passes={refine_iterations}\n")


def start_log(id: str):
    LOG_DIR.mkdir(exist_ok=True)
    log_file = LOG_DIR / f"{id}.log"
    if not log_file.exists():
        config = _config_summary()
        log_file.write_text(
            f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} Pipeline {id} started.\n'
            f'Config:\n{config}\n'
        )
    summary_file = LOG_DIR / f"{id}.summary.log"
    config = _config_summary()
    summary_file.write_text(
        f'[{datetime.now().strftime("%H:%M:%S")}] Pipeline {id[:8]} started\n'
        f'{config}\n'
    )


def log(id: str, message: str, variant: int | None = None):
    log_file = LOG_DIR / f"{id}.log"
    prefix = f"[v{variant}] " if variant is not None else ""
    with open(log_file, 'a') as f:
        f.write(f'{datetime.now()}: {prefix}{message}\n')


def summary_log(id: str, message: str, variant: int | None = None):
    """Write a short event to the summary log — shown in admin UI."""
    summary_file = LOG_DIR / f"{id}.summary.log"
    prefix = f"[v{variant}] " if variant is not None else ""
    with open(summary_file, 'a') as f:
        f.write(f'[{datetime.now().strftime("%H:%M:%S")}] {prefix}{message}\n')