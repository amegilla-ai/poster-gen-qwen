#!/usr/bin/env python3
"""Start vLLM + ComfyUI for Amegilla v2"""
import subprocess
import sys
import time

from utilities.config import VLLM_BASE_MODEL


def start_vllm_terminal():
    print(f"Starting vLLM ({VLLM_BASE_MODEL}) on port 8051 in new terminal...")
    cmd = (
        f"~/vllm/spark-vllm-docker/launch-cluster.sh --solo exec "
        f"vllm serve {VLLM_BASE_MODEL} "
        "--quantization awq_marlin "
        "--gpu-memory-utilization 0.85 "
        "--max-model-len 7168 "
        "--max-num-seqs 40 "
        "--max-num-batched-tokens 98304 "
        "--enable-prefix-caching "
        "--enable-chunked-prefill "
        "--enable-lora "
        "--trust-remote-code "
        "--dtype bfloat16 "
        "--attention-backend flashinfer "
        "--uvicorn-log-level info "
        "--port 8051; "
        "exec bash"
    )
    subprocess.Popen(["gnome-terminal", "--", "bash", "-c", cmd])


def start_comfyui_terminal():
    print("Starting ComfyUI on port 8188 in new terminal...")
    cmd = (
        "cd ~/ComfyUI && source custom_nodes/.venv/bin/activate && "
        "python3 main.py --listen 127.0.0.1 --disable-mmap "
        "--use-sage-attention --supports-fp8-compute "
        "--gpu-only --cache-none --port 8188; "
        "exec bash"
    )
    subprocess.Popen(["gnome-terminal", "--", "bash", "-c", cmd])


START_FNS = {
    "vllm": start_vllm_terminal,
    "comfy-ui": start_comfyui_terminal,
}


def start_all():
    print("Starting all services...")
    start_comfyui_terminal()
    time.sleep(1)
    start_vllm_terminal()
    print("All services started in separate terminals")


def stop_all():
    print("Stopping all services...")
    subprocess.run(["fuser", "-k", "8051/tcp"], capture_output=True)
    subprocess.run(["fuser", "-k", "8188/tcp"], capture_output=True)
    print("Stopped")


if __name__ == "__main__":
    if "stop" in sys.argv:
        stop_all()
    else:
        start_all()
