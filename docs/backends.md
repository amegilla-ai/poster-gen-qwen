# Switching inference backends

## What controls which backend runs

One env var in `.env`:

```
LLM_BACKEND=vllm       # default
LLM_BACKEND=llamacpp
```

Everything else (endpoint URL, model name, launch flags) is read from backend-specific vars. No code changes needed to switch.

---

## vLLM (current default)

Relevant `.env` vars:

```bash
LLM_BACKEND=vllm
VLLM_ENDPOINT=http://127.0.0.1:8051/v1
VLLM_BASE_MODEL=QuantTrio/Qwen3.5-9B-AWQ   # HuggingFace ID
LLM_BASE_MODEL=                             # leave blank — falls back to VLLM_BASE_MODEL

# LoRA adapter names (sent as "model" field at inference time)
LORA_IMAGE_PROMPT=image-prompt
LORA_LAYOUT=layout

# LoRA checkpoint paths (set via admin UI file browser)
LORA_IMAGE_PROMPT_PATH=/path/to/image-prompt-checkpoint
LORA_LAYOUT_PATH=/path/to/layout-checkpoint

# Server tuning
VLLM_GPU_MEMORY_UTILIZATION=0.5
VLLM_MAX_MODEL_LEN=16384
VLLM_MAX_NUM_SEQS=40
VLLM_MAX_NUM_BATCHED_TOKENS=16384
VLLM_QUANTIZATION=awq_marlin
VLLM_DTYPE=float16
VLLM_ATTENTION_BACKEND=
```

Launch: use the **Start** button in admin, or `python utilities/start_models.py`.

LoRA adapters are passed to vLLM as `--lora-modules image-prompt=/path layout=/path` and selected
per-request via the `model` field. The pipeline uses `LORA_IMAGE_PROMPT` / `LORA_LAYOUT` names for
design/layout stages, and `LLM_BASE_MODEL` for VLM/typography stages.

---

## llama.cpp (llama-server)

Relevant `.env` vars:

```bash
LLM_BACKEND=llamacpp
LLAMACPP_ENDPOINT=http://127.0.0.1:8052/v1
LLAMACPP_PORT=8052
LLAMACPP_MODEL=/path/to/model.gguf          # required — path to base model GGUF
LLM_BASE_MODEL=qwen3.5                      # model name llama-server reports (check /v1/models)

# LoRA adapter names — must match the aliases given at launch
LORA_IMAGE_PROMPT=image-prompt
LORA_LAYOUT=layout

# LoRA checkpoint paths (same admin UI, same fields)
LORA_IMAGE_PROMPT_PATH=/path/to/image-prompt.gguf
LORA_LAYOUT_PATH=/path/to/layout.gguf

# Server tuning
LLAMACPP_N_GPU_LAYERS=99                    # layers offloaded to GPU; 99 = all
LLAMACPP_CTX_SIZE=16384
LLAMACPP_N_PARALLEL=4                       # concurrent request slots
LLAMACPP_FLASH_ATTN=true
```

The generated launch command looks like:

```
/home/haidij/.unsloth/llama.cpp/build/bin/llama-server \
  -m /path/to/model.gguf \
  --host 0.0.0.0 \
  --port 8004 \
  -ngl 999 \
  -c 128000 \
  -b 8096 \
  -ub 8096 \
  --parallel 4 \
  --flash-attn on \
  --no-mmap \
  --jinja \
  --lora-init-without-apply \
  --lora /path/to/image-prompt.gguf,/path/to/layout.gguf
```

`--jinja` is required for `chat_template_kwargs` (`enable_thinking: false`) to work. Without it
llama-server ignores the field and Qwen3 will think by default.

`--lora-init-without-apply` loads LoRAs into VRAM but keeps them inactive. Each request then
activates the right adapter via the `lora` field in the payload:

```json
{"lora": [{"id": 0, "scale": 1.0}]}
```

LoRA index is determined by the order of `--lora` flags at launch:
- index 0 — image-prompt LoRA (`LORA_IMAGE_PROMPT_PATH`)
- index 1 — layout LoRA (`LORA_LAYOUT_PATH`)

Base model requests (VLM, typography) send no `lora` field — all adapters default to scale 0.0.

`LLM_BASE_MODEL` needs to match what llama-server reports as the model name. Check with:

```bash
curl http://127.0.0.1:8052/v1/models | jq '.data[].id'
```

---

## Adding a new backend

1. Add a class in `utilities/backends.py` extending `LLMBackend`
2. Implement `build_payload()`, `build_vision_payload()`, `start()`
3. Set `model_id`, `name`, `port`, `version`
4. Add a `_start_<name>_terminal()` function in `utilities/start_models.py` and register it in `START_FNS`
5. Register the class in `_BACKENDS` in `backends.py`
6. Add any new launch params to `utilities/config.py` and to `SETTINGS_KEYS` in `ui/main.py`
