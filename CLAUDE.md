# Amegilla — Notes for Claude

See README.md for full project documentation, setup, and architecture.

## Non-obvious gotchas

- **Qwen3.5-9B is MoE** — LoRA + AWQ on MoE had a vLLM bug; requires vLLM built from main (not release wheels) via `eugr/spark-vllm-docker`
- **AWQ requires `float16`** — `bfloat16` will error; `awq_marlin` is faster but incompatible with LoRA
- **Thinking mode** — the LoRA chat template re-enables thinking by default; all LLM requests must include `chat_template_kwargs: {"enable_thinking": false}` in the payload
- **Diffusers** — use `DiffusionPipeline.from_pretrained(..., torch_dtype=torch.bfloat16).to("cuda")`; `device_map="cuda"` not supported in 0.31
- **Layout LoRA** — checkpoint-390 preferred over final checkpoint (lower loss, avoids overfitting)
- **`load_env()` overwrites** — uses direct assignment not `setdefault`, so saved `.env` values always take effect on next launch
