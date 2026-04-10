# Fine-Tuning Qwen3.5-35B-A3B LoRAs on a DGX Spark and Serving Them with vLLM

The NVIDIA DGX Spark is a compelling single-node AI system - a 128 GB unified memory machine where CPU and GPU share the same physical pool. That architecture creates some non-obvious problems when you try to fine-tune large models on it, and some equally non-obvious problems when you try to serve those adapters afterward.

This post covers both ends: training LoRA adapters for a 35B MoE model on a single Spark, and loading them into a custom vLLM container for inference.

---

## The Model

Qwen3.5-35B-A3B is a Mixture-of-Experts vision-language model from Qwen. Despite the 35B parameter count, only ~3B parameters are active per token - which makes it fast to run but means the full model still weighs 67 GB on disk in bf16.

---

## Problem 1: Loading 67 GB on 119 GB of Unified Memory

The Spark's 128 GB pool looks generous until you try to load a 67 GB model. It dies at exactly 66% every time.

The reason is the way HuggingFace loads safetensors files. On a normal discrete-GPU system, it memory-maps the files into CPU address space and materializes tensors into GPU VRAM - two separate pools. On DGX Spark's unified memory, the mmap page cache and CUDA tensors compete for the same 119 GB:

```
mmap page cache:     ~67 GB
CUDA tensors:        ~67 GB
                    ------
Total:              ~134 GB  >  119 GB available  ->  OOM at 66%
```

The fix is a monkey-patch called `_EagerSafeOpen`. It replaces `transformers`' default `safe_open` with a wrapper that:
- Opens one safetensors shard at a time
- Loads all tensors directly to `cuda:0` (bypassing the CPU page cache path)
- Closes the file handle
- Calls `posix_fadvise(POSIX_FADV_DONTNEED)` to evict the mmap pages from the kernel page cache

Peak memory drops from ~134 GB to ~72 GB. The model loads cleanly.

---

## Problem 2: Unsloth's MoE LoRA Format

The standard Unsloth approach - `FastModel.get_peft_model()` - injects extra parameters targeting MoE expert layers using Unsloth's own internal format. vLLM cannot load these adapters.

The fix is straightforward: skip `FastModel.get_peft_model()` and use standard PEFT directly:

```python
from peft import LoraConfig, get_peft_model

peft_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, peft_config)
```

Standard PEFT output loads cleanly into vLLM.

---

## Problem 3: The VL Model Key Prefix Mismatch

After training, the adapter keys looked like:

```
base_model.model.model.language_model.layers.0.mlp.experts...
```

vLLM expects:

```
base_model.model.layers.0.mlp.experts...
```

The extra `model.language_model` nesting is because Qwen3.5-35B-A3B is a vision-language model - PEFT wraps the full VL model, so the language backbone sits one level deeper than vLLM's LoRA loader expects. The result was a crash deep in vLLM's fused MoE layer activation: `assert isinstance(lora_a, list)`.

The fix is a small remapping script that rewrites the safetensors file in place:

```python
OLD_PREFIX = "base_model.model.model.language_model."
NEW_PREFIX = "base_model.model."

tensors = load_file("adapter_model.safetensors")
remapped = {
    NEW_PREFIX + k[len(OLD_PREFIX):] if k.startswith(OLD_PREFIX) else k: v
    for k, v in tensors.items()
}
save_file(remapped, "adapter_model.safetensors")
```

480 keys remapped, no retraining required.

---

## Problem 4: Unsloth Patches `adapter_config.json` Even With Standard PEFT

Using standard `get_peft_model` avoids the MoE format issue, but Unsloth still patches the PEFT library internally at import time. When you save the adapter, it writes two extra fields into `adapter_config.json`:

- `target_parameters` - a list of MoE expert layer paths (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`)
- `auto_mapping` - an Unsloth-specific field

vLLM reads these fields and loads the adapter - no error, no warning. But the weights are silently not applied. The model outputs are identical to the base model.

The fix is to strip those fields before loading into vLLM. Because the adapter files are written by a Docker training container running as root, they require `sudo`:

```bash
sudo python3 -c "
import json, shutil
for path in [
    '/home/haidij/qwen-train/outputs/lora1_design/lora_adapter/adapter_config.json',
    '/home/haidij/qwen-train/outputs/lora2_layout/lora_adapter/adapter_config.json',
]:
    shutil.copy2(path, path + '.bak')
    with open(path) as f:
        cfg = json.load(f)
    cfg.pop('target_parameters', None)
    cfg.pop('auto_mapping', None)
    with open(path, 'w') as f:
        json.dump(cfg, f, indent=2)
    print('Fixed:', path)
"
```

After running this, restart vLLM. The adapters will apply correctly.

Note: this fix is only needed when training with the Unsloth library. If you train with standard HuggingFace Trainer + PEFT without Unsloth imported, the adapter_config.json will be clean.

---

## Serving with vLLM

The inference container is `hellohal2064/vllm-qwen3.5-gb10` - a custom vLLM 0.17.1 build with SM121 Blackwell support, FlashInfer, and Triton MoE kernels pre-compiled for the GB10. It runs the FP8-quantized model at ~53 tokens/second.

LoRAs are loaded at startup via `--lora-modules` and selected per-request by sending the adapter name as the `model` field in the OpenAI-compatible API:

```bash
# design LoRA
curl http://localhost:8004/v1/chat/completions \
  -d '{"model": "image-prompt", "messages": [...]}'

# layout LoRA
curl http://localhost:8004/v1/chat/completions \
  -d '{"model": "layout", "messages": [...]}'

# base model
curl http://localhost:8004/v1/chat/completions \
  -d '{"model": "/models/Qwen3.5-35B-A3B-FP8/snapshots/...", "messages": [...]}'
```

One server instance handles all three - no adapter swapping overhead, no separate processes.

---

## Summary of Fixes

| Problem | Fix |
|---|---|
| OOM at 66% during training | `_EagerSafeOpen` - eager per-shard CUDA loading + page cache eviction |
| Unsloth MoE LoRA format incompatible with vLLM | Use standard `peft.LoraConfig` + `get_peft_model` instead of `FastModel.get_peft_model` |
| PEFT VL model key prefix mismatch | Remap safetensors keys: strip `model.language_model` nesting |
| Unsloth patches `adapter_config.json` with `target_parameters` / `auto_mapping` | Remove those fields with `sudo python3` before loading into vLLM |
