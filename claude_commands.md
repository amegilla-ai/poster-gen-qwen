# Commands

## Full retrain - lora1_design (no-unsloth, attention-only) [2026-04-10 16:00]

```bash
cd /home/haidij/qwen-train && IMAGE=dgx-spark-qwen3.5-no-unsloth ./run_train.sh --dataset /workspace/data/lora1_design_sharegpt.jsonl --output_dir /workspace/outputs/lora1_design_v2 --num_train_epochs 3 --batch_size 4 --gradient_accumulation_steps 4 --lora_r 16 --max_seq_length 1024
```

## Full retrain - lora2_layout (no-unsloth, attention-only) [2026-04-10 16:00]

```bash
cd /home/haidij/qwen-train && IMAGE=dgx-spark-qwen3.5-no-unsloth ./run_train.sh --dataset /workspace/data/lora2_layout_sharegpt.jsonl --output_dir /workspace/outputs/lora2_layout_v2 --num_train_epochs 4 --batch_size 4 --gradient_accumulation_steps 4 --lora_r 16
```

## Check adapter config is clean after training [2026-04-10 16:00]

```bash
python3 -c "import json; [print(p.split('/')[-3], cfg.get('target_parameters','NOT PRESENT'), cfg.get('target_modules')) for p in ['/home/haidij/qwen-train/outputs/lora1_design_v2/lora_adapter/adapter_config.json','/home/haidij/qwen-train/outputs/lora2_layout_v2/lora_adapter/adapter_config.json'] for cfg in [json.load(open(p))]]"
```

## Deploy both retrained LoRAs on FP8 base [2026-04-10 16:00]

```bash
docker rm -f vllm-server && docker run --name vllm-server --gpus all --privileged --net host --shm-size 4g -v /home/haidij/.cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B-FP8:/models/Qwen3.5-35B-A3B-FP8:ro -v /home/haidij/qwen-train/outputs/lora1_design_v2/lora_adapter:/models/lora1_design:ro -v /home/haidij/qwen-train/outputs/lora2_layout_v2/lora_adapter:/models/lora2_layout:ro -e MODEL_PATH=/models/Qwen3.5-35B-A3B-FP8/snapshots/0b2752837483aa34b3db6e83e151b150c0e00e49 -e MAX_MODEL_LEN=32768 -e GPU_MEMORY_UTIL=0.4 -e PORT=8004 -e ATTENTION_BACKEND=FLASHINFER -e TOOL_CALL_PARSER=qwen3_coder -e REASONING_PARSER=qwen3 -e OMP_NUM_THREADS=20 vllm-qwen3.5-gb10-patched --load-format fastsafetensors --enable-prefix-caching --enable-lora --lora-modules image-prompt=/models/lora1_design layout=/models/lora2_layout --max-num-batched-tokens 8192 --kv-cache-dtype fp8_e4m3
```

## Test vLLM - base and LoRA adapters [2026-04-10 16:00]

```bash
curl -s http://localhost:8004/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"/models/Qwen3.5-35B-A3B-FP8/snapshots/0b2752837483aa34b3db6e83e151b150c0e00e49","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":10}' | jq .choices[0].message.content
```

```bash
curl -s http://localhost:8004/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"image-prompt","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":10}' | jq .choices[0].message.content
```

```bash
curl -s http://localhost:8004/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"layout","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":10}' | jq .choices[0].message.content
```

## Build patched vLLM image (PR #36603 fix) [2026-04-10 10:15]

```bash
docker build -f /home/haidij/Projects/poster-gen-qwen/models/Dockerfile.vllm-patched -t vllm-qwen3.5-gb10-patched /home/haidij/Projects/poster-gen-qwen/models/
```

## Build training image without Unsloth [2026-04-10 10:15]

```bash
docker build -f /home/haidij/qwen-train/Dockerfile.no-unsloth -t dgx-spark-qwen3.5-no-unsloth /home/haidij/qwen-train/
```

## llama.cpp - Gemma 4 26B

```bash
LD_LIBRARY_PATH=/home/haidij/.unsloth/llama.cpp/build/bin /home/haidij/.unsloth/llama.cpp/build/bin/llama-server -m /home/haidij/.cache/huggingface/hub/models--unsloth--gemma-4-26b-a4b-it-gguf/snapshots/2f6caf1733f31c87fdcfda391e978120033609a0/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf --mmproj /home/haidij/.cache/huggingface/hub/models--unsloth--gemma-4-26b-a4b-it-gguf/snapshots/2f6caf1733f31c87fdcfda391e978120033609a0/mmproj-BF16.gguf --host 0.0.0.0 --port 8004 -ngl 999 -c 32768 -b 8096 -ub 8096 --parallel 4 --flash-attn on --no-mmap --cache-type-k q8_0 --cache-type-v q8_0 --jinja
```

## Compare LoRA vs base model output (real pipeline format)

```bash
python3 /home/haidij/Projects/poster-gen-qwen/tools/compare_lora.py
```

---

## What didn't work (do not retry)

**Unsloth training container for LoRAs**
Unsloth intercepts `get_peft_model` at import time and injects `target_parameters` (MoE expert layers) into `adapter_config.json` regardless of `target_modules`. vLLM cannot load adapters with `target_parameters`. Fix: use `dgx-spark-qwen3.5-no-unsloth` image.

**LoRAs targeting gate/up/down_proj (MoE expert layers)**
vLLM silently ignores LoRA weights on MoE expert layers for this model. The adapter loads but has no effect on output. Fix: attention-only targets (q/k/v/o_proj only).

**Merging LoRAs into bf16 base then naive FP8 quantization**
Block-wise FP8 quantization without calibration data produces garbage output. The Qwen FP8 model was quantized with llm-compressor using real calibration data. llm-compressor is not available in the training container. Do not retry this path.

**Serving merged bf16 model directly**
~70GB model, exceeds memory budget when running alongside other services on 128GB unified RAM.

**Serving merged_both with --quantization fp8**
Triton rotary kernel crash on SM121 (GB10). Root cause: bf16 vision weights + fp8 text in same model triggers a kernel path that fails on this GPU. The original FP8 model works because it was purpose-built as FP8.
