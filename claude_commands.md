# Commands

## Generate style-gallery thumbnails [2026-04-24]

Generates a 2:3 portrait thumbnail per entry in `ui/styles.json`, writing to the path in each style's `image` field (overwrites existing files). Uses `Flux2-Klein-9B-Regional-NVFP4.json` at 512x768 with no mask set (default placeholder is all-black = main prompt covers full frame = effectively non-regional).

Dry-run to preview planned prompts + output paths without calling ComfyUI.

```bash
cd /home/haidij/Projects/poster-gen-qwen && python3 -m tools.generate_style_thumbnails --dry-run
```

Run a single style (for iterating on one subject).

```bash
cd /home/haidij/Projects/poster-gen-qwen && python3 -m tools.generate_style_thumbnails --only "Bauhaus"
```

Run only styles whose image file is currently missing.

```bash
cd /home/haidij/Projects/poster-gen-qwen && python3 -m tools.generate_style_thumbnails --missing-only
```

Full run (113 styles, ~26 min at ~14s/image).

```bash
cd /home/haidij/Projects/poster-gen-qwen && python3 -m tools.generate_style_thumbnails
```

Custom dimensions.

```bash
cd /home/haidij/Projects/poster-gen-qwen && python3 -m tools.generate_style_thumbnails --width 640 --height 960
```

## Retained poster archive - cleanup helpers [2026-04-24]

On first UI import after the retained-archive refactor, `_migrate_retained_archive()` runs and moves signal-bearing variants into `posters/retained/`. Stragglers in `posters/` whose duplicates already exist in `retained/` are deleted automatically.

Verify migration results.

```bash
ls /home/haidij/Projects/poster-gen-qwen/posters/retained/ | wc -l
```

```bash
wc -l /home/haidij/Projects/poster-gen-qwen/posters/retained/index.jsonl
```

Legacy `data/kept_posters/` after migration (safe to leave; migration empties the files it moved).

```bash
ls /home/haidij/Projects/poster-gen-qwen/data/kept_posters/
```

Optional: remove legacy dir after confirming retained/ is populated.

```bash
rm -rf /home/haidij/Projects/poster-gen-qwen/data/kept_posters
```

## Fix fontconfig "looped directory detected" false positive [2026-04-21]

```bash
sudo rm -rf /var/cache/fontconfig/* ~/.cache/fontconfig/*
```

```bash
sudo fc-cache -frv
```

```bash
fc-cache -frv
```

```bash
fc-list | wc -l
```

## New LLM containers - Qwen3.6 AWQ + Gemma4 [2026-04-19]

Both bind to port 8005 (drop-in replacement for Qwen3.5-A3B-FP8). Only run one at a time.

**Preferred flow: use the admin UI buttons** (`/admin` page). Clicking Start on any
of the three LLM rows calls `_switch_llm_env()` which writes LLM_BASE_MODEL,
VLLM_BASE_MODEL, LAYOUT_VISUAL_PICK_MODEL and LLM_FAMILY into .env BEFORE the
container starts - so the ~15min vLLM warmup begins with correct pipeline config.
Restart the UI (Ctrl-C + rerun) after the switch so imported config constants
refresh.

Download Qwen3.6-35B-A3B-AWQ (not cached yet):

```bash
hf download QuantTrio/Qwen3.6-35B-A3B-AWQ
```

Stop current A3B then launch Qwen3.6-AWQ:

```bash
cd /home/haidij/Projects/poster-gen-qwen/models && docker compose -f docker-compose.vllm-a3b.yml down && docker compose -f docker-compose.vllm-qwen36-awq.yml up -d && docker logs -f vllm-server-qwen36-awq
```

Stop current A3B then launch Gemma4-26B-A4B-it:

```bash
cd /home/haidij/Projects/poster-gen-qwen/models && docker compose -f docker-compose.vllm-a3b.yml down && docker compose -f docker-compose.vllm-gemma4.yml up -d && docker logs -f vllm-server-gemma4
```

Return to baseline Qwen3.5-A3B-FP8:

```bash
cd /home/haidij/Projects/poster-gen-qwen/models && docker compose -f docker-compose.vllm-qwen36-awq.yml down 2>/dev/null; docker compose -f docker-compose.vllm-gemma4.yml down 2>/dev/null; docker compose -f docker-compose.vllm-a3b.yml up -d
```

Health probe:

```bash
curl -s http://localhost:8005/v1/models | jq .
```

## New ComfyUI container (DGX-Spark-ComfyUI) [2026-04-18]

New container `comfyui-spark` on port 8188 built from `~/DGX-Spark-ComfyUI/`. CUDA 13.1, PyTorch cu130, SageAttention compiled for sm_121, comfy_kitchen NVFP4 wheel.

Smoke test - single NVFP4 job, 512x512, 5 steps:

```bash
cd /home/haidij/Projects/poster-gen-qwen && source /home/haidij/Projects/.venv/bin/activate && python -m tools.comfy_bench --url http://127.0.0.1:8188 --weights nvfp4 --repeats 1 --width 512 --height 512 --steps 5
```

Residency test T2 - NVFP4, 3 repeats, varying prompts (reproduces the bug that hung the old container):

```bash
cd /home/haidij/Projects/poster-gen-qwen && source /home/haidij/Projects/.venv/bin/activate && python -m tools.comfy_bench --url http://127.0.0.1:8188 --weights nvfp4 --repeats 3 --vary-prompts
```

Container lifecycle:

```bash
cd /home/haidij/DGX-Spark-ComfyUI && docker compose up -d
cd /home/haidij/DGX-Spark-ComfyUI && docker compose down
docker logs -f comfyui-spark
```

## Phase-gated batch runner [2026-04-18]

Recommended for multi-brief runs on unified-memory GB10. Runs design+layout, image gen, and finish stages as three phases across all briefs so ComfyUI sampling never overlaps with vLLM inference. Measured 21% faster on a 6-image batch (412s → 325s).

```bash
cd /home/haidij/Projects/poster-gen-qwen && source /home/haidij/Projects/.venv/bin/activate && PIPELINE_PHASE_GATED=true python -m tools.batch_briefs test_posters/*.json --variants 2 --workers 3
```

Or export the flag once per shell session:

```bash
export PIPELINE_PHASE_GATED=true
python -m tools.batch_briefs test_posters/*.json --variants 2 --workers 3
```

Existing interleaved runner remains the default (flag off). See `docs/comfy-mem.md` for the full rationale.

## ComfyUI diagnostics [2026-04-17]

Image-gen stage now subscribes to ComfyUI's websocket and reports per-job:
queue-wait, execution time, step count, per-step ms, canvas. Printed on stdout.

To also dump every ComfyUI event to `<run_dir>/logs/comfyui_events_<id>.jsonl`:

```bash
COMFY_DEBUG_EVENTS=1 python -m tools.batch_briefs test_posters/*.json --variants 3
```

## Batch run briefs [2026-04-17]

Each run creates `runs/<YYYY-MM-DD_HHMM>/` containing `logs/`, `posters/`, `manifest.jsonl`, and `summary.md` (with per-stage timing rollup).

Run all test_posters, 3 variants each, 5 concurrent:

```bash
cd /home/haidij/Projects/poster-gen-qwen && source /home/haidij/Projects/.venv/bin/activate && python -m tools.batch_briefs test_posters/*.json --variants 3 --workers 5
```

Run a subset:

```bash
cd /home/haidij/Projects/poster-gen-qwen && source /home/haidij/Projects/.venv/bin/activate && python -m tools.batch_briefs test_posters/tokyo_ramen.json test_posters/orchid-bauhaus.json --variants 3 --workers 5
```

Named experiment dir:

```bash
cd /home/haidij/Projects/poster-gen-qwen && source /home/haidij/Projects/.venv/bin/activate && python -m tools.batch_briefs test_posters/*.json --variants 3 --workers 5 --run-dir runs/nvfp4_tuning
```

## Container logs [2026-04-17]

Tail vLLM (Qwen3.5-35B-A3B-FP8) live:

```bash
docker logs -f vllm-server-a3b
```

Last 100 lines only:

```bash
docker logs --tail 100 vllm-server-a3b
```

Tail ComfyUI blackwell docker (port 8189) live:

```bash
docker logs -f comfyui
```

Restart the blackwell container after .env changes:

```bash
cd ~/comfyui-blackwell-docker && docker compose up -d --force-recreate
```

Stop the blackwell container and free GPU memory:

```bash
cd ~/comfyui-blackwell-docker && docker compose down
```

Verify GPU is clear after stop:

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

## FLUX speed experiments [2026-04-17]

Restart ComfyUI with caching enabled (keeps Qwen 4B text encoder + UNet resident between gens). Kill current process first (Ctrl-C in its terminal), then:

```bash
cd ~/ComfyUI && source custom_nodes/.venv/bin/activate && python3 main.py --listen 127.0.0.1 --disable-mmap --use-sage-attention --supports-fp8-compute --gpu-only --port 8188
```

Symlink NVFP4 weights into ComfyUI:

```bash
ln -sf ~/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4b-nvfp4/snapshots/*/flux-2-klein-4b-nvfp4.safetensors ~/ComfyUI/models/unet/flux2-klein-4b-nvfp4.safetensors
```

Toggle NVFP4 for a run (BF16 default, flip to true to test NVFP4):

```bash
sed -i 's/^COMFY_USE_NVFP4=.*/COMFY_USE_NVFP4=true/' .env
```

Revert:

```bash
sed -i 's/^COMFY_USE_NVFP4=.*/COMFY_USE_NVFP4=false/' .env
```

Build and launch ComfyUI-Blackwell docker (port 8189, reuses host models):

```bash
cd ~/comfyui-blackwell-docker && docker compose build
```

```bash
cd ~/comfyui-blackwell-docker && docker compose up -d
```

Check logs:

```bash
cd ~/comfyui-blackwell-docker && docker compose logs -f
```

Stop:

```bash
cd ~/comfyui-blackwell-docker && docker compose down
```

Point poster pipeline at docker ComfyUI instead of host (when testing NVFP4 there):

```bash
sed -i 's|^COMFYUI_URL=.*|COMFYUI_URL=http://127.0.0.1:8189|' /home/haidij/Projects/poster-gen-qwen/.env
```

## Template selection smoke tests [2026-04-17]

Import + load check:

```bash
python3 -c "from generation.layout_visual_retrieval import VisualLayoutRetriever; r=VisualLayoutRetriever('data/layout_index.jsonl'); print(len(r), 'templates loaded')"
```

End-to-end select():

```bash
python3 -c "from generation.layout_visual_retrieval import VisualLayoutRetriever; r=VisualLayoutRetriever('data/layout_index.jsonl'); pj={'canvas':{'width':1028,'height':1387},'elements':[{'role':'headline','text':'A Wordy Headline','word_count':3,'chars_count':18,'lines':1},{'role':'body','text':'Body copy','word_count':30,'chars_count':200,'lines':5}]}; dd={'style_tags':['art_nouveau','warm_palette']}; out=r.select(pj,dd,k=4); print('picked',len(out)); [print(p['id'],'shared=',p['shared_tags'],'fit=',round(p['fit_score'],3),'pass=',p['_capacity_pass'],'map=',p['_slot_mapping']) for p in out]"
```

Calibrate bbox-fallback thresholds from the index:

```bash
python3 tools/calibrate_capacity_thresholds.py
```

Re-tag posters using the VLM + controlled vocabulary (test on 20 first):

```bash
cp data/layout_index.jsonl data/layout_index.jsonl.v1
python3 tools/retag_posters.py --limit 20 --out data/layout_index.jsonl.test
```

Full run in background (backs up, concurrency 30, resume-safe, tail log separately):

```bash
cp data/layout_index.jsonl data/layout_index.jsonl.v1 && nohup python3 tools/retag_posters.py --out data/layout_index.jsonl.new --resume --concurrency 30 > logs/retag.log 2>&1 &
```

Tail the log (Ctrl-C leaves the job running):

```bash
tail -f logs/retag.log
```

Swap when the log shows `DONE.` and spot-checks pass:

```bash
mv data/layout_index.jsonl.new data/layout_index.jsonl
```

Review novel tags proposed by the VLM:

```bash
tail -n 100 logs/freeform_tags.jsonl | python3 -m json.tool --json-lines
```

Aggregate tag counts across the retag output (in-vocab + novel separately):

```bash
python3 -c "import json; from collections import Counter; vocab={l.split('#',1)[0].strip() for l in open('data/style_tag_vocabulary.txt') if l.split('#',1)[0].strip()}; c=Counter(); nc=Counter(); [c.update(json.loads(l).get('style_tags',[])) for l in open('data/layout_index.jsonl.new')]; [nc.update([t for t in json.loads(l).get('style_tags',[]) if t not in vocab]) for l in open('data/layout_index.jsonl.new')]; print('IN-VOCAB:'); [print(f'  {n:4d}  {t}') for t,n in c.most_common() if t in vocab]; print('NOVEL:'); [print(f'  {n:4d}  {t}') for t,n in nc.most_common()]"
```

Test role-priority assignment with a classic event poster:

```bash
python3 -c "from generation.layout_visual_retrieval import VisualLayoutRetriever; r=VisualLayoutRetriever('data/layout_index.jsonl'); pj={'canvas':{'width':1000,'height':1500,'orientation':'portrait'},'elements':[{'order':0,'role':'headline','text':'Midnight Sessions','word_count':2,'chars_count':17,'lines':1},{'order':1,'role':'subheading','text':'An evening of chamber music','word_count':5,'chars_count':27,'lines':1},{'order':2,'role':'footer','text':'Saturday November 14 - Doors 7pm','word_count':6,'chars_count':32,'lines':1}]}; dd={'style_tags':['vintage','theatrical']}; out=r.select(pj,dd,k=4); print('picked',len(out)); [print(p['id'],'shared=',p['shared_tags'],'fit=',round(p['fit_score'],3),'pass=',p['_capacity_pass'],'map=',p['_slot_mapping']) for p in out]"
```

Trace full select() to see where the pool shrinks:

```bash
python3 -c "import logging; logging.basicConfig(level=logging.INFO); from generation.layout_visual_retrieval import VisualLayoutRetriever; r=VisualLayoutRetriever('data/layout_index.jsonl'); pj={'canvas':{'width':1028,'height':1387},'elements':[{'role':'headline','text':'A Wordy Headline','word_count':3,'chars_count':18,'lines':1},{'role':'body','text':'Body copy','word_count':30,'chars_count':200,'lines':5}]}; dd={'style_tags':['art_nouveau','warm_palette']}; out=r.select(pj,dd,k=4); print('picked',len(out)); [print(p['id'],'shared=',p['shared_tags'],'fit=',round(p['fit_score'],3),'pass=',p['_capacity_pass'],'map=',p['_slot_mapping']) for p in out]"
```

Diagnose cascade pool sizes for a headline+body target:

```bash
python3 -c "from generation.layout_visual_retrieval import VisualLayoutRetriever, _role_composition_matches, _assign_slots; from collections import Counter; r=VisualLayoutRetriever('data/layout_index.jsonl'); target_slots=[{'order':0,'role':'headline','word_count':3,'chars_count':18,'lines':1},{'order':1,'role':'body','word_count':30,'chars_count':200,'lines':5}]; target_roles=Counter(s['role'] for s in target_slots); n_target=2; pre=[t for t in r._entries if t.get('element_count',0)>=n_target and _role_composition_matches(target_roles, Counter(s.get('role','body') for s in t.get('slots',[])))]; print('pre-filter:',len(pre)); [print(f'  cf={cf} lb={lb}: {sum(1 for t in pre if _assign_slots(target_slots, t, cf, lb) is not None)}') for cf,lb in [(1.00,0),(1.15,1),(1.30,2),(2.0,5),(5.0,10)]]"
```

Inspect the persistent logs:

```bash
tail -n 5 logs/template_selections.jsonl | python3 -m json.tool --json-lines
tail -n 5 logs/template_selection_exceptions.jsonl | python3 -m json.tool --json-lines
```

## Enable regional ComfyUI conditioning [2026-04-16]

Requires `LAYOUT_FIRST_ENABLED=true` as prerequisite.

```bash
grep -q LAYOUT_FIRST_ENABLED .env && sed -i 's/LAYOUT_FIRST_ENABLED=.*/LAYOUT_FIRST_ENABLED=true/' .env || echo 'LAYOUT_FIRST_ENABLED=true' >> .env
grep -q COMFY_WORKFLOW_REGIONAL .env && sed -i 's/COMFY_WORKFLOW_REGIONAL=.*/COMFY_WORKFLOW_REGIONAL=true/' .env || echo 'COMFY_WORKFLOW_REGIONAL=true' >> .env
```

Disable:

```bash
sed -i 's/COMFY_WORKFLOW_REGIONAL=.*/COMFY_WORKFLOW_REGIONAL=false/' .env
```

When on, a text-zone mask is built per variant (grey where text lands, black elsewhere), uploaded to ComfyUI, and the regional workflow (`Flux2-Klein-4B-Regional.json`) applies a "calm background" sub-prompt to the masked region.

## Enable layout-first + text-zone directive [2026-04-16]

Edit `.env`:

```bash
echo 'LAYOUT_FIRST_ENABLED=true' >> .env
```

Default is false (keeps the existing parallel layout/image path untouched). When on, layout picks first, then a directive like "The upper third of the canvas should be visually calm..." is appended to the FLUX prompt.

## Start/stop vLLM servers via docker compose [2026-04-16]

Primary (A3B MoE on port 8005):

```bash
docker compose -f models/docker compose.vllm-a3b.yml up -d
```

```bash
docker compose -f models/docker compose.vllm-a3b.yml down
```

Legacy (27B + LoRA on port 8004):

```bash
docker compose -f models/docker compose.vllm.yml up -d
```

```bash
docker compose -f models/docker compose.vllm.yml down
```

Admin UI "Start all" now calls these via the API. Both servers can run simultaneously; watch GPU memory.

## SVG export from sidecar JSON [2026-04-15]

```bash
python tools/render_svg.py posters/<poster_id>_v0.json
```

Embed bg image inline (self-contained SVG):

```bash
python tools/render_svg.py posters/<poster_id>_v0.json --embed-bg
```

## vLLM - Qwen3.5-9B with LoRAs [2026-04-12]

```bash
docker rm -f vllm-server && docker compose -f models/docker compose.vllm.yml up
```

Or standalone:

```bash
docker rm -f vllm-server && docker run --name vllm-server --gpus all --privileged --net host --shm-size 4g -v /home/haidij/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B:/models/Qwen3.5-9B:ro -v /home/haidij/.unsloth/studio/exports/Qwen_Qwen3.5-9B_1774632898/checkpoint-750:/models/lora_image_prompt:ro -v /home/haidij/.unsloth/studio/exports/Qwen_Qwen3.5-9B_1774683408/checkpoint-390:/models/lora_layout:ro -e MODEL_PATH=/models/Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a -e MAX_MODEL_LEN=32768 -e GPU_MEMORY_UTIL=0.4 -e PORT=8004 -e ATTENTION_BACKEND=FLASHINFER -e TOOL_CALL_PARSER=qwen3_coder -e REASONING_PARSER=qwen3 -e OMP_NUM_THREADS=20 vllm-qwen3.5-gb10-patched --load-format fastsafetensors --enable-prefix-caching --enable-lora --lora-modules image-prompt=/models/lora_image_prompt layout=/models/lora_layout --max-num-batched-tokens 8192 --kv-cache-dtype fp8_e4m3
```

## Test Qwen3.5-9B base + LoRAs [2026-04-12]

```bash
curl -s http://localhost:8004/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"/models/Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":10}' | jq .choices[0].message.content
```

```bash
curl -s http://localhost:8004/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"image-prompt","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":10}' | jq .choices[0].message.content
```

```bash
curl -s http://localhost:8004/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"layout","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":10}' | jq .choices[0].message.content
```

---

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

## vLLM - test lora_test_ffn (clean FFN adapter, 20 steps) [2026-04-10]

```bash
docker rm -f vllm-server && docker run --name vllm-server --gpus all --privileged --net host --shm-size 4g -v /home/haidij/.cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B-FP8:/models/Qwen3.5-35B-A3B-FP8:ro -v /home/haidij/qwen-train/outputs/lora_test_ffn/checkpoint-20:/models/lora_test_ffn:ro -e MODEL_PATH=/models/Qwen3.5-35B-A3B-FP8/snapshots/0b2752837483aa34b3db6e83e151b150c0e00e49 -e MAX_MODEL_LEN=32768 -e GPU_MEMORY_UTIL=0.4 -e PORT=8004 -e ATTENTION_BACKEND=FLASHINFER -e TOOL_CALL_PARSER=qwen3_coder -e REASONING_PARSER=qwen3 -e OMP_NUM_THREADS=20 vllm-qwen3.5-gb10-patched --load-format fastsafetensors --enable-prefix-caching --enable-lora --lora-modules test-ffn=/models/lora_test_ffn --max-num-batched-tokens 8192 --kv-cache-dtype fp8_e4m3
```

## vLLM - serve both lora1_design and lora2_layout [2026-04-10]

```bash
docker rm -f vllm-server && docker run --name vllm-server --gpus all --privileged --net host --shm-size 4g -v /home/haidij/.cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B-FP8:/models/Qwen3.5-35B-A3B-FP8:ro -v /home/haidij/qwen-train/outputs/lora1_design/lora_adapter:/models/lora1_design:ro -v /home/haidij/qwen-train/outputs/lora2_layout/lora_adapter:/models/lora2_layout:ro -e MODEL_PATH=/models/Qwen3.5-35B-A3B-FP8/snapshots/0b2752837483aa34b3db6e83e151b150c0e00e49 -e MAX_MODEL_LEN=32768 -e GPU_MEMORY_UTIL=0.4 -e PORT=8004 -e ATTENTION_BACKEND=FLASHINFER -e TOOL_CALL_PARSER=qwen3_coder -e REASONING_PARSER=qwen3 -e OMP_NUM_THREADS=20 vllm-qwen3.5-gb10-patched --load-format fastsafetensors --enable-prefix-caching --enable-lora --lora-modules image-prompt=/models/lora1_design layout=/models/lora2_layout --max-num-batched-tokens 8192 --kv-cache-dtype fp8_e4m3
```

Then test with compare_lora.py (edit LORA_MODEL to "image-prompt" first), or quick curl:

```bash
curl -s http://localhost:8004/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"image-prompt","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":10}' | jq .choices[0].message.content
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

## Per-style fan-out + UI event-loop fix [2026-04-23]

After these changes the UI must be restarted to pick up the new route signatures.

Restart UI:

```bash
pkill -f 'uvicorn main:app' ; cd /home/haidij/Projects/poster-gen-qwen/ui && uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Test the fan-out helper directly (no containers needed):

```bash
python3 -c "from generation.style_fanout import expand_brief_styles; b={'poster_id':'demo','style':{'poster_style':[['Art Deco','Horror'],['Letterpress']],'style_mode':'per_style'},'canvas':{},'elements':[]}; [print(x['poster_id'], x['style']['poster_style']) for x in expand_brief_styles(b)]"
```

CLI batch with a per-style brief (expanded to run_dir/expanded_briefs/):

```bash
cd /home/haidij/Projects/poster-gen-qwen && PIPELINE_PHASE_GATED=true python3 -m tools.batch_briefs path/to/brief_with_per_style.json --variants 2 --workers 3
```
