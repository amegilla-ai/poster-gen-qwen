# ComfyUI model-offload bug on DGX Spark (GB10 unified memory) with a co-resident CUDA process

Report and fix, 2026-04-18. Target: upstream `DGX-Spark-ComfyUI` repo.

## Environment

- NVIDIA DGX Spark (Grace-Blackwell GB10, sm_121)
- 128 GB unified memory (LPDDR5X, one physical pool shared by CPU and GPU)
- `DGX-Spark-ComfyUI` container as published (this repo)
- Flags exactly as shipped:
  `--normalvram --disable-dynamic-vram --reserve-vram 1 --disable-pinned-memory --use-sage-attention --force-fp16 --bf16-unet --bf16-vae --bf16-text-enc --dont-upcast-attention --disable-mmap`
- Workload: FLUX.2 Klein 4B-NVFP4 + qwen3_klein_4b text encoder (~10 GB of model weights total)
- Co-tenant on the GPU: vLLM serving Qwen3.5-35B-A3B-FP8 with `--gpu-memory-utilization 0.3` (~34 GB resident)

## Symptom

With ComfyUI alone, sequential jobs at 1080x1350, 5 steps, regional Flux2 workflow, varying prompts across 3-6 jobs: models stay resident, ~19-25s per image, log reports `loaded completely; ... full load: True`.

With vLLM co-resident, every ComfyUI job shows the text encoder **partially offloaded**, sampling time roughly doubles, and "Unloaded partially" messages appear between jobs:

```
Requested to load Flux2TEModel_
loaded partially; 4072 MB usable, 4072 MB loaded, 3600 MB offloaded, 237 MB buffer reserved
```

Per-image time grows from ~20s clean to 100-330s as pressure accumulates.

## Root cause

`comfy/model_management.py::get_free_memory()` uses `torch.cuda.mem_get_info()` (wrapping `cudaMemGetInfo`) to decide whether to keep a model resident on "GPU" vs offload it.

On unified-memory systems, `cudaMemGetInfo` reports only the memory **not currently allocated by any CUDA process** on the same device. When vLLM has 34 GB bound, `cudaMemGetInfo` returns roughly 6 GB free - even though the host's unified memory pool still has 40+ GB of real headroom.

ComfyUI then concludes the text encoder (~7.7 GB) can't fit, offloads part of it to "CPU" (which on unified memory is the same physical RAM it just decided it couldn't keep on GPU), and every forward pass pays the partial-offload penalty.

Confirmed directly via `/system_stats`:

```
vram_free:  6.2 GB   <- what CUDA reports
ram_free:  46.3 GB   <- what the host actually has free
```

## Fix

Replace the CUDA memory query with `psutil.virtual_memory().available` in the CUDA branch of `get_free_memory()`. On GB10 these are semantically the same pool; psutil's view correctly accounts for system reality including other processes' allocations.

Patch:

```python
# comfy/model_management.py, get_free_memory(), CUDA branch
- mem_free_cuda, _ = torch.cuda.mem_get_info(dev)
+ import psutil as _psutil; mem_free_cuda = _psutil.virtual_memory().available
```

A reproducible version of this patch is committed in this repo at `tools/patch_comfy_container.sh`. It applies the change to a running container idempotently so you can reapply it after rebuilding without needing the container repo. Run against a container that doesn't yet have the fix:

```bash
tools/patch_comfy_container.sh comfyui-spark
docker restart comfyui-spark
```

The canonical fix is still in the container Dockerfile (`~/DGX-Spark-ComfyUI/Dockerfile`) so that fresh builds pick it up. The script above is the safety net for cases where someone is running an upstream build without the patch.

Applied as a Dockerfile RUN step in the same style as the existing `copy=False` patch:

```dockerfile
RUN python - <<'PY'
from pathlib import Path
path = Path("/opt/ComfyUI/comfy/model_management.py")
text = path.read_text()
old = "mem_free_cuda, _ = torch.cuda.mem_get_info(dev)"
new = "import psutil as _psutil; mem_free_cuda = _psutil.virtual_memory().available"
if old not in text:
    raise SystemExit("Expected pattern not found in comfy/model_management.py")
path.write_text(text.replace(old, new, 1))
PY
```

## Results

1080x1350, 5 steps, Flux2 regional NVFP4, varying prompts, vLLM co-resident at 0.3:

| Job | Before patch | After patch |
|---|---|---|
| 1 | 110s | 18s |
| 2 | 116s | 20s |
| 3 | 63s | 19s |

Text encoder now reports `loaded completely; 7672 MB loaded, full load: True` on every job. No "Unloaded partially" churn. Per-step time steady at 3.8-4.0s (was oscillating between 2 and 5s depending on how much of the encoder was offloaded).

`/system_stats` after patch:

```
vram_free: 60.7 GB   <- now matches host reality
ram_free:  60.7 GB
```

## Notes for the maintainer

- This only affects unified-memory systems with another large CUDA process co-resident. Discrete-VRAM Blackwell and single-tenant unified-memory runs will not notice (the old and new numbers agree when nothing else holds CUDA memory).
- Safe to apply on GB10 in practice - psutil's "available" matches the correct pool on unified memory and tracked usable capacity well in our testing. It is *not* a strict upper bound: Linux reports page cache as "available" (reclaimable but not instantly free), psutil does not see cgroup limits, and co-tenants that scale after ComfyUI's decision can invalidate it. Pair with a sensible `mem_limit` and `--reserve-vram` as a backstop.
- On discrete GPUs the naive patch would be wrong (reports host RAM instead of VRAM). If merging upstream, gate on unified-memory detection (Grace-Blackwell detect path, or a `--unified-memory` flag).

### A more robust estimator

Rather than the simple psutil swap, an upstream patch could combine multiple signals:

```python
# On unified memory:
try:
    with open('/sys/fs/cgroup/memory.max') as f:
        cg_max_raw = f.read().strip()
    cg_max = None if cg_max_raw == 'max' else int(cg_max_raw)
    with open('/sys/fs/cgroup/memory.current') as f:
        cg_current = int(f.read().strip())
    cg_free = (cg_max - cg_current) if cg_max is not None else None
except Exception:
    cg_free = None

host_free = psutil.virtual_memory().available
candidates = [c for c in (cg_free, host_free) if c is not None]
safety = 1 * 1024**3  # 1 GB margin for page-cache reclaim lag
mem_free_cuda = max(0, min(candidates) - safety)
```

This:
- Respects container `mem_limit` via cgroup v2 (the simple psutil swap ignores container caps).
- Keeps the psutil signal as a fallback for the non-containerised case.
- Builds in a small safety margin for reclaim lag.
- Degrades gracefully to psutil on systems where cgroup parsing fails.

The minimal psutil-only patch in the Results section is sufficient when run inside a mem-limited container tuned for the workload; the above is a better default for merging upstream.

## Remaining co-residency cost (application-side, not ComfyUI)

After the patch, models stay resident and the bench is clean. A second slowdown surfaced that is **not** about ComfyUI's memory decisions but about GPU-level contention between concurrent ComfyUI sampling and active vLLM inference.

Bench (ComfyUI alone, no vLLM work): **17-19s per image, 10 jobs flat, no drift.**

Pipeline batch (application interleaves ComfyUI image gen with vLLM VLM/typography stages for concurrent variants):

| Job | Canvas | Prompt exec |
|---|---|---|
| 1 | 1080x1350 | 19s (vLLM still idle) |
| 2-6 | 1080x1350 | **37-42s each** (vLLM busy serving stages for other variants) |

First job matches bench. Subsequent jobs slow by ~2x because vLLM is running concurrently on the shared GB10 SMs. Memory is not the issue - the patched `/system_stats` shows plenty of free, and there are no eviction messages. This appears to be compute/bandwidth contention on the same physical GPU.

**Resolution at the application level**: we fixed this in the poster-gen pipeline by reorganising the batch into three phases:

1. All briefs' design + visual-pick layout (vLLM concurrent, ComfyUI idle)
2. All briefs' image generation (ComfyUI sequential, vLLM idle)
3. All briefs' VLM + typography + render (vLLM concurrent, ComfyUI done)

Result on a 6-image batch: **412s → 325s (-21%)**, with every ComfyUI job back to bench speed (15-23s, mean 19s).

This is a good data point for any downstream pipeline that drives ComfyUI alongside another GPU-heavy process on unified memory: **interleaving costs ~2x on ComfyUI even after the memory fix**. A phase-gated orchestration recovers the lost time without requiring any change in ComfyUI itself.

Happy to share the benchmark scripts (sequential submit, varying prompts, latency-per-step tracking) if useful.
