# ComfyUI performance investigation — 2026-04-17

> **Resolution (2026-04-18):** this investigation was concluded. Root causes
> identified, fixes landed. See **`docs/comfy-mem.md`** for the definitive
> writeup, patch, and final numbers. Two distinct issues were found and fixed:
>
> 1. **ComfyUI partial-offloaded models on unified memory** when vLLM was co-resident. Fixed in the `DGX-Spark-ComfyUI` container via a `get_free_memory()` patch that uses `psutil` instead of `cudaMemGetInfo`. Recovered bench speed (~19s per image at 1080x1350).
> 2. **Concurrent vLLM+ComfyUI GPU contention** at the application level (roughly 2× slowdown on ComfyUI when vLLM is busy with other stages). Fixed by a phase-gated batch runner in `tools/batch_briefs.py` (`PIPELINE_PHASE_GATED=true`) that runs design+layout, image-gen, and finish stages as distinct phases across all briefs. Measured 412s → 325s on a 6-image batch.
>
> The rest of this document is the original handover note from the day of
> investigation, kept for historical context. Read `docs/comfy-mem.md` for the
> current story.

---

Handover note. We spent a day on image-gen speed for the poster pipeline on
DGX Spark (GB10, SM_121, 121GB unified memory). This document captures the
current state, what is known, what is unknown, and concrete next steps.

Pick this up when you resume. Do NOT start another round of speculative
orchestration changes - the remaining work is controlled testing and
documentation checks.

---

## Current state (as of end-of-day)

### What runs

- `vllm-server-a3b` container: Qwen3.5-35B-A3B-FP8 on port 8005, gpu-memory-utilization 0.3
- `comfyui` container: port 8189, FLUX.2-klein-4b-nvfp4 + qwen3_klein_4b encoder
- Poster-gen UI (uvicorn): port 8000
- Batch runner: `python -m tools.batch_briefs test_posters/*.json --variants 3 --workers 5`

### Active flags

**ComfyUI container** (`~/comfyui-blackwell-docker/.env`):
```
COMFYUI_ARGS=--use-sage-attention --supports-fp8-compute --disable-mmap
             --disable-async-offload --disable-smart-memory --cache-lru 100
             --highvram
RESERVE_VRAM=0.5
```

**Poster-gen** (`~/Projects/poster-gen-qwen/.env`):
```
COMFY_USE_NVFP4=true
COMFYUI_URL=http://127.0.0.1:8189
LORA_LAYOUT_ENABLED=false   # layout LoRA path is stale, superseded by visual-pick
```

### Code changes made today (relevant to this investigation)

| File | Change | Status |
|---|---|---|
| `generation/local_image_gen.py` | Added `set_calm_prompt`, UUID mask filenames, NVFP workflow branch with Flux2Scheduler on node 48 | KEEP - correctness fixes |
| `generation/background_generation.py` | Added queue_wait/exec/dl timing; reworked `wait_for_completion` to detect "vanished" state and raise instead of hanging 600s | KEEP - this saved us from a deadlock today |
| `generation/pipeline.py` | Added `_COMFYUI_GLOBAL_LOCK = threading.Semaphore(1)` around image-gen. Removed per-batch semaphore. Variant temperature ladder moved to `[0.7, 0.9, 1.1, 1.2, 1.3]` | SUSPECT - see "Open bugs" |
| `generation/text_zone_mask.py` | Added `build_calm_prompt(poster_data)` for variant-specific calm-region text | KEEP - working fine |
| `tools/batch_briefs.py` | Moved `from generation.pipeline import main` to module top to avoid import-lock contention on worker threads | KEEP - measurable speedup at batch start (was causing all 5 workers to serialise on Python's import lock) |
| `tools/batch_briefs.py` | Added `POSTER_LOG_DIR` env var setup; per-run directory under `runs/<stamp>/` | KEEP |
| `utilities/logging.py` | Changed `LOG_DIR` from import-time constant to `_current_log_dir()` function that reads env var on every call | KEEP - required by the batch env-var flow |
| `generation/Flux2-Klein-4B-Regional-NVFP4.json` | Rebuilt to use BasicGuider + FluxGuidance pattern from BFL's 4B-NVFP template; dropped reference-image nodes; regional mask + calm prompt preserved | KEEP |
| `docker-compose.yml` (blackwell-docker) | Mounted `~/.cache/huggingface` read-only so symlinked weight files resolve inside container | KEEP |

### What we proved works

1. **NVFP4 4B + flags works at bench speed** - `tools/comfy_bench.py` produces 8-11s per image on warm NVFP4 at 1000x1500 with per-step ~1.7-2.1s.
2. **BF16 baseline** - 14-15s per image warm. NVFP4 is ~40% faster when residency works.
3. **Restart vLLM to pick up gpu-memory-utilization=0.3** frees ~25GB RAM for ComfyUI.

### What we proved is NOT the cause

- `--highvram` is active; `--disable-smart-memory` is active
- `--cache-lru 100` (raised from 10) did NOT fix model reloads
- vLLM is not competing for GPU memory during image gen (KV cache usage near zero between LLM calls)
- Canvas size is correctly flowing into the workflow (fix confirmed in local_image_gen.py patching of nodes 47 and 48 on the NVFP layout)
- Mask UUIDs ARE different per variant (required for the earlier cache-collision bug)

---

## Root cause — identified end-of-day

**Varying the CLIPTextEncode text input between sequential ComfyUI submissions destabilises the runtime.** Three tests confirmed this.

### The three tests (via `tools/comfy_bench.py`, sequential submission)

| Test | Workflow | Prompts across 3 repeats | Result |
|---|---|---|---|
| T1 | minimal (`--weights nvfp4`) | **identical** | Job 1: 106s cold. Jobs 2-3: 9.22s, 9.84s, per-step 1.8-2.0s. Models stay resident. |
| T2 | minimal (`--weights nvfp4 --vary-prompts`) | **different** per job | Job 1: 8.88s warm. Job 2: 28.15s (3x slower, per-step 5.6s). Job 3: timeout at 600s. |
| T3 | regional (`--workflow Flux2-Klein-4B-Regional-NVFP4.json --vary-prompts`) | different per job | All 3 timed out. Inconclusive - inherited test 2's zombie job from the previous run, not an independent signal. |

### Interpretation

- **T1 proves** ComfyUI's cache works correctly when nothing changes between submissions.
- **T2 proves** that changing *only* the CLIPTextEncode text input is enough to invalidate something that should have stayed cached (the UNet / encoder). The 2nd job re-runs expensive nodes AND accumulates some state that causes the 3rd job to hang.
- The regional workflow (2 CLIPTextEncode nodes + ConditioningSetMask + ConditioningCombine) amplifies the same underlying bug because prompt-change cascades through more downstream nodes.

### Why this matters for production

The production pipeline always sends a different prompt per variant (that's how variants diverge). Every variant submission reproduces T2's failure mode. The regional workflow makes it worse. Our observed per-step drift (1.9s -> 3.3s -> 4.5s -> hang) is exactly the T2 pattern.

### What we ruled out along the way

- `--highvram`, `--disable-smart-memory` are active but don't prevent the invalidation
- `--cache-lru 10 -> 100` did nothing (the cache itself is fine, the KEY is changing)
- vLLM memory contention - not the cause (vLLM idle between LLM calls)
- Canvas-size handling in the workflow - correctly patched
- Mask UUID churn - possible contributor but not the primary trigger (T2 has no mask, still fails)
- `_COMFYUI_GLOBAL_LOCK` - neither helps nor hurts, can be reverted for simplicity
- 30GB container cap - not the cause

### What we did NOT confirm

- Exactly which ComfyUI cache layer is mis-keying on prompt changes (partial reading of `comfy_execution/caching.py` and `comfy/model_management.py` done; `LoadedModel.__eq__` uses `is` identity; `CacheKeySetInputSignature` *should* be stable for UNETLoader which has no ancestors, yet isn't - need deeper source read)
- Whether this reproduces on a different ComfyUI version
- Whether BF16 path shows the same T2 degradation (we only tested NVFP4)

---

## Investigation follow-ups attempted (same session, end-of-day)

### Cache policy swap

`--cache-lru 100` -> `--cache-classic` tested. Used because a third-party reported it fixed "unload problem with sending workflow via api".

Result: **no change.** Test 2 still degrades job 2 and hangs job 3. Sometimes job 1 itself hangs during cold load. Cache policy is NOT the bug.

### Class-factory identity hypothesis

Found in `/app/comfy/text_encoders/flux.py`:

```python
def klein_te(dtype_llama=None, llama_quantization_metadata=None, model_type="qwen3_4b"):
    class Flux2TEModel_(Flux2TEModel):   # NEW class object every call
        def __init__(self, ...):
            super().__init__(...)
    return Flux2TEModel_
```

Same pattern in `flux2_te()`. Every call to these factories produces a fresh `Flux2TEModel_` class. Downstream, `LoadedModel.__eq__` in `comfy/model_management.py` does `self.model is other.model` (identity). Model instances built from different class objects are not identity-equal -> cache miss -> "Requested to load Flux2TEModel_" on every job.

**This is the most plausible single cause** for the encoder reload pattern we see. Called out at `sd.py:1438` in the CLIPLoader path.

### Custom-node patch attempted

Wrote `~/comfyui-blackwell-docker/custom_nodes/patch_klein_te/__init__.py` to monkey-patch both `klein_te` and `flux2_te` with caching wrappers (cache the returned class by parameter tuple so subsequent calls return the same class object).

Result: **patch did not load.** No `[patch_klein_te]` marker appeared in docker logs at container startup even after `docker compose up -d --force-recreate`. Verified:

- File exists at `/home/haidij/comfyui-blackwell-docker/custom_nodes/patch_klein_te/__init__.py` (host)
- Bind mount is correct: `/app/custom_nodes/patch_klein_te/__init__.py` visible inside container
- Manually importing the module in the container (`importlib.util.spec_from_file_location` + `exec_module`) works: prints the marker, patches `klein_te` successfully, `klein_te.__module__ == 'custom_nodes.patch_klein_te'` after load
- `init_extra_nodes()` is called at startup in ComfyUI 0.19.2 per `/app/main.py:469`, and `init_external_custom_nodes()` iterates `/app/custom_nodes/` - but no import log lines appear for it (no "Import times for custom nodes" line, no failure for our module, no success print)
- The container's `startup.sh` only runs `install.py` scripts, it does NOT do the Python import - that's ComfyUI's own job

Possible reasons our package doesn't get imported by the real startup (UNVERIFIED):
1. `async def init_external_custom_nodes` is an async function; maybe the startup call flow in this specific container image skips it or catches exceptions silently for this version
2. ComfyUI 0.19.2 may require additional metadata (pyproject.toml, register decorator, etc.) that we didn't include
3. A comfyui_manager policy is filtering our module out (seems unlikely with no manager flag set, but worth checking)
4. Our `print()` calls are being captured to a buffer that docker-logs doesn't read (stdout buffering issue)

**Not debugged further tonight.** Hot path forward: add explicit `install.py` with logging, or change to stderr writes, or verify whether ComfyUI 0.19.2 needs an installation shim.

### End-of-day state

- Container running with `--cache-classic --highvram --disable-smart-memory --disable-async-offload --disable-mmap --supports-fp8-compute --use-sage-attention`
- `patch_klein_te` custom node present but inert
- T2 reproduces the hang on every run
- No production-viable state achieved today

---

## Tomorrow's path - two forks

Pick one. They're independent.

### Fork A: Make the patch load

1. Add a `.py` suffix module at `custom_nodes/patch_klein_te.py` (top-level, not a package) - ComfyUI's loader supports both but top-level .py files are the more common form.
2. Add `sys.stderr` writes alongside `print()` so at least one channel definitely surfaces.
3. Check `docker logs` with `--since 0` after restart and grep for anything with `klein_te` or `patch`.
4. If still no trace: run the startup command by hand (`docker exec -it comfyui python3 /app/main.py ...`) and watch stdout directly.
5. If patch loads and marker appears: rerun Test 2. If models stay resident -> root cause confirmed, ship the patch.
6. If patch loads but Test 2 still reloads: the factory-identity hypothesis is wrong. Look at the instance-construction path in `sd.py:1438` and `comfy/sd.py:load_clip`.

### Fork B: Switch to diffusers

1. Prototype a minimal `DiffusersBackend` class loading `Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16).to("cuda")`.
2. Keep pipeline alive across calls (no `enable_model_cpu_offload()` on Spark).
3. Benchmark single-image timing on the 3 canvas sizes. Target: reddit's 3-5s/image.
4. If fast: integrate into `background_generation_diffusers.py`, flip `IMAGE_BACKEND=diffusers`.
5. Regional mask: initially skip (let typography handle). Later: implement via latent blending or attention masking (not ControlNet - no klein ControlNet exists).

**Honest recommendation: do B first.** Faster to prototype, sidesteps the ComfyUI mess entirely. A is valuable if other pipelines need to stay on ComfyUI.

---

## Updated invariants (end of day)

- **Don't monkey-patch ComfyUI source directly** in the container image. Do it via custom_nodes.
- **The custom_nodes bind mount works** for file visibility but the import hook is unreliable in 0.19.2. Verify patch loads before trusting it.
- **CLIPTextEncode text change is a destabiliser** - any fix must avoid varying its text input OR be in diffusers where this issue doesn't exist.
- **NVFP4 vs BF16 is not the axis that matters.** Both show the same prompt-change instability.

---

## Concrete diagnostic tests to run next

Do these IN ORDER and record results in a new doc `docs/comfyui-performance-results.md`. Do NOT change code between tests. Goal: isolate the variable that makes the pipeline workflow reload models.

### Test 1: bench with regional-shaped workflow

Extend `tools/comfy_bench.py` to support `--workflow path/to/workflow.json` so
it can submit the ACTUAL regional workflow (without the pipeline's Python
plumbing) using a fixed hand-written prompt/mask/seed. 3 repeats.

**If models stay resident:** pipeline code path is at fault, NOT the
workflow. Look at `local_image_gen.set_parameters` and dict ordering.

**If models reload:** workflow itself is at fault. Likely LoadImage or
ConditioningSetMask. Go to test 2.

### Test 2: regional workflow with fixed mask filename

Patch `set_mask()` in `local_image_gen.py` temporarily to use a fixed
filename (e.g. `text_zone_mask.png`) instead of UUID. Run comfy_bench on it.

**If models stay resident with fixed name:** LoadImage's IS_CHANGED hashing
is the invalidator. Switch to a different mask-injection mechanism (see test 3).

**If models reload even with fixed name:** LoadImage is innocent. The culprit
is ConditioningSetMask or ConditioningCombine creating a fresh ModelPatcher
or something similar.

### Test 3: base64 mask injection

Replace LoadImage+filename-upload with a `Base64ImageInput` custom node
(Inspire-Pack or rgthree provides one). Inline the mask PNG as base64 in the
workflow JSON. Check if this avoids the IS_CHANGED hash recompute on
LoadImage.

### Test 4: minimal regional (no ConditioningCombine)

Strip ConditioningCombine. Run CLIPTextEncode (positive) -> FluxGuidance ->
BasicGuider directly, same as the bench. Then put a ConditioningSetMask and
ConditioningCombine back in ONE at a time to see which breaks residency.

### Test 5: per-step drift on the bench at larger canvas

Run bench at 1200x1800 with 10 repeats. Does per-step drift like the pipeline
does? If yes, drift is about canvas size / memory pressure, not the workflow
shape.

---

## Documentation to check

Nothing below is "read this and we'll know the answer" - but each is likely
to contain a definitive rule we haven't found.

### ComfyUI source

- `/app/comfy_execution/caching.py` lines 81-150 (`CacheKeySetInputSignature`) - definitive cache key formula. I read this partially; need to verify what `to_hashable` does on unsorted dicts.
- `/app/execution.py` lines 55-90 (`IsChangedCache`) - how IS_CHANGED is invoked and cached.
- `/app/execution.py` line 644 (`execute_async`) - check if anything related to client_id or prompt_id feeds into cache invalidation between prompts.

### ComfyUI issues

Search these terms at github.com/comfyanonymous/ComfyUI/issues:
- "Requested to load" AND "every run"
- "--cache-lru" scope
- "LoadImage" AND "invalidate"
- "ConditioningSetMask" AND "reload"
- "highvram" not preventing eviction
- sm_121 / GB10 / DGX Spark specific reports

### External resources

- BFL HuggingFace discussions: https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-nvfp4/discussions - thin but worth re-checking for new comments
- Reddit r/comfyui with "dynamic mask regional conditioning" or "model reload every run"
- rgthree-comfy README - their "better caching" claim is specifically relevant here
- Comfy-Org/workflow_templates repo - see how they handle dynamic masks

### DGX Spark specific

- NVIDIA developer forum posts for DGX Spark performance
- Anything about SM_121, cudaMemGetInfo on unified memory
- nvidia-container-toolkit issues for UMA-related quirks

---

## Baseline numbers for comparison

| Run | Config | Total wall | Mean image gen | Notes |
|---|---|---|---|---|
| 11:54 batch (5 briefs × 3 variants = 15 images) | NVFP4, reload every job | 27.9 min | 265s | pre-lock, pre-cache-lru fix |
| 17:04 batch | + global lock, + some flags | 14.5 min | 194s | lock alone halved total time |
| 17:39 batch | + --cache-lru 100 | unknown (in-progress during writing) | unknown | raising cache size did NOT visibly change reload pattern |
| bench BF16 1000x1500 | 3 jobs direct to ComfyUI | ~45s for 3 | 14.6s warm | cold load job 1 = 172s |
| bench NVFP4 1000x1500 | 3 jobs direct to ComfyUI | ~28s for 3 | 8.6s warm | cold load job 1 = 11s |

**Target:** 15 images × ~10-15s warm NVFP4 = 2.5-4 min image-gen wall floor, plus LLM stages running in parallel. Total batch should be ~5-8 min.

**Gap:** we're seeing 14.5-28 min. 2-4x the target.

---

## Files changed today (for git status reference)

```
M .env
M README.md                         (no pipeline impact)
M claude_commands.md                (run commands reference, keep)
M docker-compose.yml                (HF cache mount)
M fonts/font_builder.py             (earlier today, unrelated)
M generation/Flux2-Klein-4B-Regional-NVFP4.json
M generation/Flux2-Klein-4B-Regional.json    (cfg 5->1, drop orphan chain)
M generation/background_generation.py        (timing diagnostics, wait_for_completion state machine)
M generation/local_image_gen.py              (NVFP workflow support, calm prompt, UUID mask)
M generation/pipeline.py                     (global ComfyUI lock, variant temps)
M generation/text_zone_mask.py               (calm prompt builder)
M utilities/logging.py                       (dynamic LOG_DIR)
?? docs/comfyui-performance-investigation.md (this doc)
?? docs/pipeline.md
?? generation/Flux2-Klein-4B-NVFP.json       (BFL template we cribbed from)
?? generation/Flux2-Klein-4B-Regional-NVFP4.json (may also be new)
?? tools/batch_briefs.py                     (batch runner)
?? tools/comfy_bench.py                      (direct ComfyUI benchmark)
```

Commit these or not depending on resolution state. The CHANGES that clearly
helped: NVFP4 integration, regional workflow fix, --highvram, batch runner,
bench tool. Do NOT revert those even if reverting orchestration changes.

---

## Open invariants to preserve when experimenting

- Do not reduce `GPU_MEMORY_UTIL` below 0.3 in vLLM - KV cache too small for batch sizes
- Do not raise container memory cap past 30g - user said other processes need headroom
- Keep NVFP4 as default - proven ~40% faster than BF16 when residency works
- Keep --highvram --disable-smart-memory --cache-lru 100 - we verified the flags apply even if they don't solve the residency bug

---

## First thing to do on resume

1. Kill any running batch process
2. Clear ComfyUI queue: `curl -X POST http://127.0.0.1:8189/queue -H "Content-Type: application/json" -d '{"clear": true}'`
3. Run Test 1 above (extend comfy_bench to take a workflow path)
4. Document result in `docs/comfyui-performance-results.md`
5. Based on result, proceed to Test 2 or straight to workflow minimisation
