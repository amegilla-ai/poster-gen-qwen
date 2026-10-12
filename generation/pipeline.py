"""Amegilla v2 Pipeline — single vLLM, LoRA routing, parallel stages, multi-variant"""
import json
import re
import time
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from utilities.llm_client import LLMClient
from utilities.config import (
    LLM_BASE_MODEL, LORA_IMAGE_PROMPT, LORA_LAYOUT, LORA_VLM,
    LORA_IMAGE_PROMPT_ENABLED, LORA_LAYOUT_ENABLED,
    COMFYUI_URL, PROMPTS_DIR, FONTS_DIR,
    DESIGN_TEMPERATURE, TYPOGRAPHY_TEMPERATURE, TYPOGRAPHY_MAX_TOKENS,
    PARALLEL_IMAGE_LAYOUT, ENABLE_VLM, LAYOUT_FIRST_ENABLED,
    COMFY_WORKFLOW_REGIONAL, COMFY_USE_NVFP4, COMFY_FLUX_SIZE,
    no_think_suffix,
)
from generation.poster_composition import PosterComposer
from generation.background_generation import make_background_generator
from rendering.render_cairopango import render_poster_cairo
from utilities.logging import start_log, log, summary_log

logger = logging.getLogger(__name__)

# Process-wide lock around ComfyUI submissions. ComfyUI executes one graph
# at a time, so any two image-gen calls (across briefs, across variants,
# across Pipeline instances) must serialize. LLM / VLM / typography are
# NOT locked - vLLM handles its own concurrency up to VLLM_MAX_NUM_SEQS.
# Must be module-level so all Pipeline instances in the same Python process
# share it; the per-batch Semaphore in generate_batch only covers one brief.
import threading as _threading
_COMFYUI_GLOBAL_LOCK = _threading.Semaphore(1)

# Each variant gets a progressively higher temperature so LoRA 1 explores different
# visual directions from the same input — no extra fields injected into the schema.
VARIANT_TEMPERATURES = [0.7, 0.9, 1.1, 1.2, 1.3]

# VLM is allowed to shift a bbox up to this fraction of the canvas (per side).
# Moves beyond this are rejected and the original template bbox is kept.
# Rationale: VLM may legitimately nudge a bbox off a face or decorative border
# (dramatic reasons), but should not redesign the layout.
VLM_MAX_BBOX_SHIFT = 150  # canvas units (of 1000)


def _merge_vlm_preserving_bboxes(vlm_elements, orig_bbox_by_order, logger_ctx=None):
    """Merge VLM output (color/effects) back onto layout elements while
    rejecting oversized bbox changes.

    Small moves (<= VLM_MAX_BBOX_SHIFT on any side) pass through unchanged.
    Large moves get reverted to the original template bbox. Reverts are logged
    via logger_ctx = (pipeline_id, variant_idx or None).
    """
    merged = []
    reverts = 0
    for el in vlm_elements:
        el = dict(el)
        orig_bb = orig_bbox_by_order.get(el.get("order"))
        vlm_bb = el.get("bbox")
        if orig_bb is not None and vlm_bb is not None:
            diffs = [abs(a - b) for a, b in zip(orig_bb, vlm_bb)]
            if max(diffs) > VLM_MAX_BBOX_SHIFT:
                el["bbox"] = orig_bb
                reverts += 1
        elif orig_bb is not None:
            el["bbox"] = orig_bb
        merged.append(el)
    if reverts and logger_ctx:
        pid, variant = logger_ctx
        try:
            log(pid, f"VLM: reverted {reverts} oversized bbox change(s) to template",
                variant=variant)
        except Exception:
            pass
    return merged

# Process-level cache — built once per worker, reused across all jobs
_FONT_LIBRARY_CACHE: dict | None = None
_FONT_INFO_CACHE: str | None = None


class Pipeline:
    def __init__(self, poster_input=None, prompts_dir=None, comfyui_url=None, on_stage=None,
                 design_model=None, layout_model=None):
        self.client = LLMClient()
        self.composer = PosterComposer()
        self.prompts_dir = Path(prompts_dir or PROMPTS_DIR)
        self.poster_input = poster_input or {}
        self.id = self.poster_input.get("poster_id", "unknown")
        self.comfyui_url = comfyui_url or COMFYUI_URL
        self.bg_generator = make_background_generator(comfyui_url=self.comfyui_url)
        self._prompt_cache = {}
        self._font_library = None
        self._font_info = None
        self._on_stage = on_stage  # callback(stage: str)
        self.design_model = design_model or (LORA_IMAGE_PROMPT if LORA_IMAGE_PROMPT_ENABLED else LLM_BASE_MODEL)
        self.layout_model = layout_model or (LORA_LAYOUT if LORA_LAYOUT_ENABLED else LLM_BASE_MODEL)

    def _stage(self, name: str):
        if self._on_stage:
            self._on_stage(name)

    # ── Lazy properties ──

    @property
    def font_library(self):
        global _FONT_LIBRARY_CACHE
        if _FONT_LIBRARY_CACHE is None:
            from fonts.font_builder import build_font_library
            _FONT_LIBRARY_CACHE = build_font_library(FONTS_DIR / "font_dir")
        return _FONT_LIBRARY_CACHE

    @property
    def font_info(self):
        global _FONT_INFO_CACHE
        if _FONT_INFO_CACHE is not None:
            return _FONT_INFO_CACHE
        # Check for persisted cache file first
        cache_file = FONTS_DIR / "font_info_cache.txt"
        if cache_file.exists():
            _FONT_INFO_CACHE = cache_file.read_text(encoding="utf-8")
            return _FONT_INFO_CACHE
        # Build from font library and persist
        cat_path = FONTS_DIR / "font_catalogue.json"
        meta = {}
        if cat_path.exists():
            for e in json.loads(cat_path.read_text()):
                meta[e["family"]] = e
        lines = []
        for fam in sorted(self.font_library.keys()):
            m = meta.get(fam)
            if not m:
                for cf, cd in meta.items():
                    if cf in fam or fam in cf:
                        m = cd
                        break
            if m:
                lines.append(f"- {fam}: {m.get('character','')} (best for: {', '.join(m.get('best_for',[]))})")
            else:
                lines.append(f"- {fam}")
        _FONT_INFO_CACHE = "\n".join(lines)
        try:
            cache_file.write_text(_FONT_INFO_CACHE, encoding="utf-8")
        except Exception:
            pass
        return _FONT_INFO_CACHE

    def _load_prompt(self, filename):
        if filename not in self._prompt_cache:
            path = self.prompts_dir / filename
            self._prompt_cache[filename] = path.read_text(encoding="utf-8") if path.exists() else ""
        return self._prompt_cache[filename]

    # ── Single poster ──

    def generate(self, output_path="posters/"):
        t0 = time.time()
        start_log(self.id)
        log(self.id, f"Starting: {json.dumps(self.poster_input, indent=2)}")

        self._stage("design")
        summary_log(self.id, "Stage 1: Design — generating image prompt & palette")
        design = self._stage_design()
        summary_log(self.id, f"Stage 1 done — style: {', '.join(design.get('style_tags', []))}")

        if LAYOUT_FIRST_ENABLED:
            # Layout-first: pick template before image gen so the image prompt
            # can condition on where text will land. Adds ~5s (layout time)
            # vs the parallel path, but unlocks layout-aware image prompting.
            self._stage("layout")
            summary_log(self.id, "Stage 2: Layout pick")
            layout = self._stage_layout(design)
            summary_log(self.id, f"Stage 2 done — {len(layout.get('elements', []))} elements")
            self._stage("image")
            summary_log(self.id, "Stage 3: Image generation")
            bg = self._stage_image_generation({**self.poster_input, **design, **layout})
            summary_log(self.id, "Stage 3 done")
        else:
            # Image gen (ComfyUI) ║ Layout (vLLM) in parallel — independent
            self._stage("image_layout")
            summary_log(self.id, "Stage 2+3: Image generation & layout (parallel)")
            with ThreadPoolExecutor(max_workers=2) as pool:
                img_f = pool.submit(self._stage_image_generation, {**self.poster_input, **design})
                layout_f = pool.submit(self._stage_layout, design)
                bg = img_f.result()
                layout = layout_f.result()
            summary_log(self.id, f"Stage 2+3 done — {len(layout.get('elements', []))} elements laid out")

        poster_data = {**self.poster_input, **design, **layout}

        # VLM analyses background + layout before typography
        if ENABLE_VLM:
            self._stage("vlm")
            summary_log(self.id, "Stage 4: VLM analysis — refining colours & effects")
            vlm = self._stage_vlm_analysis(poster_data, bg)
            orig_bbox_by_order = {e.get("order", i): e.get("bbox")
                                  for i, e in enumerate(poster_data.get("elements", []))}
            merged_elements = _merge_vlm_preserving_bboxes(
                vlm["elements"], orig_bbox_by_order, logger_ctx=(self.id, None))
            merged = {**poster_data, "elements": merged_elements}
            summary_log(self.id, "Stage 4 done")
        else:
            log(self.id, "VLM analysis skipped (ENABLE_VLM=false)")
            merged = poster_data

        # Typography uses VLM-adjusted layout
        self._stage("typography")
        summary_log(self.id, "Stage 5: Typography — selecting fonts and effects")
        typo = self._stage_typography(merged)
        self._stage("rendering")
        summary_log(self.id, "Stage 6: Rendering & compositing")
        log(self.id, "Rendering: loading fonts")
        text_layer = self._stage_rendering(typo)
        final = self.composer.compose(bg, text_layer)
        path = self._save_poster(final, output_path)
        bg_path = Path(str(path).replace(".png", "_bg.png"))
        bg_path.write_bytes(bg)
        sidecar = {
            "poster_id": self.id,
            "variant": None,
            "canvas": typo.get("canvas", {}),
            "elements": typo.get("elements", []),
            "background_path": str(bg_path),
        }
        Path(str(path).replace(".png", ".json")).write_text(json.dumps(sidecar, indent=2))
        elapsed = time.time() - t0
        total_tokens = self.client.prompt_tokens + self.client.completion_tokens
        log(self.id, f"Done in {elapsed:.1f}s | tokens: {self.client.prompt_tokens} prompt + {self.client.completion_tokens} completion = {total_tokens} total")
        summary_log(self.id, f"Done in {elapsed:.1f}s | {total_tokens} tokens → {path}")
        return path

    # ── Multi-variant batch ──

    def generate_batch(self, num_variants=3, output_path="posters/", on_variant_done=None):
        start_log(self.id)
        # Stash so _stage_layout can identify the last variant index for the
        # LLM-wildcard variant (LAYOUT_LLM_VARIANT_ENABLED).
        self._num_variants_for_layout = num_variants
        if hasattr(self, 'refine_iterations'):
            from utilities.logging import log_config_with_refine
            log_config_with_refine(self.id, self.refine_iterations)
        log(self.id, f"Batch: {num_variants} variants")
        summary_log(self.id, f"Batch: {num_variants} variants")

        # Divergent design stages in parallel (vLLM batches these well)
        self._stage("design")
        with ThreadPoolExecutor(max_workers=num_variants) as pool:
            futures = {pool.submit(self._stage_design_variant, i): i for i in range(num_variants)}
            designs = {}
            for f in as_completed(futures):
                designs[futures[f]] = f.result()

        self._stage("image_layout")

        # Diffusers: all prompts in one batched forward pass, all layouts in parallel
        # Checked by name so the ComfyUI backend doesn't need torch/diffusers installed
        if type(self.bg_generator).__name__ == "DiffusersBackgroundGenerator":
            import torch
            from generation.background_generation_diffusers import DiffusersBackgroundGenerator
            canvas = self.poster_input.get("canvas", {})
            width = canvas.get("width", 1024)
            height = canvas.get("height", 1024)

            # Visual-pick: one multimodal call ranks candidates, each variant
            # takes a different rank position. Pre-populate the cache so the
            # per-variant _stage_layout calls below just fetch results.
            # When LAYOUT_FIRST_ENABLED is on, this must run BEFORE prompts
            # are built so _build_image_prompt can inject a text-zone directive
            # derived from the chosen template's bboxes.
            self._visual_pick_layouts = None
            from utilities import config as _cfg
            if _cfg.LAYOUT_VISUAL_PICK_ENABLED:
                try:
                    self._visual_pick_layouts = self._precompute_visual_pick(
                        designs, num_variants)
                except Exception as e:
                    log(self.id, f"Layout visual-pick precompute failed: {e}")
                    self._visual_pick_layouts = None

            # Build prompts. If LAYOUT_FIRST and we have precomputed layouts,
            # merge the chosen layout into each variant's data so the directive
            # gets appended.
            prompts = []
            for i in range(num_variants):
                data = {**self.poster_input, **designs[i]}
                if LAYOUT_FIRST_ENABLED and self._visual_pick_layouts:
                    variant_layout = self._visual_pick_layouts.get(i)
                    if variant_layout:
                        data = {**data, "elements": variant_layout}
                prompts.append(self._build_image_prompt(data))
            for i, p in enumerate(prompts):
                log(self.id, f"[v{i}] Image prompt: {p}")

            def _on_step(step, total):
                log(self.id, f"Diffusers batch: step {step}/{total}")

            t_img = time.time()
            mem_before = torch.cuda.memory_allocated() // 1024 // 1024
            summary_log(self.id, f"Diffusers batch: {num_variants} images at {width}x{height} — {mem_before} MB allocated")

            with ThreadPoolExecutor(max_workers=num_variants + 1) as pool:
                img_f = pool.submit(DiffusersBackgroundGenerator.generate_batch, prompts, width=width, height=height, on_step=_on_step)
                layout_futures = {pool.submit(self._stage_layout, designs[i], i): i for i in range(num_variants)}
                bg_bytes_list = img_f.result()
                layouts = {layout_futures[f]: f.result() for f in as_completed(layout_futures)}

            img_elapsed = time.time() - t_img
            mem_after = torch.cuda.memory_allocated() // 1024 // 1024
            summary_log(self.id, f"Diffusers batch done: {img_elapsed:.1f}s — {mem_after} MB allocated")
            bg_list = {i: bg_bytes_list[i] for i in range(num_variants)}

            results = {}
            with ThreadPoolExecutor(max_workers=num_variants) as pool:
                finish_futures = {
                    pool.submit(self._finish_variant, designs[i], layouts[i], bg_list[i], i, output_path): i
                    for i in range(num_variants)
                }
                for f in as_completed(finish_futures):
                    idx = finish_futures[f]
                    try:
                        path = f.result()
                        results[idx] = path
                        if on_variant_done:
                            on_variant_done(idx, str(path))
                    except Exception as e:
                        logger.error(f"Variant {idx} failed: {e}")
                        summary_log(self.id, f"Variant {idx} failed: {e}")
                        results[idx] = None
            total_tokens = self.client.prompt_tokens + self.client.completion_tokens
            log(self.id, f"Batch done | tokens: {self.client.prompt_tokens} prompt + {self.client.completion_tokens} completion = {total_tokens} total")
            summary_log(self.id, f"Batch done | {total_tokens} tokens total")
            return results

        # ComfyUI: each variant runs its own full pipeline in parallel,
        # but image generation is serialised via semaphore (ComfyUI is single-job)
        import threading
        # Visual-pick precompute shared across variants (same as Diffusers branch)
        self._visual_pick_layouts = None
        from utilities import config as _cfg
        if _cfg.LAYOUT_VISUAL_PICK_ENABLED:
            try:
                self._visual_pick_layouts = self._precompute_visual_pick(
                    designs, num_variants)
            except Exception as e:
                import traceback
                log(self.id, f"Layout visual-pick precompute failed: {e}")
                log(self.id, f"Traceback:\n{traceback.format_exc()}")
                self._visual_pick_layouts = None

        # ComfyUI serialization is handled process-wide by _COMFYUI_GLOBAL_LOCK
        # inside _stage_image_generation - no per-batch semaphore needed.
        results = {}
        with ThreadPoolExecutor(max_workers=num_variants) as pool:
            futures = {pool.submit(self._generate_single_variant, designs[i], i, output_path): i for i in range(num_variants)}
            for f in as_completed(futures):
                idx = futures[f]
                try:
                    path = f.result()
                    results[idx] = path
                    summary_log(self.id, f"Variant {idx} done → {path}")
                    if on_variant_done:
                        on_variant_done(idx, str(path))
                except Exception as e:
                    logger.error(f"Variant {idx} failed: {e}")
                    summary_log(self.id, f"Variant {idx} failed: {e}")
                    results[idx] = None
        return results

    # ── Phase-gated API (for batch-level orchestration in tools/batch_briefs.py) ──
    #
    # These split generate_batch into three discrete phases so an outer
    # orchestrator can run all briefs' design/layout concurrently, all image
    # gen across briefs serially (ComfyUI uncontended), and all finish stages
    # concurrently. Existing generate_batch remains the default path.

    def phase_design_and_layout(self, num_variants):
        """Run the design + visual-pick precompute phase only. vLLM-heavy.

        Returns (designs, layouts) dicts keyed by variant index. Safe to call
        from a worker thread in an outer ThreadPoolExecutor.
        """
        start_log(self.id)
        # Stash so _stage_layout can identify the last variant index for the
        # LLM-wildcard variant (LAYOUT_LLM_VARIANT_ENABLED). Set here so it
        # works even when visual-pick is disabled.
        self._num_variants_for_layout = num_variants
        if hasattr(self, 'refine_iterations'):
            from utilities.logging import log_config_with_refine
            log_config_with_refine(self.id, self.refine_iterations)
        log(self.id, f"[phased] Batch: {num_variants} variants")
        summary_log(self.id, f"[phased] Batch: {num_variants} variants")

        self._stage("design")
        with ThreadPoolExecutor(max_workers=num_variants) as pool:
            futures = {pool.submit(self._stage_design_variant, i): i for i in range(num_variants)}
            designs = {}
            for f in as_completed(futures):
                designs[futures[f]] = f.result()

        self._stage("image_layout")
        self._visual_pick_layouts = None
        from utilities import config as _cfg
        if _cfg.LAYOUT_VISUAL_PICK_ENABLED:
            try:
                self._visual_pick_layouts = self._precompute_visual_pick(
                    designs, num_variants)
            except Exception as e:
                import traceback
                log(self.id, f"Layout visual-pick precompute failed: {e}")
                log(self.id, f"Traceback:\n{traceback.format_exc()}")
                self._visual_pick_layouts = None

        layouts = {i: self._stage_layout(designs[i], i) for i in range(num_variants)}
        return designs, layouts

    def phase_image_gen(self, designs, layouts, variant_idx):
        """Run ONE variant's image gen. Meant to be called by the orchestrator
        sequentially across (brief, variant) pairs so ComfyUI runs uncontended.
        """
        poster_data = {**self.poster_input, **designs[variant_idx], **layouts[variant_idx]}
        return self._stage_image_generation(poster_data, variant=variant_idx)

    def phase_finish(self, designs, layouts, bgs, output_path, on_variant_done=None):
        """Run VLM + typography + render + compose for every variant,
        concurrently. Returns results dict keyed by variant idx.
        """
        num_variants = len(designs)
        results = {}
        with ThreadPoolExecutor(max_workers=num_variants) as pool:
            futures = {
                pool.submit(self._finish_variant, designs[i], layouts[i], bgs[i],
                            i, output_path): i
                for i in range(num_variants)
            }
            for f in as_completed(futures):
                idx = futures[f]
                try:
                    path = f.result()
                    results[idx] = path
                    summary_log(self.id, f"Variant {idx} done → {path}")
                    if on_variant_done:
                        on_variant_done(idx, str(path))
                except Exception as e:
                    logger.error(f"Variant {idx} failed: {e}")
                    summary_log(self.id, f"Variant {idx} failed: {e}")
                    results[idx] = None
        return results

    def _stage_design_variant(self, variant_idx):
        temperature = VARIANT_TEMPERATURES[variant_idx % len(VARIANT_TEMPERATURES)]
        from generation.design_layout_predictor import DesignPredictor
        from generation.layout_visual_retrieval import normalize_tag
        t0 = time.time()
        summary_log(self.id, f"Design: start", variant=variant_idx)
        predictor = DesignPredictor(self.client, self.prompts_dir, model=self.design_model)
        design = predictor.predict_design(self._build_sanitized_design_input(), temperature=temperature)
        user_tags_raw = (self.poster_input.get("style", {}) or {}).get("poster_style", []) or []
        user_tags = [t for t in (normalize_tag(x) for x in user_tags_raw if x) if t]
        if user_tags:
            design["style_tags"] = user_tags
        elapsed = time.time() - t0
        summary_log(self.id, f"Design: done in {elapsed:.1f}s — {', '.join(design.get('style_tags', []))}",
                    variant=variant_idx)
        return design

    def _generate_single_variant(self, design, variant_idx, output_path):
        # ComfyUI serialization is handled inside _stage_image_generation by
        # _COMFYUI_GLOBAL_LOCK (module-level). No per-call semaphore needed.
        if LAYOUT_FIRST_ENABLED:
            # Layout resolves first (cheap; often cached by _precompute_visual_pick),
            # then image gen can see the chosen template's bboxes.
            layout = self._stage_layout(design, variant_idx)
            bg = self._stage_image_generation(
                {**self.poster_input, **design, **layout}, variant=variant_idx)
        else:
            # Layout can run immediately; image gen acquires the global lock.
            with ThreadPoolExecutor(max_workers=2) as pool:
                layout_f = pool.submit(self._stage_layout, design, variant_idx)
                img_f = pool.submit(
                    self._stage_image_generation,
                    {**self.poster_input, **design}, variant_idx)
                bg = img_f.result()
                layout = layout_f.result()
        return self._finish_variant(design, layout, bg, variant_idx, output_path)

    # ── Stages ──

    def _stage_design(self):
        from generation.design_layout_predictor import DesignPredictor
        from generation.layout_visual_retrieval import normalize_tag
        t0 = time.time()
        log(self.id, "Design: start")
        summary_log(self.id, "Design: start")
        predictor = DesignPredictor(self.client, self.prompts_dir, model=self.design_model)
        design = predictor.predict_design(self._build_sanitized_design_input())
        if not design.get("final_image_prompt"):
            raise ValueError("Design stage failed: no final_image_prompt")

        # If the user supplied style tags on the input, they override the LLM's
        # picks for retrieval. The LLM's style_tags are only trusted when the
        # user left poster_style empty.
        user_tags_raw = (self.poster_input.get("style", {}) or {}).get("poster_style", []) or []
        user_tags = [normalize_tag(t) for t in user_tags_raw if t]
        user_tags = [t for t in user_tags if t]
        if user_tags:
            log(self.id, f"Design: overriding LLM style_tags with user poster_style: {user_tags} "
                         f"(LLM suggested: {design.get('style_tags')})")
            design["style_tags"] = user_tags

        elapsed = time.time() - t0
        log(self.id, f"Design: done in {elapsed:.1f}s — style_tags: {design.get('style_tags')}")
        log(self.id, f"Design output:\n{json.dumps(design, indent=2)}")
        summary_log(self.id, f"Design: done in {elapsed:.1f}s — {', '.join(design.get('style_tags', []))}")
        return design

    def _stage_layout(self, design_data, variant=None):
        from generation.design_layout_predictor import LayoutPredictor
        from utilities import config as _cfg
        t0 = time.time()
        log(self.id, "Layout: start", variant=variant)
        summary_log(self.id, f"Layout: start", variant=variant)

        # LLM-wildcard variant: when enabled, the last variant in the batch
        # gets a pure-LLM generated layout instead of a template. Skips
        # visual-pick entirely for that slot so we have a side-by-side
        # comparison of template-driven vs LLM-imagined layouts.
        num_variants = getattr(self, "_num_variants_for_layout", None)
        if (_cfg.LAYOUT_LLM_VARIANT_ENABLED
                and num_variants is not None
                and variant is not None
                and variant == num_variants - 1):
            log(self.id, "Layout: LLM-wildcard variant - bypassing visual-pick",
                variant=variant)
            summary_log(self.id, "Layout: LLM-wildcard (pure LLM)", variant=variant)
            predictor = LayoutPredictor(
                self.client, self.prompts_dir, model=self.layout_model)
            elements = predictor.predict_layout(self.poster_input, design_data)
            return self._postprocess_layout(elements, design_data, variant, t0)

        # Visual-pick path precomputes all variants in one VLM call; individual
        # _stage_layout calls just fetch their pre-resolved result.
        if _cfg.LAYOUT_VISUAL_PICK_ENABLED:
            cache = getattr(self, "_visual_pick_layouts", None)
            if cache is not None and variant in cache and cache[variant] is not None:
                elements = cache[variant]
                log(self.id, "Layout: using visual-pick (precomputed)", variant=variant)
                # fall through to the post-processing below
                return self._postprocess_layout(elements, design_data, variant, t0)
            # If not precomputed (e.g. Plan B needed for this poster), fall through
            # to the existing default path below.
            log(self.id, "Layout: visual-pick had no candidates; falling back", variant=variant)

        if _cfg.LAYOUT_FEWSHOT_ENABLED:
            from generation.fewshot_layout_predictor import FewShotLayoutPredictor
            log(self.id, "Layout: using few-shot path (A3B)", variant=variant)
            predictor = FewShotLayoutPredictor(
                endpoint=_cfg.LAYOUT_FEWSHOT_ENDPOINT,
                model=_cfg.LAYOUT_FEWSHOT_MODEL,
                index_path=_cfg.LAYOUT_INDEX_PATH,
                prompt_path=_cfg.LAYOUT_FEWSHOT_PROMPT,
                k=_cfg.LAYOUT_FEWSHOT_K,
                temperature=_cfg.LAYOUT_TEMPERATURE,
                top_p=_cfg.LAYOUT_TOP_P,
                max_tokens=_cfg.LAYOUT_MAX_TOKENS,
                retrieval_temperature=_cfg.LAYOUT_FEWSHOT_RETRIEVAL_TEMP,
                retrieval_seed=variant,
            )
        else:
            predictor = LayoutPredictor(self.client, self.prompts_dir, model=self.layout_model)
        elements = predictor.predict_layout(self.poster_input, design_data)
        return self._postprocess_layout(elements, design_data, variant, t0)

    def _precompute_visual_pick(self, designs, num_variants):
        """Single VLM call ranks structural candidates; each variant uses a
        different rank position. Returns {variant_idx: layout_elements or None}.
        None for a variant means 'no candidates found - fall back'.
        """
        # Stash for _stage_layout: lets it identify the last variant index
        # when LAYOUT_LLM_VARIANT_ENABLED is on.
        self._num_variants_for_layout = num_variants
        from utilities import config as _cfg
        from collections import Counter
        from generation.visual_pick_layout_predictor import VisualPickLayoutPredictor

        t0 = time.time()
        summary_log(self.id, f"Visual-pick: start ({num_variants} variants)")
        input_roles = Counter(e.get("role", "?") for e in self.poster_input.get("elements", []))
        log(self.id, f"visual-pick: input roles={dict(input_roles)}, "
                     f"style_tags={designs[0].get('style_tags', [])}")

        predictor = VisualPickLayoutPredictor(
            endpoint=_cfg.LAYOUT_VISUAL_PICK_ENDPOINT,
            model=_cfg.LAYOUT_VISUAL_PICK_MODEL,
            index_path=_cfg.LAYOUT_INDEX_PATH,
            prompt_path=_cfg.LAYOUT_VISUAL_PICK_PROMPT,
            k=_cfg.LAYOUT_VISUAL_PICK_K,
            debug_dump_dir=(_cfg.LAYOUT_VISUAL_PICK_DEBUG_DUMP or None),
            use_vlm_ranking=_cfg.LAYOUT_VISUAL_PICK_USE_VLM,
        )
        design_for_retrieval = designs[0]
        layouts = predictor.predict_layouts_for_variants(
            self.poster_input, design_for_retrieval, num_variants)
        if layouts is None:
            log(self.id, "visual-pick: retriever returned 0 candidates - "
                         "no template matches this role composition")
            summary_log(self.id, f"Visual-pick: done in {time.time()-t0:.1f}s — 0 candidates (fallback)")
            return None

        # Append one line to the consolidated template-selection log so we
        # can later analyse which templates are being picked across runs.
        try:
            self._log_template_selection(designs, layouts, num_variants)
        except Exception as e:
            log(self.id, f"template-selection log write failed: {e}")

        summary_log(self.id, f"Visual-pick: done in {time.time()-t0:.1f}s — {num_variants} layouts")
        return {i: layouts[i] for i in range(num_variants)}

    def _log_template_selection(self, designs, layouts, num_variants):
        """Append one JSON line per batch to logs/template_selections.jsonl.
        Carries enough context to analyse 'what got picked, for what input'."""
        import datetime
        log_path = Path(__file__).resolve().parents[1] / "logs" / "template_selections.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        picked_ids_per_variant = []
        for v in range(num_variants):
            layout_elements = layouts[v] if v < len(layouts) else []
            tid = None
            for el in layout_elements:
                if el.get("_picked_template_id"):
                    tid = el["_picked_template_id"]
                    break
            picked_ids_per_variant.append(tid)
        record = {
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "poster_id": self.id,
            "user_description": (self.poster_input.get("style", {}) or {}).get("design_context", "")[:300],
            "user_poster_style": (self.poster_input.get("style", {}) or {}).get("poster_style", []),
            "design_style_tags": designs[0].get("style_tags", []),
            "num_variants": num_variants,
            "picked_per_variant": picked_ids_per_variant,
            "element_roles": [e.get("role") for e in self.poster_input.get("elements", [])],
            "canvas": self.poster_input.get("canvas", {}),
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        log(self.id, f"template-selection logged: picked={picked_ids_per_variant}")

    def _postprocess_layout(self, elements, design_data, variant, t0):
        for e in elements:
            if "bbox" in e:
                x0, y0, x1, y1 = e["bbox"]
                if x1 > 1000:
                    x0 = max(0, x0 - (x1 - 1000))
                    x1 = 1000
                if y1 > 1000:
                    y0 = max(0, y0 - (y1 - 1000))
                    y1 = 1000
                e["bbox"] = [max(0, x0), max(0, y0), x1, y1]
        palette = design_data.get("palette", {})
        bg_tone = palette.get("background_tone", "")
        default_color = palette.get("font_on_dark", [0.95, 0.95, 0.95, 1.0]) if bg_tone == "dark" else palette.get("font_on_light", [0.08, 0.08, 0.08, 1.0])
        for e in elements:
            if "color" not in e:
                e["color"] = default_color
        result = {"elements": elements}
        elapsed = time.time() - t0
        log(self.id, f"Layout: done in {elapsed:.1f}s — {len(result['elements'])} elements", variant=variant)
        log(self.id, f"Layout output:\n{json.dumps(result, indent=2)}", variant=variant)
        summary_log(self.id, f"Layout: done in {elapsed:.1f}s — {len(result['elements'])} elements", variant=variant)
        return result

    def _build_image_prompt(self, poster_data: dict) -> str:
        """Build the final image generation prompt from poster data.

        When LAYOUT_FIRST_ENABLED is on and the poster_data contains layout
        elements (bboxes), a text-zone directive is prepended to steer FLUX
        toward composing calm negative space where text will land.
        """
        prompt = poster_data.get("final_image_prompt") or poster_data.get("image_prompt", "A decorative poster background")
        if LAYOUT_FIRST_ENABLED and poster_data.get("elements"):
            from generation.text_zone_directive import directive_for_layout
            directive = directive_for_layout({"elements": poster_data["elements"]})
            if directive:
                prompt = f"{prompt} {directive}"
        if poster_data.get("palette"):
            parts = []
            image_palette_keys = ("primary", "secondary", "accent")
            for key, v in poster_data["palette"].items():
                if key not in image_palette_keys:
                    continue  # skip font_on_light, font_on_dark, background_tone
                if isinstance(v, str):
                    try:
                        import ast; v = ast.literal_eval(v)
                    except Exception:
                        continue
                if isinstance(v, list) and len(v) >= 3:
                    r, g, b = [int(x) if x > 1 else int(x * 255) for x in v[:3]]
                    parts.append(f"rgb({r},{g},{b})")
            if parts:
                prompt += f" Color palette: {', '.join(parts)}"
        prompt += ". No text, no typography, no letters, no words, no signatures."
        return prompt

    def _stage_image_generation(self, poster_data, variant=None):
        canvas = poster_data["canvas"]
        prompt = self._build_image_prompt(poster_data)
        t0 = time.time()
        v = f"[v{variant}] " if variant is not None else ""
        log(self.id, f"{v}Image generation: start — {canvas['width']}x{canvas['height']}")
        log(self.id, f"{v}Image prompt: {prompt}")
        summary_log(self.id, f"{v}Image gen: start — {canvas['width']}x{canvas['height']}")

        # Regional conditioning: when enabled AND we have layout bboxes, build
        # a greyscale mask of the text zones and submit the regional workflow.
        # Workflow filename carries the UNet size (4b/9b) so matching JSONs exist
        # for whichever is selected via COMFY_FLUX_SIZE.
        size = (COMFY_FLUX_SIZE or "4b").upper()
        workflow = f"Flux2-Klein-{size}.json"
        mask_bytes = None
        calm_prompt = None
        elements = poster_data.get("elements") or []
        if COMFY_WORKFLOW_REGIONAL and LAYOUT_FIRST_ENABLED and elements:
            try:
                from generation.text_zone_mask import build_mask, build_calm_prompt
                mask_bytes = build_mask(elements, canvas["width"], canvas["height"])
                calm_prompt = build_calm_prompt(poster_data)
                workflow = (f"Flux2-Klein-{size}-Regional-NVFP4.json" if COMFY_USE_NVFP4
                            else f"Flux2-Klein-{size}-Regional.json")
                log(self.id, f"{v}Regional mask built ({len(mask_bytes)} bytes) - using regional workflow")
                log(self.id, f"{v}Regional calm prompt: {calm_prompt}")
            except Exception as e:
                log(self.id, f"{v}Regional mask build failed: {e} - falling back to non-regional workflow")
                mask_bytes = None
                calm_prompt = None
                workflow = f"Flux2-Klein-{size}.json"

        # Process-wide lock: serialise ComfyUI submissions across every
        # Pipeline instance, brief and variant. Other stages (design, VLM,
        # typography) do NOT hold this lock - they run in parallel via vLLM.
        t_wait = time.time()
        with _COMFYUI_GLOBAL_LOCK:
            wait_s = time.time() - t_wait
            if wait_s > 0.5:
                log(self.id, f"{v}ComfyUI lock waited {wait_s:.1f}s before acquiring")
            self.bg_generator.submit_job(
                prompt, width=canvas["width"], height=canvas["height"],
                workflow_path=workflow,
                mask_bytes=mask_bytes, calm_prompt=calm_prompt,
            )
            result = self.bg_generator.wait_for_completion(timeout=600)
        elapsed = time.time() - t0
        log(self.id, f"{v}Image generation: done in {elapsed:.1f}s")
        summary_log(self.id, f"{v}Image gen: done in {elapsed:.1f}s")
        return result

    def _finish_variant(self, design, layout, bg, variant_idx, output_path):
        """Post-image steps shared by diffusers batch path and single-variant path."""
        v = variant_idx
        t_variant = time.time()
        log(self.id, f"finishing — {'VLM → ' if ENABLE_VLM else ''}typography → render", variant=v)
        poster_data = {**self.poster_input, **design, **layout}
        if ENABLE_VLM:
            vlm = self._stage_vlm_analysis(poster_data, bg, variant=v)
            orig_bbox_by_order = {e.get("order", i): e.get("bbox")
                                  for i, e in enumerate(poster_data.get("elements", []))}
            merged_elements = _merge_vlm_preserving_bboxes(
                vlm["elements"], orig_bbox_by_order, logger_ctx=(self.id, v))
            merged = {**poster_data, "elements": merged_elements}
        else:
            merged = poster_data
        typo = self._stage_typography(merged, variant=v)
        text_layer = self._stage_rendering(typo, variant=v)
        t_compose = time.time()
        final = self.composer.compose(bg, text_layer)
        compose_s = time.time() - t_compose
        log(self.id, f"Compose: done in {compose_s:.1f}s", variant=v)
        summary_log(self.id, f"Compose: done in {compose_s:.1f}s", variant=v)
        vpath = str(output_path).replace(".png", f"_v{variant_idx}.png")
        t_save = time.time()
        path = self._save_poster(final, vpath)
        bg_path = Path(str(path).replace(".png", "_bg.png"))
        bg_path.write_bytes(bg)
        save_s = time.time() - t_save
        # Extract the picked template id from the layout before typography
        # may have stripped it off the elements.
        template_id = None
        for el in layout.get("elements", []):
            if el.get("_picked_template_id"):
                template_id = el["_picked_template_id"]
                break
        # Look up the template's rating at sidecar-write time so the gallery
        # can show why a template won. None for LLM-wildcard variants (no
        # template_id) or unrated templates.
        template_rating = None
        if template_id:
            try:
                rpath = Path(__file__).resolve().parents[1] / "data" / "template_ratings.jsonl"
                if rpath.exists():
                    for line in rpath.read_text().splitlines():
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        if rec.get("id") == template_id:
                            template_rating = rec.get("rating")
                            break
            except (OSError, json.JSONDecodeError):
                pass
        sidecar = {
            "poster_id": self.id,
            "variant": v,
            "template_id": template_id,
            "template_rating": template_rating,
            "canvas": typo.get("canvas", {}),
            "elements": typo.get("elements", []),
            "background_path": str(bg_path),
        }
        sidecar_path = Path(str(path).replace(".png", ".json"))
        sidecar_path.write_text(json.dumps(sidecar, indent=2))

        # Write the co-generated text-layer SVG next to the PNG. Uses the
        # same element state (including Pango's measured text heights) so
        # the SVG opens in Inkscape looking identical to the PNG, with
        # flowRoot regions still reflowable when the user drags the edges.
        try:
            from rendering.svg_writer import write_svg
            svg_path = Path(str(path).replace(".png", ".svg"))
            write_svg(sidecar, bg_path, svg_path)
            log(self.id, f"SVG: wrote {svg_path.name}", variant=v)
        except Exception as e:
            log(self.id, f"SVG write failed (non-fatal): {e}", variant=v)

        save_total_s = time.time() - t_save
        log(self.id, f"Save: done in {save_total_s:.1f}s → {path} (+sidecar+svg)", variant=v)
        summary_log(self.id, f"Save: done in {save_total_s:.1f}s", variant=v)
        summary_log(self.id, f"[v{v}] Total: {time.time()-t_variant:.1f}s → {path}")
        return path

    def _stage_vlm_analysis(self, layout_data, background_image, variant=None):
        t0 = time.time()
        log(self.id, "VLM analysis: start", variant=variant)
        summary_log(self.id, "VLM: start", variant=variant)
        prompt = self._load_prompt("4_vlm_analysis_prompt.txt")

        # Build VLM input matching training format: canvas, elements (with bbox), palette
        palette = layout_data.get("palette") or self.poster_input.get("palette", {})
        vlm_elements = [
            {
                "order": e.get("order", i),
                "role": e.get("role", "body"),
                "word_count": e.get("word_count", 0),
                "chars_count": e.get("chars_count", 0),
                "lines": e.get("lines", 1),
                "bbox": e.get("bbox", [50, 50, 950, 950]),
            }
            for i, e in enumerate(layout_data["elements"])
        ]
        context = {
            "canvas": layout_data["canvas"],
            "elements": vlm_elements,
            "palette": {
                "primary": palette.get("primary", [0.0, 0.0, 0.0, 1.0]),
                "secondary": palette.get("secondary", [1.0, 1.0, 1.0, 1.0]),
                "accent": palette.get("accent", [0.5, 0.5, 0.5, 1.0]),
                "background_tone": palette.get("background_tone", "neutral"),
                "font_on_light": palette.get("font_on_light", [0.08, 0.08, 0.08, 1.0]),
                "font_on_dark": palette.get("font_on_dark", [0.95, 0.95, 0.95, 1.0]),
            },
        }
        user_message = prompt + "\n\nCurrent layout:\n" + json.dumps(context, indent=2) + no_think_suffix()

        response = self.client.generate_with_image(
            user_message, background_image, model=LLM_BASE_MODEL,
            system_prompt="You are a poster art director. Output ONLY valid JSON with elements containing order, bbox, color, and effects fields. No other fields. No other text."
        )
        try:
            vlm_output = self.client.parse_json_response(response, stage="vlm-analysis")
        except ValueError as e:
            # VLM failure is non-fatal: the layout already has bboxes and we
            # can proceed with the original design palette. Log and fall
            # through with an empty elements list.
            log(self.id, f"VLM analysis JSON parse failed: {e}", variant=variant)
            vlm_output = {"elements": []}

        # VLM outputs order, bbox, color, effects — merge back into full elements
        vlm_by_order = {ve.get("order"): ve for ve in vlm_output.get("elements", [])}
        result = dict(layout_data)
        result["elements"] = [dict(e) for e in layout_data["elements"]]
        for i, elem in enumerate(result["elements"]):
            order = elem.get("order", i)
            ve = vlm_by_order.get(order)
            if ve:
                old_bbox = elem.get("bbox")
                old_color = elem.get("color")
                old_effects = elem.get("effects")
                elem["bbox"] = ve.get("bbox", elem["bbox"])
                elem["color"] = ve.get("color", elem.get("color", [0.0, 0.0, 0.0, 1.0]))
                new_effects = ve.get("effects")
                if new_effects is not None:
                    elem["effects"] = new_effects
                log(self.id, (
                    f"VLM element {order} ({elem.get('role')}): "
                    f"bbox {old_bbox} → {elem['bbox']}, "
                    f"color {old_color} → {elem['color']}, "
                    f"effects {old_effects} → {elem.get('effects')}"
                ), variant=variant)
        elapsed = time.time() - t0
        log(self.id, f"VLM analysis: done in {elapsed:.1f}s", variant=variant)
        log(self.id, f"VLM output:\n{json.dumps(result, indent=2)}", variant=variant)
        summary_log(self.id, f"VLM: done in {elapsed:.1f}s", variant=variant)
        return result

    def _stage_typography(self, vlm_data, variant=None):
        from generation.design_layout_predictor import parse_elements_response
        t0 = time.time()
        log(self.id, "Typography: start", variant=variant)
        summary_log(self.id, "Typography: start", variant=variant)

        style = self.poster_input.get("style", {})
        ps_raw = style.get("poster_style", [])
        poster_style = ", ".join(ps_raw) if isinstance(ps_raw, list) else str(ps_raw)

        # Pull the Typography Requirements block back out of design_context -
        # it was built by build_poster_json from each selected style's
        # typography_prompt + the user's text_style free-text, then stripped
        # out of design_brief so the design LLM never saw it (to keep letter
        # vocab out of final_image_prompt). Typography stage wants it.
        user_typography_requirements = self._extract_typography_requirements(
            style.get("design_context", "") or "")

        font_style_tags_raw = vlm_data.get("font_style_tags", "")
        # font_style_tags is a string from LoRA 1; guard against list in case of base model fallback
        if isinstance(font_style_tags_raw, list):
            font_style_tags = "; ".join(font_style_tags_raw)
        else:
            font_style_tags = str(font_style_tags_raw)

        # Minimal element list — only what font selection needs
        typo_elements = [
            {k: e[k] for k in ("order", "text", "role", "bbox", "color") if k in e}
            for e in vlm_data.get("elements", [])
        ]
        typo_context = {
            "canvas": vlm_data.get("canvas"),
            "elements": typo_elements,
        }

        tmpl = self._load_prompt("3_fonts_prompt.txt")
        prompt = tmpl.replace("{poster_style}", poster_style)
        prompt = prompt.replace("{font_style_tags}", font_style_tags)
        prompt = prompt.replace(
            "{user_typography_requirements}",
            user_typography_requirements or "(none - rely on movement + font_style_tags)",
        )
        user_message = prompt + "\n\nFont library:\n" + self.font_info + "\n\n" + json.dumps(typo_context, indent=2) + no_think_suffix()

        log(self.id, f"Typography: sending request — prompt ~{len(user_message)} chars, max_tokens={TYPOGRAPHY_MAX_TOKENS}", variant=variant)
        response = self.client.generate(
            prompt=user_message, model=LLM_BASE_MODEL,
            system_prompt="You are a typography expert. Select fonts for the poster elements provided. Output ONLY valid JSON.",
            temperature=TYPOGRAPHY_TEMPERATURE, max_tokens=TYPOGRAPHY_MAX_TOKENS,
        )
        log(self.id, f"Typography: response received — {len(response)} chars in {time.time()-t0:.1f}s", variant=variant)
        log(self.id, f"Typography: raw response:\n{response}", variant=variant)
        parsed = parse_elements_response(response)
        log(self.id, f"Typography: parsed {len(parsed)} elements", variant=variant)
        typo_by_order = {p.get("order", i): p for i, p in enumerate(parsed)}
        result = dict(vlm_data)
        result["elements"] = [dict(e) for e in vlm_data["elements"]]
        for elem in result["elements"]:
            t = typo_by_order.get(elem.get("order"))
            if t:
                if t.get("font"):
                    elem["font"] = t["font"]
                typo_effects = t.get("effects")
                if typo_effects and isinstance(typo_effects, dict) and all(isinstance(v, dict) for v in typo_effects.values()):
                    elem["effects"] = typo_effects
        fonts_assigned = [e.get("font", {}).get("family") for e in result["elements"]]
        elapsed = time.time() - t0
        log(self.id, f"Typography: done in {elapsed:.1f}s — fonts: {fonts_assigned}", variant=variant)
        log(self.id, f"Typography output:\n{json.dumps(result, indent=2)}", variant=variant)
        summary_log(self.id, f"Typography: done in {elapsed:.1f}s — {fonts_assigned}", variant=variant)
        return result

    def _stage_rendering(self, typography_data, variant=None):
        t0 = time.time()
        log(self.id, "Rendering: start", variant=variant)
        summary_log(self.id, "Render: start", variant=variant)
        canvas = typography_data.get("canvas", {})
        v_suffix = f"_v{variant}" if variant is not None else ""
        poster_data = [{"size": (canvas.get("width", 600), canvas.get("height", 600)),
                        "content": typography_data,
                        "image": f"{typography_data.get('poster_id','output')}{v_suffix}.png"}]
        result = render_poster_cairo(poster_data, output_prefix=f"rendered{v_suffix}", normalized_size=1000,
                                     output_dir="rendered/", show_bboxes=False, bbox_color=(1, 0, 0), bbox_line_width=2,
                                     log_fn=lambda msg: log(self.id, msg, variant=variant))
        elapsed = time.time() - t0
        log(self.id, f"Rendering: done in {elapsed:.1f}s", variant=variant)
        summary_log(self.id, f"Render: done in {elapsed:.1f}s", variant=variant)
        return result

    def _save_poster(self, poster_bytes, output_path):
        path = Path(output_path)
        if str(output_path).endswith("/"):
            path = Path(output_path) / f"poster_{self.id}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(poster_bytes)
        logger.info(f"Saved: {path.absolute()}")
        return path

    # ── Copy-text quarantine helpers ──

    def _sanitize_design_brief(self, design_context):
        return re.split(r"(?i)typography requirements\s*:", design_context)[0].strip()

    def _extract_typography_requirements(self, design_context: str) -> str:
        """Mirror of _sanitize_design_brief: returns the RIGHT half (Typography
        Requirements + "User note" tail), up to the next top-level section
        marker if any. Empty string when the block is absent.

        This is the string built by build_poster_json from each selected
        style's typography_prompt plus the user's text_style free-text; it's
        the canonical per-movement typographic direction that should reach
        the typography LLM (stage 5), while being excluded from design (stage
        1) to avoid letter-shaped artifacts in final_image_prompt.
        """
        if not design_context:
            return ""
        parts = re.split(r"(?i)typography requirements\s*:", design_context, maxsplit=1)
        if len(parts) < 2:
            return ""
        tail = parts[1]
        # Stop at the next top-level section label (Custom User Notes is appended
        # by build_poster_json after the typography block).
        cut = re.split(r"(?i)custom user notes\s*:", tail, maxsplit=1)[0]
        return cut.strip()

    def _summarize_typography(self, elements):
        desc = {"headline": "dominant display text", "subheading": "secondary display text",
                "body": "supporting information text", "tagline": "closing call-to-action text"}
        parts = [f"{desc.get(e.get('role','text'), e.get('role','text'))} ({e.get('role','text')}): "
                 f"{e.get('word_count','?')} words, {e.get('lines',1)} line(s), ~{e.get('chars_count','?')} chars"
                 for e in elements]
        return "Layout contains: " + "; ".join(parts) + "."

    def _build_sanitized_design_input(self):
        style = self.poster_input.get("style", {})
        return {
            "canvas_width": self.poster_input.get("canvas", {}).get("width", 1080),
            "canvas_height": self.poster_input.get("canvas", {}).get("height", 1350),
            "orientation": self.poster_input.get("canvas", {}).get("orientation", "portrait"),
            "user_subject": self.poster_input.get("background_description", ""),
            "user_poster_style": style.get("poster_style", []) or [],
            "design_brief": self._sanitize_design_brief(style.get("design_context", "")),
            "typography_requirements": self._summarize_typography(
                self.poster_input.get("elements", [])),
        }


def main(poster_input=None, output_path="posters/", num_variants=1, on_stage=None, on_variant_done=None,
         design_model=None, layout_model=None):
    pipe = Pipeline(poster_input=poster_input, on_stage=on_stage, design_model=design_model, layout_model=layout_model)
    if num_variants > 1:
        return pipe.generate_batch(num_variants=num_variants, output_path=output_path, on_variant_done=on_variant_done)
    return pipe.generate(output_path=output_path)
