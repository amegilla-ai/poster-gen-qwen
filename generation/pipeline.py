"""Amegilla v2 Pipeline — single vLLM, LoRA routing, parallel stages, multi-variant"""
import json
import re
import time
import logging
import torch
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from utilities.llm_client import LLMClient
from utilities.config import (
    LLM_BASE_MODEL, LORA_IMAGE_PROMPT, LORA_LAYOUT, LORA_VLM,
    LORA_IMAGE_PROMPT_ENABLED, LORA_LAYOUT_ENABLED,
    COMFYUI_URL, PROMPTS_DIR, FONTS_DIR,
    DESIGN_TEMPERATURE, TYPOGRAPHY_TEMPERATURE, TYPOGRAPHY_MAX_TOKENS,
    PARALLEL_IMAGE_LAYOUT, ENABLE_VLM,
)
from generation.poster_composition import PosterComposer
from generation.background_generation import make_background_generator
from rendering.render_cairopango import render_poster_cairo
from utilities.logging import start_log, log, summary_log

logger = logging.getLogger(__name__)

# Each variant gets a progressively higher temperature so LoRA 1 explores different
# visual directions from the same input — no extra fields injected into the schema.
VARIANT_TEMPERATURES = [0.5, 0.6, 0.7, 0.8, 0.9]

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
            summary_log(self.id, "Stage 4: VLM analysis — refining bboxes & colours")
            vlm = self._stage_vlm_analysis(poster_data, bg)
            merged = {**poster_data, "elements": vlm["elements"]}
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
        elapsed = time.time() - t0
        total_tokens = self.client.prompt_tokens + self.client.completion_tokens
        log(self.id, f"Done in {elapsed:.1f}s | tokens: {self.client.prompt_tokens} prompt + {self.client.completion_tokens} completion = {total_tokens} total")
        summary_log(self.id, f"Done in {elapsed:.1f}s | {total_tokens} tokens → {path}")
        return path

    # ── Multi-variant batch ──

    def generate_batch(self, num_variants=3, output_path="posters/", on_variant_done=None):
        start_log(self.id)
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
        from generation.background_generation_diffusers import DiffusersBackgroundGenerator
        if isinstance(self.bg_generator, DiffusersBackgroundGenerator):
            canvas = self.poster_input.get("canvas", {})
            width = canvas.get("width", 1024)
            height = canvas.get("height", 1024)

            prompts = [self._build_image_prompt({**self.poster_input, **designs[i]}) for i in range(num_variants)]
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
        _comfyui_sem = threading.Semaphore(1)
        results = {}
        with ThreadPoolExecutor(max_workers=num_variants) as pool:
            futures = {pool.submit(self._generate_single_variant, designs[i], i, output_path, _comfyui_sem): i for i in range(num_variants)}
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
        predictor = DesignPredictor(self.client, self.prompts_dir, model=self.design_model)
        return predictor.predict_design(self._build_sanitized_design_input(), temperature=temperature)

    def _generate_single_variant(self, design, variant_idx, output_path, comfyui_sem=None):
        # Layout can run immediately; image gen waits for ComfyUI semaphore
        with ThreadPoolExecutor(max_workers=2) as pool:
            layout_f = pool.submit(self._stage_layout, design, variant_idx)
            def _image_gen():
                if comfyui_sem:
                    with comfyui_sem:
                        return self._stage_image_generation({**self.poster_input, **design}, variant=variant_idx)
                return self._stage_image_generation({**self.poster_input, **design}, variant=variant_idx)
            img_f = pool.submit(_image_gen)
            bg = img_f.result()
            layout = layout_f.result()
        return self._finish_variant(design, layout, bg, variant_idx, output_path)

    # ── Stages ──

    def _stage_design(self):
        from generation.design_layout_predictor import DesignPredictor
        t0 = time.time()
        log(self.id, "Design: start")
        summary_log(self.id, "Design: start")
        predictor = DesignPredictor(self.client, self.prompts_dir, model=self.design_model)
        design = predictor.predict_design(self._build_sanitized_design_input())
        if not design.get("final_image_prompt"):
            raise ValueError("Design stage failed: no final_image_prompt")
        elapsed = time.time() - t0
        log(self.id, f"Design: done in {elapsed:.1f}s — style_tags: {design.get('style_tags')}")
        log(self.id, f"Design output:\n{json.dumps(design, indent=2)}")
        summary_log(self.id, f"Design: done in {elapsed:.1f}s — {', '.join(design.get('style_tags', []))}")
        return design

    def _stage_layout(self, design_data, variant=None):
        from generation.design_layout_predictor import LayoutPredictor
        t0 = time.time()
        log(self.id, "Layout: start", variant=variant)
        summary_log(self.id, f"Layout: start", variant=variant)
        predictor = LayoutPredictor(self.client, self.prompts_dir, model=self.layout_model)
        elements = predictor.predict_layout(self.poster_input, design_data)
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
        """Build the final image generation prompt from poster data."""
        prompt = poster_data.get("final_image_prompt") or poster_data.get("image_prompt", "A decorative poster background")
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
        negative_prompt = poster_data.get("final_negative_prompt") or None
        t0 = time.time()
        v = f"[v{variant}] " if variant is not None else ""
        log(self.id, f"{v}Image generation: start — {canvas['width']}x{canvas['height']}")
        log(self.id, f"{v}Image prompt: {prompt}")
        summary_log(self.id, f"{v}Image gen: start — {canvas['width']}x{canvas['height']}")
        self.bg_generator.submit_job(
            prompt, width=canvas["width"], height=canvas["height"],
            workflow_path="Flux2-Klein-4B.json", negative_prompt=negative_prompt,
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
            merged = {**poster_data, "elements": vlm["elements"]}
        else:
            merged = poster_data
        typo = self._stage_typography(merged, variant=v)
        text_layer = self._stage_rendering(typo, variant=v)
        t_compose = time.time()
        final = self.composer.compose(bg, text_layer)
        log(self.id, f"Compose: done in {time.time()-t_compose:.1f}s", variant=v)
        vpath = str(output_path).replace(".png", f"_v{variant_idx}.png")
        t_save = time.time()
        path = self._save_poster(final, vpath)
        log(self.id, f"Save: done in {time.time()-t_save:.1f}s → {path}", variant=v)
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
        user_message = prompt + "\n\nCurrent layout:\n" + json.dumps(context, indent=2) + " /no_think"

        response = self.client.generate_with_image(
            user_message, background_image, model=LLM_BASE_MODEL,
            system_prompt="You are a poster art director. Output ONLY valid JSON with elements containing order, bbox, color, and effects fields. No other fields. No other text."
        )
        vlm_output = self.client.parse_json_response(response)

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
        user_message = prompt + "\n\nFont library:\n" + self.font_info + "\n\n" + json.dumps(typo_context, indent=2) + " /no_think"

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
