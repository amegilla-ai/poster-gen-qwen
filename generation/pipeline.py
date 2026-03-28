"""Amegilla v2 Pipeline — single vLLM, LoRA routing, parallel stages, multi-variant"""
import json
import re
import time
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from utilities.llm_client import LLMClient
from utilities.config import (
    VLLM_BASE_MODEL, LORA_IMAGE_PROMPT, LORA_LAYOUT, LORA_VLM,
    COMFYUI_URL, PROMPTS_DIR, FONTS_DIR,
    DESIGN_TEMPERATURE, TYPOGRAPHY_TEMPERATURE, TYPOGRAPHY_MAX_TOKENS,
    PARALLEL_IMAGE_LAYOUT,
)
from generation.poster_composition import PosterComposer
from generation.background_generation import make_background_generator
from rendering.render_cairopango import render_poster_cairo
from utilities.logging import start_log, log

logger = logging.getLogger(__name__)

# Each variant gets a progressively higher temperature so LoRA 1 explores different
# visual directions from the same input — no extra fields injected into the schema.
VARIANT_TEMPERATURES = [0.7, 0.85, 0.95, 1.0, 1.0]


class Pipeline:
    def __init__(self, poster_input=None, prompts_dir=None, comfyui_url=None, on_stage=None):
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

    def _stage(self, name: str):
        if self._on_stage:
            self._on_stage(name)

    # ── Lazy properties ──

    @property
    def font_library(self):
        if self._font_library is None:
            from fonts.font_builder import build_font_library
            self._font_library = build_font_library(FONTS_DIR / "font_dir")
        return self._font_library

    @property
    def font_info(self):
        if self._font_info is None:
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
            self._font_info = "\n".join(lines)
        return self._font_info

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
        design = self._stage_design()

        # Image gen (ComfyUI) ║ Layout (vLLM) in parallel — independent
        self._stage("image_layout")
        with ThreadPoolExecutor(max_workers=2) as pool:
            img_f = pool.submit(self._stage_image_generation, {**self.poster_input, **design})
            layout_f = pool.submit(self._stage_layout, design)
            bg = img_f.result()
            layout = layout_f.result()

        poster_data = {**self.poster_input, **design, **layout}

        # VLM analyses background + layout before typography
        self._stage("vlm")
        vlm = self._stage_vlm_analysis(poster_data, bg)
        merged = {**poster_data, "elements": vlm["elements"]}

        # Typography uses VLM-adjusted layout
        self._stage("typography")
        typo = self._stage_typography(merged)
        self._stage("rendering")
        text_layer = self._stage_rendering(typo)
        final = self.composer.compose(bg, text_layer)
        path = self._save_poster(final, output_path)
        log(self.id, f"Done in {time.time()-t0:.1f}s")
        return path

    # ── Multi-variant batch ──

    def generate_batch(self, num_variants=3, output_path="posters/", on_variant_done=None):
        start_log(self.id)
        log(self.id, f"Batch: {num_variants} variants")

        # Divergent design stages in parallel (vLLM batches these well)
        self._stage("design")
        with ThreadPoolExecutor(max_workers=num_variants) as pool:
            futures = {pool.submit(self._stage_design_variant, i): i for i in range(num_variants)}
            designs = {}
            for f in as_completed(futures):
                designs[futures[f]] = f.result()

        self._stage("image_layout")

        # Diffusers: batch image gen in one forward pass
        from generation.background_generation_diffusers import DiffusersBackgroundGenerator
        if isinstance(self.bg_generator, DiffusersBackgroundGenerator):
            canvas = self.poster_input.get("canvas", {})
            width = canvas.get("width", 1024)
            height = canvas.get("height", 1024)
            prompts = [self._build_image_prompt({**self.poster_input, **designs[i]}) for i in range(num_variants)]
            negative_prompts = [designs[i].get("final_negative_prompt") or "" for i in range(num_variants)]
            # Only pass negative_prompts if at least one is non-empty
            neg_kwargs = {"negative_prompts": negative_prompts} if any(negative_prompts) else {}

            if PARALLEL_IMAGE_LAYOUT:
                # Run diffusers batch + vLLM layout requests concurrently (experimental)
                log(self.id, f"Diffusers batch + layout in parallel ({num_variants} variants)")
                with ThreadPoolExecutor(max_workers=num_variants + 1) as pool:
                    img_f = pool.submit(DiffusersBackgroundGenerator.generate_batch, prompts, width=width, height=height, **neg_kwargs)
                    layout_futures = {pool.submit(self._stage_layout, designs[i]): i for i in range(num_variants)}
                    bg_list = img_f.result()
                    layouts = {layout_futures[f]: f.result() for f in as_completed(layout_futures)}
            else:
                log(self.id, f"Diffusers batch: {num_variants} images")
                bg_list = DiffusersBackgroundGenerator.generate_batch(prompts, width=width, height=height, **neg_kwargs)
                with ThreadPoolExecutor(max_workers=num_variants) as pool:
                    layout_futures = {pool.submit(self._stage_layout, designs[i]): i for i in range(num_variants)}
                    layouts = {layout_futures[f]: f.result() for f in as_completed(layout_futures)}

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
                        results[idx] = None
            return results

        # ComfyUI: each variant runs its own full pipeline in parallel
        results = {}
        with ThreadPoolExecutor(max_workers=num_variants) as pool:
            futures = {pool.submit(self._generate_single_variant, designs[i], i, output_path): i for i in range(num_variants)}
            for f in as_completed(futures):
                idx = futures[f]
                try:
                    path = f.result()
                    results[idx] = path
                    if on_variant_done:
                        on_variant_done(idx, str(path))
                except Exception as e:
                    logger.error(f"Variant {idx} failed: {e}")
                    results[idx] = None
        return results

    def _stage_design_variant(self, variant_idx):
        temperature = VARIANT_TEMPERATURES[variant_idx % len(VARIANT_TEMPERATURES)]
        from generation.design_layout_predictor import DesignPredictor
        predictor = DesignPredictor(self.client, self.prompts_dir, model=LORA_IMAGE_PROMPT)
        return predictor.predict_design(self._build_sanitized_design_input(), temperature=temperature)

    def _generate_single_variant(self, design, variant_idx, output_path):
        # Image gen (ComfyUI) ║ Layout (vLLM) in parallel — independent
        with ThreadPoolExecutor(max_workers=2) as pool:
            img_f = pool.submit(self._stage_image_generation, {**self.poster_input, **design})
            layout_f = pool.submit(self._stage_layout, design)
            bg = img_f.result()
            layout = layout_f.result()
        return self._finish_variant(design, layout, bg, variant_idx, output_path)

    # ── Stages ──

    def _stage_design(self):
        from generation.design_layout_predictor import DesignPredictor
        predictor = DesignPredictor(self.client, self.prompts_dir, model=LORA_IMAGE_PROMPT)
        design = predictor.predict_design(self._build_sanitized_design_input())
        if not design.get("final_image_prompt"):
            raise ValueError("Design stage failed: no final_image_prompt")
        return design

    def _stage_layout(self, design_data):
        from generation.design_layout_predictor import LayoutPredictor
        predictor = LayoutPredictor(self.client, self.prompts_dir, model=LORA_LAYOUT)
        return {"elements": predictor.predict_layout(self.poster_input, design_data)}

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

    def _stage_image_generation(self, poster_data):
        canvas = poster_data["canvas"]
        prompt = self._build_image_prompt(poster_data)
        negative_prompt = poster_data.get("final_negative_prompt") or None
        log(self.id, f"Image prompt: {prompt}")
        self.bg_generator.submit_job(
            prompt, width=canvas["width"], height=canvas["height"],
            workflow_path="Flux2-Klein-9B.json", negative_prompt=negative_prompt,
        )
        return self.bg_generator.wait_for_completion(timeout=600)

    def _finish_variant(self, design, layout, bg, variant_idx, output_path):
        """Post-image steps shared by diffusers batch path and single-variant path."""
        poster_data = {**self.poster_input, **design, **layout}
        vlm = self._stage_vlm_analysis(poster_data, bg)
        merged = {**poster_data, "elements": vlm["elements"]}
        typo = self._stage_typography(merged)
        text_layer = self._stage_rendering(typo)
        final = self.composer.compose(bg, text_layer)
        vpath = str(output_path).replace(".png", f"_v{variant_idx}.png")
        return self._save_poster(final, vpath)

    def _stage_vlm_analysis(self, layout_data, background_image):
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
        user_message = prompt + "\n\nCurrent layout:\n" + json.dumps(context, indent=2)

        response = self.client.generate_with_image(user_message, background_image, model=VLLM_BASE_MODEL)
        vlm_output = self.client.parse_json_response(response)

        # VLM outputs only order, bbox, color — merge back into full elements
        vlm_by_order = {ve.get("order"): ve for ve in vlm_output.get("elements", [])}
        result = dict(layout_data)
        result["elements"] = [dict(e) for e in layout_data["elements"]]
        for i, elem in enumerate(result["elements"]):
            order = elem.get("order", i)
            ve = vlm_by_order.get(order)
            if ve:
                elem["bbox"] = ve.get("bbox", elem["bbox"])
                elem["color"] = ve.get("color", elem.get("color", [0.0, 0.0, 0.0, 1.0]))
        return result

    def _stage_typography(self, vlm_data):
        from generation.design_layout_predictor import parse_elements_response

        style = self.poster_input.get("style", {})
        ps_raw = style.get("poster_style", [])
        poster_style = ", ".join(ps_raw) if isinstance(ps_raw, list) else str(ps_raw)

        font_style_tags_raw = vlm_data.get("font_style_tags", "")
        # font_style_tags is a string from LoRA 1; guard against list in case of base model fallback
        if isinstance(font_style_tags_raw, list):
            font_style_tags = "; ".join(font_style_tags_raw)
        else:
            font_style_tags = str(font_style_tags_raw)

        # Build clean element list for typography — only fields the font model needs
        typo_elements = [
            {k: e[k] for k in ("order", "text", "role", "bbox", "color", "layout", "rotation",
                                "alignment") if k in e}
            for e in vlm_data.get("elements", [])
        ]
        typo_context = {
            "canvas": vlm_data.get("canvas"),
            "style_tags": vlm_data.get("style_tags", []),
            "font_style_tags": font_style_tags,
            "elements": typo_elements,
        }

        tmpl = self._load_prompt("3_fonts_prompt.txt")
        prompt = tmpl.replace("{poster_style}", poster_style)
        prompt = prompt.replace("{font_style_tags}", font_style_tags)
        user_message = prompt + "\n\nFont library:\n" + self.font_info + "\n\n" + json.dumps(typo_context, indent=2)

        response = self.client.generate(prompt=user_message, model=VLLM_BASE_MODEL,
                                        temperature=TYPOGRAPHY_TEMPERATURE, max_tokens=TYPOGRAPHY_MAX_TOKENS)
        parsed = parse_elements_response(response)
        font_by_order = {p.get("order", i): p.get("font") for i, p in enumerate(parsed) if p.get("font")}
        result = dict(vlm_data)
        result["elements"] = [dict(e) for e in vlm_data["elements"]]
        for elem in result["elements"]:
            font = font_by_order.get(elem.get("order"))
            if font:
                elem["font"] = font
        return result

    def _stage_rendering(self, typography_data):
        canvas = typography_data.get("canvas", {})
        poster_data = [{"size": (canvas.get("width", 600), canvas.get("height", 600)),
                        "content": typography_data,
                        "image": f"{typography_data.get('poster_id','output')}.png"}]
        return render_poster_cairo(poster_data, output_prefix="rendered", normalized_size=1000,
                                   output_dir="rendered/", show_bboxes=False, bbox_color=(1, 0, 0), bbox_line_width=2)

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


def main(poster_input=None, output_path="posters/", num_variants=1, on_stage=None, on_variant_done=None):
    pipe = Pipeline(poster_input=poster_input, on_stage=on_stage)
    if num_variants > 1:
        return pipe.generate_batch(num_variants=num_variants, output_path=output_path, on_variant_done=on_variant_done)
    return pipe.generate(output_path=output_path)
