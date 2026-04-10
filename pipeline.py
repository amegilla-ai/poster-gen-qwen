"""Amegilla v2 Pipeline — single vLLM, LoRA routing, parallel stages, multi-variant"""
import json
import re
import time
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from utilities.llm_client import LLMClient
from utilities.config import (
    VLLM_BASE_MODEL, LORA_IMAGE_PROMPT, LORA_LAYOUT,
    COMFYUI_URL, PROMPTS_DIR, FONTS_DIR,
    DESIGN_TEMPERATURE, TYPOGRAPHY_TEMPERATURE, TYPOGRAPHY_MAX_TOKENS,
)
from generation.poster_composition import PosterComposer
from generation.background_generation import BackgroundGenerator
from rendering.render_cairopango import render_poster_cairo
from utilities.logging import start_log, log

logger = logging.getLogger(__name__)

VARIANT_INSTRUCTIONS = [
    "",
    "Push for a bolder, more dramatic visual direction with high contrast.",
    "Explore a softer, more elegant approach with subtle tonal shifts.",
    "Try an unconventional, experimental layout that breaks expectations.",
    "Emphasise whitespace and minimalism — let the design breathe.",
]


class Pipeline:
    def __init__(self, poster_input=None, prompts_dir=None, comfyui_url=None):
        self.client = LLMClient()
        self.composer = PosterComposer()
        self.prompts_dir = Path(prompts_dir or PROMPTS_DIR)
        self.poster_input = poster_input or {}
        self.id = self.poster_input.get("poster_id", "unknown")
        self.comfyui_url = comfyui_url or COMFYUI_URL
        self.bg_generator = BackgroundGenerator(comfyui_url=self.comfyui_url)
        self._prompt_cache = {}
        self._font_library = None
        self._font_info = None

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

        design = self._stage_design()
        layout = self._stage_layout(design)
        poster_data = {**self.poster_input, **design, **layout}

        # Image gen ║ Typography in parallel
        with ThreadPoolExecutor(max_workers=2) as pool:
            img_f = pool.submit(self._stage_image_generation, poster_data)
            typo_f = pool.submit(self._stage_typography, poster_data)
            bg = img_f.result()
            typo = typo_f.result()

        vlm = self._stage_vlm_analysis(typo, bg)
        text_layer = self._stage_rendering(vlm)
        final = self.composer.compose(bg, text_layer)
        path = self._save_poster(final, output_path)
        log(self.id, f"Done in {time.time()-t0:.1f}s")
        return path

    # ── Multi-variant batch ──

    def generate_batch(self, num_variants=3, output_path="posters/"):
        start_log(self.id)
        log(self.id, f"Batch: {num_variants} variants")

        # Divergent design stages in parallel
        with ThreadPoolExecutor(max_workers=min(num_variants, 5)) as pool:
            futures = {pool.submit(self._stage_design_variant, i): i for i in range(num_variants)}
            designs = {}
            for f in as_completed(futures):
                designs[futures[f]] = f.result()

        # Each variant completes pipeline in parallel
        results = {}
        with ThreadPoolExecutor(max_workers=min(num_variants, 5)) as pool:
            futures = {pool.submit(self._generate_single_variant, designs[i], i, output_path): i for i in range(num_variants)}
            for f in as_completed(futures):
                idx = futures[f]
                try:
                    results[idx] = f.result()
                except Exception as e:
                    logger.error(f"Variant {idx} failed: {e}")
                    results[idx] = None
        return results

    def _stage_design_variant(self, variant_idx):
        instruction = VARIANT_INSTRUCTIONS[variant_idx % len(VARIANT_INSTRUCTIONS)]
        temperature = min(DESIGN_TEMPERATURE + variant_idx * 0.05, 1.0)
        from generation.design_layout_predictor import DesignPredictor
        predictor = DesignPredictor(self.client, self.prompts_dir, model=LORA_IMAGE_PROMPT)
        sanitized = self._build_sanitized_design_input()
        if instruction:
            sanitized["variant_instruction"] = instruction
        return predictor.predict_design(sanitized, temperature=temperature)

    def _generate_single_variant(self, design, variant_idx, output_path):
        layout = self._stage_layout(design)
        poster_data = {**self.poster_input, **design, **layout}

        with ThreadPoolExecutor(max_workers=2) as pool:
            img_f = pool.submit(self._stage_image_generation, poster_data)
            typo_f = pool.submit(self._stage_typography, poster_data)
            bg = img_f.result()
            typo = typo_f.result()

        vlm = self._stage_vlm_analysis(typo, bg)
        text_layer = self._stage_rendering(vlm)
        final = self.composer.compose(bg, text_layer)
        vpath = str(output_path).replace(".png", f"_v{variant_idx}.png")
        return self._save_poster(final, vpath)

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

    def _stage_image_generation(self, poster_data):
        canvas = poster_data["canvas"]
        prompt = poster_data.get("final_image_prompt") or poster_data.get("image_prompt", "A decorative poster background")

        if poster_data.get("palette"):
            parts = []
            for _key, v in poster_data["palette"].items():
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
        log(self.id, f"Image prompt: {prompt}")

        self.bg_generator.submit_job(prompt, width=canvas["width"], height=canvas["height"], workflow_path="Flux2-Klein-9B.json")
        return self.bg_generator.wait_for_completion(timeout=600)

    def _stage_vlm_analysis(self, layout_data, background_image):
        prompt = self._load_prompt("4_vlm_analysis_prompt.txt")
        context = {"canvas": layout_data["canvas"], "elements": layout_data["elements"], "palette": layout_data.get("palette", {})}
        user_message = prompt + "\n\nCurrent layout:\n" + json.dumps(context, indent=2)

        response = self.client.generate_with_image(user_message, background_image)
        vlm_output = self.client.parse_json_response(response)

        result = dict(layout_data)
        for i, elem in enumerate(result["elements"]):
            if i < len(vlm_output.get("elements", [])):
                ve = vlm_output["elements"][i]
                elem["bbox"] = ve.get("bbox", elem["bbox"])
                elem["color"] = ve.get("color", elem["color"])
                for opt in ("text_background", "effects"):
                    if opt in ve:
                        elem[opt] = ve[opt]
                    elif opt in elem:
                        del elem[opt]
        return result

    def _stage_typography(self, vlm_data):
        from generation.design_layout_predictor import parse_elements_response

        style = self.poster_input.get("style", {})
        ps_raw = style.get("poster_style", ["modern"])
        poster_style = ps_raw[0] if isinstance(ps_raw, list) and ps_raw else str(ps_raw)
        design_ctx = style.get("design_context", "")
        typo_match = re.search(r"Typography Requirements:\s*(.+?)(?:\n[A-Z]|$)", design_ctx, re.DOTALL)
        typo_ctx = typo_match.group(1).strip() if typo_match else ""

        tmpl = self._load_prompt("3_fonts_prompt.txt")
        prompt = tmpl.replace("{poster_style}", poster_style)
        prompt = prompt.replace("{design_context_typography}", typo_ctx)
        prompt = prompt.replace("{font_style_tags}", vlm_data.get("font_style_tags", "") if isinstance(vlm_data.get("font_style_tags"), str) else ", ".join(vlm_data.get("font_style_tags", [])))
        prompt = prompt.replace("{mood}", vlm_data.get("mood", ""))
        user_message = prompt + "\n\nFont library:\n" + self.font_info + "\n\n" + json.dumps(vlm_data, indent=2)

        response = self.client.generate(prompt=user_message, model=VLLM_BASE_MODEL,
                                        temperature=TYPOGRAPHY_TEMPERATURE, max_tokens=TYPOGRAPHY_MAX_TOKENS)
        parsed = parse_elements_response(response)
        result = dict(vlm_data)
        for i, elem in enumerate(result["elements"]):
            if i < len(parsed):
                elem["font"] = parsed[i].get("font", {})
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

    def _summarize_typography(self, elements, style_context=""):
        desc = {"headline": "dominant display text", "subheading": "secondary display text",
                "body": "supporting information text", "tagline": "closing call-to-action text"}
        parts = [f"{desc.get(e.get('role','text'), e.get('role','text'))} ({e.get('role','text')}): "
                 f"{e.get('word_count','?')} words, {e.get('lines',1)} line(s), ~{e.get('chars_count','?')} chars"
                 for e in elements]
        result = "Layout contains: " + "; ".join(parts) + "."
        if style_context:
            lower = style_context.lower()
            for kws, tone in [
                (["gothic","dark","horror"], "gothic dark"),
                (["playful","fun","children"], "playful, approachable"),
                (["elegant","luxury","premium"], "elegant, refined"),
                (["bold","strong","power"], "bold, impactful"),
            ]:
                if any(k in lower for k in kws):
                    result += f" Typographic tone: {tone}."
                    break
        return result

    def _build_sanitized_design_input(self):
        style = self.poster_input.get("style", {})
        return {
            "canvas_width": self.poster_input.get("canvas", {}).get("width", 1080),
            "canvas_height": self.poster_input.get("canvas", {}).get("height", 1350),
            "orientation": self.poster_input.get("canvas", {}).get("orientation", "portrait"),
            "user_subject": self.poster_input.get("background_description", ""),
            "design_brief": self._sanitize_design_brief(style.get("design_context", "")),
            "typography_requirements": self._summarize_typography(
                self.poster_input.get("elements", []), style.get("design_context", "")),
        }


def main(poster_input=None, output_path="posters/", num_variants=1):
    pipe = Pipeline(poster_input=poster_input)
    if num_variants > 1:
        return pipe.generate_batch(num_variants=num_variants, output_path=output_path)
    return pipe.generate(output_path=output_path)
