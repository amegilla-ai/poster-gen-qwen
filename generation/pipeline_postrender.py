"""Post-render refinement pipeline — render → VLM critique → adjust → re-render"""
import json
import time
from generation.pipeline import Pipeline
from utilities.config import LLM_BASE_MODEL, no_think_suffix
from utilities.logging import log, start_log, summary_log, log_config_with_refine


class PipelinePostRender(Pipeline):
    """Extends Pipeline with a VLM refinement loop after initial render."""

    def __init__(self, *args, refine_iterations=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.refine_iterations = refine_iterations

    def generate(self, output_path="posters/"):
        from concurrent.futures import ThreadPoolExecutor
        t0 = time.time()
        start_log(self.id)
        log_config_with_refine(self.id, self.refine_iterations)
        summary_log(self.id, "Stage 1: Design — generating image prompt & palette")
        self._stage("design")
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

        # VLM analyses background + layout, adjusts colors/bbox before font selection
        self._stage("vlm")
        summary_log(self.id, "Stage 4: VLM analysis — refining bboxes & colours")
        vlm = self._stage_vlm_analysis(poster_data, bg)
        merged = {**poster_data, "elements": vlm["elements"]}
        summary_log(self.id, "Stage 4 done")

        # Typography uses VLM-adjusted layout
        self._stage("typography")
        summary_log(self.id, "Stage 5: Typography — selecting fonts and effects")
        typo = self._stage_typography(merged)

        # Initial render
        self._stage("rendering")
        summary_log(self.id, "Stage 6: Initial render")
        text_layer = self._stage_rendering(typo)
        draft = self.composer.compose(bg, text_layer)

        # Post-render refinement loop — VLM reviews full composed poster
        self._stage("refining")
        summary_log(self.id, "Stage 7: Post-render refinement loop")
        refined = self._refinement_loop(typo, bg, draft, iterations=self.refine_iterations)

        # Final render
        self._stage("rendering")
        summary_log(self.id, "Stage 8: Final render")
        final_text = self._stage_rendering(refined)
        final = self.composer.compose(bg, final_text)
        path = self._save_poster(final, output_path)
        summary_log(self.id, f"Done in {time.time()-t0:.1f}s → {path}")
        return path

    def _refinement_loop(self, layout_data, bg, rendered, iterations=2):
        current_layout = layout_data
        current_render = rendered
        passes_done = 0
        for i in range(iterations):
            updates = self._stage_postrender_vlm(current_layout, current_render)
            if not updates.get("elements"):
                break
            # Check whether any values actually changed vs current state
            upd_by_order = {u.get("order", j): u for j, u in enumerate(updates["elements"])}
            changed = False
            for elem in current_layout["elements"]:
                upd = upd_by_order.get(elem.get("order"))
                if not upd:
                    continue
                for k in ("bbox", "color", "font", "effects", "rotation"):
                    if k in upd and upd[k] != elem.get(k):
                        changed = True
                        break
                if changed:
                    break
            passes_done += 1
            if not changed:
                log(self.id, f"Refinement loop: pass {i+1}/{iterations} — no changes, stopping early")
                summary_log(self.id, f"Refinement: {passes_done} VLM pass(es) — no changes, stopped early")
                break
            log(self.id, f"Refinement loop: pass {i+1}/{iterations} — changes detected, re-rendering")
            current_layout = self._merge_postrender(current_layout, updates)
            text_layer = self._stage_rendering(current_layout)
            current_render = self.composer.compose(bg, text_layer)
        else:
            log(self.id, f"Refinement loop: completed {passes_done} pass(es)")
            summary_log(self.id, f"Refinement: {passes_done} VLM pass(es) — completed")
        return current_layout

    def _stage_postrender_vlm(self, layout_data, rendered_poster):
        prompt = self._load_prompt("5_postrender_vlm_prompt.txt")
        context = {
            "canvas": layout_data["canvas"],
            "elements": layout_data["elements"],
            "palette": layout_data.get("palette") or self.poster_input.get("palette", {}),
        }
        user_message = prompt + "\n\nLayout:\n" + json.dumps(context, indent=2) + no_think_suffix()
        response = self.client.generate_with_image(user_message, rendered_poster, model=LLM_BASE_MODEL)
        try:
            return self.client.parse_json_response(response, stage="postrender-vlm")
        except ValueError:
            # Postrender refinement failing just means no further tweaks this
            # iteration. Return empty so the refinement loop makes a no-op pass.
            return {"elements": []}

    def _merge_postrender(self, base, updates):
        result = dict(base)
        result["elements"] = [dict(e) for e in base["elements"]]
        upd_by_order = {u.get("order", j): u for j, u in enumerate(updates.get("elements", []))}
        for elem in result["elements"]:
            upd = upd_by_order.get(elem.get("order"))
            if not upd:
                continue
            for k in ("bbox", "font", "color", "rotation"):
                if k in upd:
                    elem[k] = upd[k]
            if "effects" in upd:
                upd_effects = upd["effects"]
                if isinstance(upd_effects, dict):
                    elem["effects"] = {k: v for k, v in upd_effects.items() if isinstance(v, dict)}
        return result


    def _finish_variant(self, design, layout, bg, variant_idx, output_path):
        """Post-image steps with post-render refinement loop."""
        poster_data = {**self.poster_input, **design, **layout}
        vlm = self._stage_vlm_analysis(poster_data, bg)
        merged = {**poster_data, "elements": vlm["elements"]}
        typo = self._stage_typography(merged)

        # Initial render
        text_layer = self._stage_rendering(typo)
        draft = self.composer.compose(bg, text_layer)

        # Refinement loop
        refined = self._refinement_loop(typo, bg, draft, iterations=self.refine_iterations)
        final_text = self._stage_rendering(refined)
        final = self.composer.compose(bg, final_text)

        vpath = str(output_path).replace(".png", f"_v{variant_idx}.png")
        return self._save_poster(final, vpath)


def main(poster_input=None, output_path="posters/", on_stage=None, num_variants=1, on_variant_done=None, refine_iterations=1, **kwargs):
    pipe = PipelinePostRender(poster_input=poster_input, on_stage=on_stage, refine_iterations=refine_iterations, **kwargs)
    if num_variants > 1:
        return pipe.generate_batch(num_variants=num_variants, output_path=output_path, on_variant_done=on_variant_done)
    return pipe.generate(output_path)
