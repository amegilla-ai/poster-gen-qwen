"""Post-render refinement pipeline — render → VLM critique → adjust → re-render"""
import json
import base64
from generation.pipeline import Pipeline
from utilities.logging import log


class PipelinePostRender(Pipeline):
    """Extends Pipeline with a VLM refinement loop after initial render."""

    def generate(self, output_path="posters/"):
        from utilities.logging import log
        from concurrent.futures import ThreadPoolExecutor

        design = self._stage_design()
        layout = self._stage_layout(design)
        poster_data = {**self.poster_input, **design, **layout}

        with ThreadPoolExecutor(max_workers=2) as pool:
            img_f = pool.submit(self._stage_image_generation, poster_data)
            typo_f = pool.submit(self._stage_typography, poster_data)
            bg = img_f.result()
            typo = typo_f.result()

        # Initial render
        text_layer = self._stage_rendering(typo)
        draft = self.composer.compose(bg, text_layer)

        # Refinement loop
        refined = self._refinement_loop(typo, bg, draft, iterations=2)

        # Final render
        final_text = self._stage_rendering(refined)
        final = self.composer.compose(bg, final_text)
        return self._save_poster(final, output_path)

    def _refinement_loop(self, layout_data, bg, rendered, iterations=2):
        current_layout = layout_data
        current_render = rendered
        for i in range(iterations):
            updates = self._stage_postrender_vlm(current_layout, current_render)
            current_layout = self._merge_postrender(current_layout, updates)
            text_layer = self._stage_rendering(current_layout)
            current_render = self.composer.compose(bg, text_layer)
        return current_layout

    def _stage_postrender_vlm(self, layout_data, rendered_poster):
        prompt = self._load_prompt("5_postrender_vlm_prompt.txt")
        context = {"canvas": layout_data["canvas"], "elements": layout_data["elements"]}
        user_message = prompt + "\n\nLayout:\n" + json.dumps(context, indent=2)
        response = self.client.generate_with_image(user_message, rendered_poster)
        return self.client.parse_json_response(response)

    def _merge_postrender(self, base, updates):
        result = dict(base)
        for i, elem in enumerate(result["elements"]):
            if i >= len(updates.get("elements", [])):
                continue
            upd = updates["elements"][i]
            for k in ("bbox", "font", "effects", "color", "rotation", "text_background"):
                if k in upd:
                    elem[k] = upd[k]
        return result


def main(poster_input=None, output_path="posters/", **kwargs):
    pipe = PipelinePostRender(poster_input=poster_input, **kwargs)
    return pipe.generate(output_path)
