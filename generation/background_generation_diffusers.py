"""Diffusers-based background generator using FLUX.2-klein-9B.

Drop-in replacement for BackgroundGenerator with the same interface.
Load once (singleton), generate in parallel via batching.
"""
import io
import logging
import os
import torch
from PIL import Image
from diffusers import DiffusionPipeline

logger = logging.getLogger(__name__)

_PIPELINE: "DiffusionPipeline | None" = None
_LOADED_MODEL_ID: str | None = None


def _get_pipeline() -> "DiffusionPipeline":
    from utilities.config import DIFFUSERS_MODEL_ID
    global _PIPELINE, _LOADED_MODEL_ID
    if _PIPELINE is None or _LOADED_MODEL_ID != DIFFUSERS_MODEL_ID:
        logger.info(f"Loading diffusers model: {DIFFUSERS_MODEL_ID}")
        _PIPELINE = DiffusionPipeline.from_pretrained(
            DIFFUSERS_MODEL_ID,
            torch_dtype=torch.bfloat16,
        ).to("cuda")
        _LOADED_MODEL_ID = DIFFUSERS_MODEL_ID
        logger.info(f"Diffusers model loaded: {DIFFUSERS_MODEL_ID}")
    return _PIPELINE


def _pil_to_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


class DiffusersBackgroundGenerator:
    """Generate poster backgrounds using FLUX.2-klein-9B via diffusers.

    Same interface as BackgroundGenerator so pipeline.py can swap between them.

    Single image:
        gen = DiffusersBackgroundGenerator()
        gen.submit_job(prompt, width=1080, height=1350)
        image_bytes = gen.wait_for_completion()

    Batch (preferred for multi-variant — generates all in one forward pass):
        image_bytes_list = DiffusersBackgroundGenerator.generate_batch(
            prompts=["...", "..."],
            width=1080, height=1350,
        )
    """

    def __init__(self):
        self._prompt: str | None = None
        self._negative_prompt: str | None = None
        self._width: int = 1024
        self._height: int = 1024
        self._steps: int = 10

    # ── Single-image interface (matches BackgroundGenerator) ──

    def submit_job(self, description: str, width: int = 1024, height: int = 1024,
                   workflow_path: str | None = None, steps: int = None,
                   negative_prompt: str | None = None) -> str:
        """Store parameters. workflow_path is accepted but ignored."""
        self._prompt = description
        self._negative_prompt = negative_prompt
        self._width = width
        self._height = height
        self._steps = steps if steps is not None else int(os.getenv("DIFFUSERS_NUM_STEPS", "20"))
        return "diffusers"

    def wait_for_completion(self, timeout: int = 600) -> bytes:
        """Run inference synchronously and return PNG bytes."""
        if self._prompt is None:
            raise RuntimeError("No job submitted — call submit_job first")
        results = self.generate_batch(
            prompts=[self._prompt],
            negative_prompts=[self._negative_prompt] if self._negative_prompt else None,
            width=self._width,
            height=self._height,
            steps=self._steps,
        )
        return results[0]

    # ── Batch interface (use this for multi-variant) ──

    @staticmethod
    def generate_batch(
        prompts: list[str],
        negative_prompts: list[str] | None = None,
        width: int = 1024,
        height: int = 1024,
        steps: int = None,
        guidance_scale: float = 3.5,
        on_step: "callable | None" = None,
    ) -> list[bytes]:
        """Generate multiple images in a single batched forward pass.

        Returns a list of PNG bytes, one per prompt, in the same order.
        on_step(step, total): optional callback fired every 5 steps.
        """
        if steps is None:
            steps = int(os.getenv("DIFFUSERS_NUM_STEPS", "20"))
        pipe = _get_pipeline()
        logger.info(
            f"Generating {len(prompts)} image(s) at {width}x{height}, "
            f"{steps} steps, guidance={guidance_scale}"
        )
        for i, p in enumerate(prompts):
            logger.info(f"  Prompt[{i}]: {p[:120]}{'…' if len(p) > 120 else ''}")
        t0 = __import__("time").monotonic()

        def _step_callback(pipe, step, timestep, kwargs):
            if on_step and step % 5 == 0:
                on_step(step, steps)
            return kwargs

        kwargs = dict(
            prompt=prompts,
            height=height,
            width=width,
            guidance_scale=guidance_scale,
            num_inference_steps=steps,
            generator=torch.Generator(device="cpu"),
            callback_on_step_end=_step_callback,
        )
        # FLUX does not support negative prompts — ignored
        images = pipe(**kwargs).images
        elapsed = __import__("time").monotonic() - t0
        logger.info(f"Diffusers generation complete — {len(images)} image(s) in {elapsed:.1f}s")
        return [_pil_to_bytes(img) for img in images]

    def unload_models(self):
        """No-op — model stays loaded for reuse. Call unload_pipeline() to free VRAM."""
        pass


def unload_pipeline():
    """Explicitly free the pipeline from VRAM. Call between training runs if needed."""
    global _PIPELINE
    if _PIPELINE is not None:
        del _PIPELINE
        _PIPELINE = None
        torch.cuda.empty_cache()
