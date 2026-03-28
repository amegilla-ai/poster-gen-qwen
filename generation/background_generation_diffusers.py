"""Diffusers-based background generator using FLUX.2-klein-9B.

Drop-in replacement for BackgroundGenerator with the same interface.
Load once (singleton), generate in parallel via batching.
"""
import io
import torch
from PIL import Image
from diffusers import Flux2KleinPipeline

_PIPELINE: "Flux2KleinPipeline | None" = None
_MODEL_ID = "black-forest-labs/FLUX.2-klein-9B"


def _get_pipeline() -> "Flux2KleinPipeline":
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = Flux2KleinPipeline.from_pretrained(
            _MODEL_ID,
            torch_dtype=torch.bfloat16,
        )
        _PIPELINE = _PIPELINE.to("cuda")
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
        self._steps: int = 20

    # ── Single-image interface (matches BackgroundGenerator) ──

    def submit_job(self, description: str, width: int = 1024, height: int = 1024,
                   workflow_path: str | None = None, steps: int = 20,
                   negative_prompt: str | None = None) -> str:
        """Store parameters. workflow_path is accepted but ignored."""
        self._prompt = description
        self._negative_prompt = negative_prompt
        self._width = width
        self._height = height
        self._steps = steps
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
        steps: int = 20,
        guidance_scale: float = 3.5,
    ) -> list[bytes]:
        """Generate multiple images in a single batched forward pass.

        Returns a list of PNG bytes, one per prompt, in the same order.
        Much faster than N sequential calls for multi-variant generation.
        """
        pipe = _get_pipeline()
        kwargs = dict(
            prompt=prompts,
            height=height,
            width=width,
            guidance_scale=guidance_scale,
            num_inference_steps=steps,
            generator=torch.Generator(device="cuda"),
        )
        if negative_prompts:
            kwargs["negative_prompt"] = negative_prompts
        images = pipe(**kwargs).images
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
