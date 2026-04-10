"""Diffusers-based background generator.

Drop-in replacement for BackgroundGenerator with the same interface.
Load once (singleton), generate in parallel via batching.

Loading modes (set via env vars):
  DIFFUSERS_MODEL_ID              - HF repo for full pipeline (BF16)
  DIFFUSERS_FP8_TRANSFORMER_REPO  - if set, swaps transformer with FP8 static weights
                                    from Photoroom/FLUX.2-klein-4b-fp8-diffusers
                                    (requires torchao)
"""
import io
import logging
import os
import torch
from PIL import Image
from diffusers import DiffusionPipeline

_KLEIN_MODEL_IDS = {
    "black-forest-labs/FLUX.2-klein-4B",
    "black-forest-labs/FLUX.2-klein-9B",
    "Photoroom/FLUX.2-klein-4b-fp8-diffusers",
}

def _is_klein(model_id: str) -> bool:
    return any(k.lower() in model_id.lower() for k in ("klein",))

logger = logging.getLogger(__name__)

_PIPELINE: "DiffusionPipeline | None" = None
_LOADED_MODEL_ID: str | None = None
_LOADED_FP8_REPO: str | None = None


def _load_fp8_transformer(fp8_repo: str, base_model_id: str):
    """Load FP8 static transformer from Photoroom-style repo using torchao."""
    from torchao.quantization import quantize_, PerTensor, Float8StaticActivationFloat8WeightConfig
    try:
        from torchao.quantization import FqnToConfig
    except ImportError:
        from torchao.quantization import ModuleFqnToConfig as FqnToConfig
    from diffusers import FluxTransformer2DModel
    from huggingface_hub import hf_hub_download
    import torch.nn as nn

    # Ensure HF cache is found even if env vars aren't inherited
    hf_cache = os.path.expanduser("~/.cache/huggingface/hub")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", hf_cache)
    os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

    logger.info(f"Loading FP8 transformer from {fp8_repo}")

    # Use the BF16 transformer from the FP8 repo as the base structure
    # (Photoroom repo includes transformer_bf16/ with matching architecture)
    transformer = FluxTransformer2DModel.from_pretrained(
        fp8_repo, subfolder="transformer_bf16", torch_dtype=torch.bfloat16,
        cache_dir=hf_cache,
    )

    ckpt_path = hf_hub_download(fp8_repo, filename="transformer_fp8_static/model_fp8_static.pt", cache_dir=hf_cache)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if not all(k in ckpt for k in ("state_dict", "act_scales", "fp8_dtype")):
        raise ValueError(f"FP8 checkpoint missing required keys: {list(ckpt.keys())}")

    dtype_str = str(ckpt["fp8_dtype"])
    fp8_dtype = torch.float8_e4m3fn if "e4m3fn" in dtype_str else torch.float8_e5m2

    act_scales_raw = {
        k: v.detach().to(torch.float32).reshape(-1)[0] if torch.is_tensor(v)
        else torch.tensor(float(v), dtype=torch.float32)
        for k, v in ckpt["act_scales"].items()
    }

    transformer.eval().to("cuda")
    linear_fqns = [fqn for fqn, m in transformer.named_modules() if isinstance(m, nn.Linear)]
    linear_set = set(linear_fqns)

    # Auto-fix FQN prefix mismatch
    candidates = [
        act_scales_raw,
        {k[6:]: v for k, v in act_scales_raw.items() if k.startswith("model.")},
        {("model." + k): v for k, v in act_scales_raw.items()},
    ]
    act_scales = max(candidates, key=lambda d: sum(1 for k in d if k in linear_set))

    fqn_to_cfg = {
        fqn: Float8StaticActivationFloat8WeightConfig(
            scale=act_scales[fqn],
            activation_dtype=fp8_dtype,
            weight_dtype=fp8_dtype,
            granularity=PerTensor(),
        )
        for fqn in linear_fqns if fqn in act_scales
    }
    if not fqn_to_cfg:
        raise RuntimeError("No Linear layers matched FP8 activation scales.")

    try:
        cfg = FqnToConfig(fqn_to_config=fqn_to_cfg)
    except TypeError:
        cfg = FqnToConfig(fqn_to_cfg)

    quantize_(transformer, cfg, filter_fn=None, device="cuda")
    transformer.load_state_dict(ckpt["state_dict"], strict=True, assign=True)
    logger.info("FP8 transformer loaded OK")
    return transformer


def _get_pipeline() -> "DiffusionPipeline":
    from utilities.config import DIFFUSERS_MODEL_ID, DIFFUSERS_FP8_TRANSFORMER_REPO
    global _PIPELINE, _LOADED_MODEL_ID, _LOADED_FP8_REPO

    if (_PIPELINE is not None
            and _LOADED_MODEL_ID == DIFFUSERS_MODEL_ID
            and _LOADED_FP8_REPO == DIFFUSERS_FP8_TRANSFORMER_REPO):
        return _PIPELINE

    logger.info(f"Loading diffusers pipeline: {DIFFUSERS_MODEL_ID}")

    hf_cache = os.path.expanduser("~/.cache/huggingface/hub")
    pipeline_cls = DiffusionPipeline
    if _is_klein(DIFFUSERS_MODEL_ID):
        from diffusers import Flux2KleinPipeline
        pipeline_cls = Flux2KleinPipeline
        logger.info("Using Flux2KleinPipeline")

    if DIFFUSERS_FP8_TRANSFORMER_REPO:
        transformer = _load_fp8_transformer(DIFFUSERS_FP8_TRANSFORMER_REPO, DIFFUSERS_MODEL_ID)
        _PIPELINE = pipeline_cls.from_pretrained(
            DIFFUSERS_MODEL_ID,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
            cache_dir=hf_cache,
        ).to("cuda")
        logger.info(f"Pipeline loaded with FP8 transformer from {DIFFUSERS_FP8_TRANSFORMER_REPO}")
    else:
        _PIPELINE = pipeline_cls.from_pretrained(
            DIFFUSERS_MODEL_ID,
            torch_dtype=torch.bfloat16,
            cache_dir=hf_cache,
        ).to("cuda")
        logger.info(f"Pipeline loaded (BF16): {DIFFUSERS_MODEL_ID}")

    _LOADED_MODEL_ID = DIFFUSERS_MODEL_ID
    _LOADED_FP8_REPO = DIFFUSERS_FP8_TRANSFORMER_REPO
    return _PIPELINE


def _pil_to_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


class DiffusersBackgroundGenerator:
    """Generate poster backgrounds using a FLUX pipeline via diffusers.

    Same interface as BackgroundGenerator so pipeline.py can swap between them.

    Single image:
        gen = DiffusersBackgroundGenerator()
        gen.submit_job(prompt, width=1080, height=1350)
        image_bytes = gen.wait_for_completion()

    Batch (preferred for multi-variant - generates all in one forward pass):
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
            raise RuntimeError("No job submitted - call submit_job first")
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
            logger.info(f"  Prompt[{i}]: {p[:120]}{'...' if len(p) > 120 else ''}")
        t0 = __import__("time").monotonic()

        def _step_callback(pipe, step, timestep, kwargs):
            if on_step and step % 5 == 0:
                on_step(step, steps)
            return kwargs

        from utilities.config import DIFFUSERS_MODEL_ID
        kwargs = dict(
            prompt=prompts,
            height=height,
            width=width,
            guidance_scale=guidance_scale,
            num_inference_steps=steps,
            generator=torch.Generator(device="cpu"),
            callback_on_step_end=_step_callback,
        )
        if _is_klein(DIFFUSERS_MODEL_ID):
            blank = Image.new("RGB", (width, height), (0, 0, 0))
            kwargs["image"] = [blank] * len(prompts)
            kwargs["guidance_scale"] = 1.0
        images = pipe(**kwargs).images
        elapsed = __import__("time").monotonic() - t0
        logger.info(f"Diffusers generation complete - {len(images)} image(s) in {elapsed:.1f}s")
        return [_pil_to_bytes(img) for img in images]

    def unload_models(self):
        pass


def unload_pipeline():
    """Explicitly free the pipeline from VRAM."""
    global _PIPELINE
    if _PIPELINE is not None:
        del _PIPELINE
        _PIPELINE = None
        torch.cuda.empty_cache()
