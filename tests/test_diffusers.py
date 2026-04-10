#!/usr/bin/env python3
"""Quick test of diffusers image generation.

Run from project root:
    python tests/test_diffusers.py          # single image
    python tests/test_diffusers.py --batch  # 3-image batch (tests new batching path)
"""
import sys
import os
import argparse
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utilities.start_models import load_env
load_env()

from utilities.config import IMAGE_BACKEND, DIFFUSERS_MODEL_ID

logger.info(f"IMAGE_BACKEND = {IMAGE_BACKEND}")
logger.info(f"DIFFUSERS_MODEL_ID = {DIFFUSERS_MODEL_ID}")

parser = argparse.ArgumentParser()
parser.add_argument("--batch", action="store_true", help="Test batched multi-prompt generation")
parser.add_argument("--size", type=int, default=512, help="Image size (square, default 512)")
parser.add_argument("--steps", type=int, default=4, help="Inference steps (default 4)")
args = parser.parse_args()

from generation.background_generation_diffusers import DiffusersBackgroundGenerator

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

if args.batch:
    prompts = [
        "Neon-lit Tokyo street at night, rain-soaked pavement reflections, cyberpunk atmosphere, deep blues and magentas",
        "Minimalist Scandinavian landscape, snow-covered pine forest, pale winter light, muted greys and whites",
        "Abstract expressionist oil painting, bold gestural brushstrokes, burnt oranges and deep reds, textured canvas",
    ]
    logger.info(f"Batch test: {len(prompts)} prompts at {args.size}x{args.size}, {args.steps} steps")

    def on_step(step, total):
        logger.info(f"  step {step}/{total}")

    import time
    t0 = time.time()
    results = DiffusersBackgroundGenerator.generate_batch(
        prompts=prompts,
        width=args.size,
        height=args.size,
        steps=args.steps,
        on_step=on_step,
    )
    elapsed = time.time() - t0
    logger.info(f"Batch done in {elapsed:.1f}s — {len(results)} images")

    for i, img_bytes in enumerate(results):
        out_path = os.path.join(OUT_DIR, f"test_diffusers_batch_{i}.png")
        with open(out_path, "wb") as f:
            f.write(img_bytes)
        logger.info(f"  [{i}] saved {out_path} ({len(img_bytes)} bytes)")

else:
    gen = DiffusersBackgroundGenerator()
    logger.info(f"Single image test: {args.size}x{args.size}, {args.steps} steps")
    gen.submit_job(
        description="A vibrant abstract poster background with flowing geometric shapes",
        width=args.size,
        height=args.size,
        steps=args.steps,
    )
    result = gen.wait_for_completion()
    out_path = os.path.join(OUT_DIR, "test_diffusers_output.png")
    with open(out_path, "wb") as f:
        f.write(result)
    logger.info(f"Saved {out_path} ({len(result)} bytes)")
