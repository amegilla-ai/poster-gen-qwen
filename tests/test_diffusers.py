#!/usr/bin/env python3
"""Quick test of diffusers image generation.

Run from project root:
    python tests/test_diffusers.py
"""
import sys
import os
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load env
from utilities.start_models import load_env
load_env()

from utilities.config import IMAGE_BACKEND, DIFFUSERS_MODEL_ID

logger.info(f"IMAGE_BACKEND = {IMAGE_BACKEND}")
logger.info(f"DIFFUSERS_MODEL_ID = {DIFFUSERS_MODEL_ID}")

from generation.background_generation_diffusers import DiffusersBackgroundGenerator

gen = DiffusersBackgroundGenerator()

logger.info("Submitting job...")
gen.submit_job(
    description="A vibrant abstract poster background with flowing geometric shapes",
    width=512,
    height=512,
    steps=4,  # schnell-style: minimal steps for quick test
)

logger.info("Waiting for completion...")
result = gen.wait_for_completion()

out_path = "/home/haidij/Projects/poster-gen-qwen/tests/test_diffusers_output.png"
with open(out_path, "wb") as f:
    f.write(result)

logger.info(f"Success! Image saved to {out_path} ({len(result)} bytes)")
