"""Test font library loading and rendering.

Run from project root:
    python tests/test_fonts.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utilities.start_models import load_env
load_env()

print("=== Font Library ===")
t0 = time.time()
from fonts.font_builder import build_font_library
from utilities.config import FONTS_DIR

library = build_font_library(FONTS_DIR / "font_dir")
print(f"Loaded {len(library)} families in {time.time()-t0:.2f}s")

# Second call should reuse FONTCONFIG_FILE and be fast
t1 = time.time()
library2 = build_font_library(FONTS_DIR / "font_dir")
print(f"Second call: {time.time()-t1:.2f}s")

print("\n=== Pango Layout ===")
t2 = time.time()
import cairo
import gi
gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo
from fonts.font_builder import get_font, make_font_desc

surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 100, 100)
cr = cairo.Context(surface)

font_entry = get_font(library, "Archivo Black", "Regular")
desc = make_font_desc(font_entry, 24, {"weight": "bold", "style": "normal", "variant": "normal"})
layout = PangoCairo.create_layout(cr)
layout.set_font_description(desc)
layout.set_text("Test", -1)
w, h = layout.get_pixel_size()
print(f"Pango layout created in {time.time()-t2:.2f}s — text size: {w}x{h}px")

print("\n=== Render ===")
t3 = time.time()
from rendering.render_cairopango import _load_fonts
lib = _load_fonts()
print(f"render_cairopango._load_fonts(): {len(lib)} families in {time.time()-t3:.2f}s")

print("\nAll OK")
