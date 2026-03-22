#!/usr/bin/env python3
import sys
sys.path.insert(0, '/mnt/c/Users/jenkinhj/downloads/posters-llm-main')

from font_builder import build_font_library, get_font, make_font_desc
from pathlib import Path

# Load library
font_root = Path('/home/haidij/Projects/postersllm/fonts/font_dir')
library = build_font_library(font_root)

# Test Archivo lookup
print("\n=== Testing Archivo ===")
try:
    font_entry = get_font(library, "Archivo", "Regular")
    print(f"✓ Found: {font_entry.family} at {font_entry.path}")
    
    # Test what Pango will see
    desc = make_font_desc(font_entry, 48, {"weight": "normal", "style": "normal", "stretch": "normal", "variant": "normal"})
    print(f"✓ Pango description: {desc.to_string()}")
    
except Exception as e:
    print(f"✗ Error: {e}")

# Test case variations
print("\n=== Testing case variations ===")
for name in ["archivo", "ARCHIVO", "Archivo"]:
    try:
        font_entry = get_font(library, name, "Regular")
        print(f"✓ '{name}' → {font_entry.family}")
    except Exception as e:
        print(f"✗ '{name}' → {e}")
