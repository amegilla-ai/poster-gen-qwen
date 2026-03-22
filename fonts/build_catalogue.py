#!/usr/bin/env python3
"""
Build font catalogue from font files + curated metadata
Run this when you add/update fonts
"""
from pathlib import Path
from font_builder import build_font_catalogue

if __name__ == '__main__':
    fonts_dir = Path(__file__).parent / 'font_dir'
    metadata_file = Path(__file__).parent / 'font_metadata.json'
    output_file = Path(__file__).parent / 'font_catalogue.json'
    
    print(f"Building font catalogue...")
    print(f"  Fonts dir: {fonts_dir}")
    print(f"  Metadata: {metadata_file}")
    print(f"  Output: {output_file}")
    
    build_font_catalogue(
        fonts_dir=str(fonts_dir),
        metadata_file=str(metadata_file),
        output_file=str(output_file)
    )
    
    print(f"\n✓ Catalogue built: {output_file}")
