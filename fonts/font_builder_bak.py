from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List
import gi
import json
from pathlib import Path
from typing import Dict, List, Union

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")

import gi
from gi.repository import Pango
# -----------------------------
# Data Model
# -----------------------------

@dataclass
class FontEntry:
    family: str
    style: str
    weight: int
    path: Path


# -----------------------------
# Style Parsing
# -----------------------------

_STYLE_MAP = {
    "thin": ("Thin", 100),
    "extralight": ("ExtraLight", 200),
    "extra_light": ("ExtraLight", 200),
    "light": ("Light", 300),
    "regular": ("Regular", 400),
    "medium": ("Medium", 500),
    "semibold": ("SemiBold", 600),
    "semi_bold": ("SemiBold", 600),
    "bold": ("Bold", 700),
    "extrabold": ("ExtraBold", 800),
    "extra_bold": ("ExtraBold", 800),
    "black": ("Black", 900),
}


def _parse_style_from_filename(filename: str):
    lower = filename.lower()

    for key, (style, weight) in _STYLE_MAP.items():
        if key in lower:
            return style, weight

    return "Regular", 400


# -----------------------------
# Build Font Catalog and/or Library
# -----------------------------

def build_font_catalogue(fonts_dir: str, metadata_file: str, output_file: str):
    """
    Scans font directories and merges with curated metadata.
    
    fonts_dir:     directory of font families (one subdir per family)
    metadata_file: curated JSON with character descriptions
    output_file:   merged output catalogue
    """
    fonts_dir = Path(fonts_dir)
    
    # Load curated metadata — keyed by family name
    metadata = {}
    if Path(metadata_file).exists():
        raw = json.loads(Path(metadata_file).read_text())
        metadata = {entry["family"]: entry for entry in raw}
    
    catalogue = []
    
    for family_dir in sorted(fonts_dir.iterdir()):
        if not family_dir.is_dir():
            continue
        
        family_name = family_dir.name
        font_files = list(family_dir.rglob("*.[to]tf"))
        
        if not font_files:
            continue
        
        # Get curated metadata if it exists
        meta = metadata.get(family_name, {})
        
        entry = {
            "family":    family_name,
            "path":      str(family_dir),
            "files":     [str(f.name) for f in sorted(font_files)],
            "character": meta.get("character", "— no description yet —"),
            "best_for":  meta.get("best_for", []),
            "avoid_for": meta.get("avoid_for", []),
        }
        
        # Flag if no metadata found so you know what needs curating
        if family_name not in metadata:
            entry["needs_curation"] = True
        
        catalogue.append(entry)
    
    Path(output_file).write_text(json.dumps(catalogue, indent=2))
    
    total = len(catalogue)
    curated = sum(1 for e in catalogue if not e.get("needs_curation"))
    print(f"Catalogue built: {total} families, {curated} curated, {total - curated} need descriptions.")
    
    return catalogue

def build_font_library(font_root: Union[str, Path]) -> Dict[str, List[FontEntry]]:
    """Build font library by querying fontconfig for actual font names."""
    import subprocess
    from collections import defaultdict
    
    font_root = Path(font_root).resolve()
    
    if not font_root.exists():
        raise ValueError(f"Font directory does not exist: {font_root}")
    
    # Get fontconfig file path
    fontconfig_file = font_root.parent / "fonts.conf"
    if not fontconfig_file.exists():
        raise ValueError(f"fonts.conf not found at {fontconfig_file}")
    
    print(f"Building font library from fontconfig: {fontconfig_file}")
    
    # Query fontconfig for all fonts
    result = subprocess.run(
        ['fc-list', ':', 'family', 'file', 'style'],
        env={'FONTCONFIG_FILE': str(fontconfig_file)},
        capture_output=True,
        text=True
    )
    
    # Parse results and group by family
    library = defaultdict(list)
    for line in result.stdout.strip().split('\n'):
        if ':' not in line or str(font_root) not in line:
            continue
            
        parts = line.split(':')
        if len(parts) < 3:
            continue
            
        file_path = Path(parts[0].strip())
        family = parts[1].strip().split(',')[0]  # Take first family name
        style = parts[2].strip().split(',')[0] if len(parts) > 2 else "Regular"
        
        # Parse weight from style
        weight = 400
        style_lower = style.lower()
        if 'thin' in style_lower:
            weight = 100
        elif 'light' in style_lower:
            weight = 300
        elif 'medium' in style_lower:
            weight = 500
        elif 'semibold' in style_lower or 'semi bold' in style_lower:
            weight = 600
        elif 'bold' in style_lower:
            weight = 700
        elif 'black' in style_lower or 'heavy' in style_lower:
            weight = 900
        
        library[family].append(
            FontEntry(family=family, style=style, weight=weight, path=file_path)
        )
        print(f"Registered: {family} - {style} ({weight}) at {file_path}")
    
    print(f"Loaded {len(library)} font families from fontconfig")
    return dict(library)

def list_available_families() -> List[str]:
    """List all available font families in the library."""
    font_root = Path(__file__).resolve().parent.parent / "fonts" / "font_dir"
    font_library = build_font_library(font_root)
    return list(font_library.keys())

# -----------------------------
# Font Selection
# -----------------------------

def get_font(library, family: str, style: str = "Regular") -> FontEntry:
    """
    Select best matching font.
    Fallback order:
        1. Exact style
        2. Regular
        3. First available
    """
    # Try exact match first
    if family in library:
        fonts = library[family]
    else:
        # Try with underscores replaced by spaces or vice versa
        alt_family = family.replace(' ', '_') if ' ' in family else family.replace('_', ' ')
        if alt_family in library:
            fonts = library[alt_family]
        else:
            raise ValueError(f"Font family '{family}' not found.")

    for f in fonts:
        if f.style.lower() == style.lower():
            return f

    for f in fonts:
        if f.style.lower() == "regular":
            return f

    return fonts[0]

def make_font_desc(font_entry, size_px, requested_style=None):
    """
    Create Pango font description with synthesized attributes.
    
    requested_style should be a dict with:
        - weight: thin|ultralight|light|normal|medium|semibold|bold|ultrabold|heavy
        - style: normal|italic|oblique
        - stretch: ultra-condensed|extra-condensed|condensed|semi-condensed|normal|semi-expanded|expanded|extra-expanded|ultra-expanded
        - variant: normal|small-caps
    """
    desc = Pango.FontDescription()
    
    # Try to get actual font family name from fontconfig
    # This handles case mismatches between folder name and internal font name
    import gi
    gi.require_version('Fontconfig', '1.0')
    from gi.repository import Fontconfig
    
    pattern = Fontconfig.Pattern.create()
    pattern.add_string(Fontconfig.FC_FILE, str(font_entry.path))
    config = Fontconfig.Config.get_current()
    pattern.substitute(config, Fontconfig.MatchPattern)
    
    # Get the actual family name from the font file
    actual_family = pattern.get_string(Fontconfig.FC_FAMILY, 0)[1]
    if actual_family:
        desc.set_family(actual_family)
        print(f"[FONT] Using actual family name: {actual_family} (from {font_entry.family})")
    else:
        desc.set_family(font_entry.family)
    
    if isinstance(requested_style, dict):
        # Weight
        weight_map = {
            'thin': Pango.Weight.THIN,
            'ultralight': Pango.Weight.ULTRALIGHT,
            'light': Pango.Weight.LIGHT,
            'normal': Pango.Weight.NORMAL,
            'medium': Pango.Weight.MEDIUM,
            'semibold': Pango.Weight.SEMIBOLD,
            'bold': Pango.Weight.BOLD,
            'ultrabold': Pango.Weight.ULTRABOLD,
            'heavy': Pango.Weight.HEAVY,
        }
        weight = requested_style.get('weight', 'normal').lower()
        desc.set_weight(weight_map.get(weight, Pango.Weight.NORMAL))
        
        # Style (slant)
        style_map = {
            'normal': Pango.Style.NORMAL,
            'italic': Pango.Style.ITALIC,
            'oblique': Pango.Style.OBLIQUE,
        }
        style = requested_style.get('style', 'normal').lower()
        desc.set_style(style_map.get(style, Pango.Style.NORMAL))
        
        # Stretch (width)
        stretch_map = {
            'ultra-condensed': Pango.Stretch.ULTRA_CONDENSED,
            'extra-condensed': Pango.Stretch.EXTRA_CONDENSED,
            'condensed': Pango.Stretch.CONDENSED,
            'semi-condensed': Pango.Stretch.SEMI_CONDENSED,
            'normal': Pango.Stretch.NORMAL,
            'semi-expanded': Pango.Stretch.SEMI_EXPANDED,
            'expanded': Pango.Stretch.EXPANDED,
            'extra-expanded': Pango.Stretch.EXTRA_EXPANDED,
            'ultra-expanded': Pango.Stretch.ULTRA_EXPANDED,
        }
        stretch = requested_style.get('stretch', 'normal').lower()
        desc.set_stretch(stretch_map.get(stretch, Pango.Stretch.NORMAL))
        
        # Variant
        variant_map = {
            'normal': Pango.Variant.NORMAL,
            'small-caps': Pango.Variant.SMALL_CAPS,
        }
        variant = requested_style.get('variant', 'normal').lower()
        desc.set_variant(variant_map.get(variant, Pango.Variant.NORMAL))
    else:
        # No style specified, use font's native weight
        desc.set_weight(font_entry.weight)
    
    desc.set_absolute_size(int(size_px) * Pango.SCALE)
    return desc

