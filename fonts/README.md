# Font Matching System

LLM-based typography analysis and font matching for poster generation.

## Overview

The font matching system analyzes typography descriptions from extracted layouts and matches them to actual font files using LLM reasoning.

**Key Features:**
- Analyzes typography descriptions in natural language
- Considers era, style, and design movement
- Matches to available font library
- Selects appropriate weights and styles

## Quick Start

```python
from fonts.visual_font_matcher import VisualFontMatcher
from utilities.llm_client_multi import LLMClient

# Initialize
llm = LLMClient("http://127.0.0.1:8004", model_type="reasoning")
matcher = VisualFontMatcher(llm, "fonts/font_library_augmented.json")

# Match fonts for layout
layout_with_fonts = matcher.match_fonts(layout)
```

## How It Works

### 1. Input Analysis

Extracts typography information from layout JSON:

```json
{
  "typography_overview": {
    "overall_style": "Strong geometric hierarchy",
    "dominant_characteristics": ["geometric_sans", "display"],
    "historical_reference": "Swiss International style"
  },
  "elements": [
    {
      "typography": {
        "role": "headline",
        "classification": "sans",
        "weight": "bold",
        "visual_description": "Bold geometric sans with tight spacing"
      }
    }
  ]
}
```

### 2. Context Building

Gathers design context:
- Era (1920s, 1960s, contemporary, etc.)
- Style (art deco, minimalist, psychedelic)
- Movement (bauhaus, swiss, pop art)
- Artist/designer (if known)

### 3. LLM Matching

Sends to reasoning LLM with:
- Typography descriptions
- Design context
- Available font library
- Matching rules

### 4. Font Assignment

LLM returns font family matches:

```json
{
  "headline_main": {"family": "BebasNeue"},
  "subhead_01": {"family": "Oswald"},
  "body_text": {"family": "Inter"}
}
```

### 5. File Resolution

System resolves to actual font files:

```json
{
  "font": {
    "family": "BebasNeue",
    "file": "BebasNeue-Bold.ttf",
    "size": 96,
    "color": "#FFFFFF"
  }
}
```

## Font Library

### Structure

**File**: `fonts/font_library_augmented.json`

```json
{
  "BebasNeue": {
    "description": "Bold condensed display font, geometric and impactful",
    "style": "sans-serif",
    "era": "modern",
    "characteristics": ["condensed", "bold", "geometric", "display"],
    "available_weights": ["Regular", "Bold"],
    "files": {
      "Regular": "BebasNeue-Regular.ttf",
      "Bold": "BebasNeue-Bold.ttf"
    }
  },
  "PlayfairDisplay": {
    "description": "Elegant high-contrast serif, transitional style",
    "style": "serif",
    "era": "classical",
    "characteristics": ["elegant", "high-contrast", "transitional"],
    "available_weights": ["Regular", "Bold", "Italic"],
    "files": {
      "Regular": "PlayfairDisplay-Regular.ttf",
      "Bold": "PlayfairDisplay-Bold.ttf",
      "Italic": "PlayfairDisplay-Italic.ttf"
    }
  }
}
```

### Adding Fonts

1. **Add font files** to `fonts/` directory

2. **Update library JSON**:
```json
{
  "YourFont": {
    "description": "Detailed description for LLM matching",
    "style": "sans-serif|serif|display|script",
    "era": "vintage|modern|contemporary",
    "characteristics": ["bold", "geometric", "elegant"],
    "available_weights": ["Regular", "Bold"],
    "files": {
      "Regular": "YourFont-Regular.ttf",
      "Bold": "YourFont-Bold.ttf"
    }
  }
}
```

3. **Test matching**:
```bash
python -m fonts.visual_font_matcher
```

## Matching Prompt

**File**: `prompts/font_matching.txt`

The matching prompt guides the LLM:

```
You are a typography expert matching poster text to available fonts.

POSTER CONTEXT:
- Era: {era}
- Style: {style}
- Movement: {movement}

AVAILABLE FONTS:
{font_list}

TEXT ELEMENTS:
{elements_list}

TASK: Match each element to the BEST font family.

RULES:
1. Match era (1960s poster → 1960s-style fonts)
2. Match classification (serif → serif fonts)
3. Match visual description
4. Match role (headline → display fonts)
5. ONLY use listed families
```

## Matching Rules

### Era Matching

- **1920s-1930s**: Art deco, geometric sans, bold serifs
- **1950s-1960s**: Mid-century modern, clean sans, script
- **1960s-1970s**: Psychedelic, organic, experimental
- **1980s**: Bold, geometric, high contrast
- **Contemporary**: Clean, minimal, versatile

### Classification Matching

- **Sans**: Geometric, grotesque, humanist sans-serif fonts
- **Serif**: Transitional, modern, slab serif fonts
- **Display**: Decorative, bold, attention-grabbing fonts
- **Script**: Handwritten, calligraphic, flowing fonts

### Role Matching

- **Headline**: Bold, impactful, display fonts (72-120pt)
- **Subhead**: Medium weight, readable (36-60pt)
- **Body**: Regular weight, high readability (18-30pt)
- **Caption**: Small, clear, simple (12-18pt)

## Integration

### In Generation Pipeline

```python
from generation.main_orchestrator import PosterGenerator

# Font matching happens automatically
generator = PosterGenerator(
    llm_endpoint="http://127.0.0.1:8004"
)

# Matches fonts during generation
output = generator.generate_from_json("layouts/poster.json")
```

### Manual Matching

```python
from fonts.visual_font_matcher import VisualFontMatcher
from utilities.llm_client_multi import LLMClient
import json

# Load layout
with open("layouts/poster.json") as f:
    layout = json.load(f)

# Initialize matcher
llm = LLMClient("http://127.0.0.1:8004", model_type="reasoning")
matcher = VisualFontMatcher(llm)

# Match fonts
layout_with_fonts = matcher.match_fonts(layout)

# Save updated layout
with open("layouts/poster_with_fonts.json", "w") as f:
    json.dump(layout_with_fonts, f, indent=2)
```

## Font Library Tools

### Generate Font Library

**File**: `fonts/font_library_gen.py`

Scans font directory and creates library JSON:

```bash
python fonts/font_library_gen.py
```

### Augment with Descriptions

Use LLM to generate rich descriptions:

```bash
python fonts/google_fonts_scraper.py  # Get font metadata
python fonts/visual_font_matcher.py --augment  # Add LLM descriptions
```

### Create Font Atlas

Visual reference of all fonts:

```bash
python fonts/create_font_ref_tight.py
# Generates fonts/font_atlas.png
```

## Troubleshooting

### Wrong Font Selected

**Problem:** LLM picks inappropriate font

**Solutions:**
- Improve font descriptions in library
- Add more context to layout JSON
- Adjust matching prompt
- Add more fonts to library

### Font File Not Found

**Problem:** "Font file not found: X.ttf"

**Solutions:**
- Verify font file exists in `fonts/`
- Check filename matches library JSON
- Check file permissions
- Use absolute paths if needed

### Poor Matching Quality

**Problem:** Fonts don't match poster style

**Solutions:**
- Add era/style metadata to layout
- Improve typography descriptions
- Use better reasoning LLM
- Manually specify fonts in JSON

## Advanced Usage

### Custom Matching Logic

Override matching behavior:

```python
class CustomFontMatcher(VisualFontMatcher):
    def match_fonts(self, layout):
        # Custom logic
        # Call parent for LLM matching
        layout = super().match_fonts(layout)
        
        # Post-process
        # Force specific fonts for certain roles
        for elem in layout['elements']:
            if elem['typography']['role'] == 'headline':
                elem['font']['family'] = 'MyCustomFont'
        
        return layout
```

### Font Fallbacks

Add fallback fonts:

```python
FONT_FALLBACKS = {
    "BebasNeue": ["Oswald", "Impact"],
    "PlayfairDisplay": ["Georgia", "Times"]
}

def get_font_with_fallback(family):
    if font_exists(family):
        return family
    return FONT_FALLBACKS.get(family, ["Arial"])[0]
```

### Font Pairing Rules

Enforce font pairing:

```python
FONT_PAIRS = {
    "BebasNeue": ["Inter", "Roboto"],  # Headline → Body
    "PlayfairDisplay": ["Lato", "OpenSans"]
}

def enforce_pairing(layout):
    headline_font = get_headline_font(layout)
    body_fonts = FONT_PAIRS.get(headline_font, [])
    
    for elem in layout['elements']:
        if elem['typography']['role'] == 'body':
            elem['font']['family'] = body_fonts[0]
```

## Font Resources

### Recommended Fonts

**Display/Headlines:**
- Bebas Neue (bold, condensed)
- Oswald (geometric, versatile)
- Playfair Display (elegant serif)
- Abril Fatface (high contrast)

**Body Text:**
- Inter (clean, readable)
- Roboto (modern, neutral)
- Lato (friendly, professional)
- Open Sans (versatile, clear)

**Vintage/Retro:**
- Cooper Black (1970s)
- Futura (1920s-30s)
- Helvetica (1950s-60s)
- Avant Garde (1960s-70s)

### Font Sources

- **Google Fonts**: Free, open-source fonts
- **Adobe Fonts**: Professional font library
- **Font Squirrel**: Free commercial fonts
- **DaFont**: Large collection (check licenses)

## Performance

### Matching Speed

- Single layout: 2-5 seconds
- Batch (10 layouts): 20-50 seconds
- Depends on LLM speed and font library size

### Optimization

- Cache font library in memory
- Batch multiple layouts
- Use faster LLM for matching
- Pre-filter fonts by era/style

## Next Steps

1. Expand font library (50+ families)
2. Add font pairing rules
3. Improve matching prompt
4. Create font preview system
5. Add font metrics (x-height, kerning)
