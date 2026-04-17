"""Text-zone mask generator for regional FLUX.2 conditioning.

Given a layout's elements (with bboxes in 0-1000 normalized coords), produces
a greyscale PNG where each bbox is filled at a strength derived from
role + text density. White = strongly mask (force calm bg). Black = no mask
(subject can use this area freely).

Used by the regional ComfyUI workflow (Flux2-Klein-4B-Regional.json) to
apply a "calm uncluttered background" conditioning to text zones, blended
with the main subject prompt across the rest of the canvas.
"""
from io import BytesIO
from typing import List

import numpy as np
from PIL import Image, ImageFilter


NORMALIZED = 1000


def _strength_for_element(el: dict) -> float:
    """Map one element's role + density to a mask strength 0.0-1.0.

    Stronger strength = harder push for a calm background in that zone.
    Body + dense text needs the most; small taglines can tolerate a
    slightly busier background.
    """
    role = (el.get("role") or "body").lower()
    bbox = el.get("bbox") or [0, 0, 0, 0]
    x0, y0, x1, y1 = bbox
    area = max(1, (x1 - x0) * (y1 - y0))  # in 0-1000^2 units
    chars = int(el.get("chars_count") or 0)
    lines = max(1, int(el.get("lines") or 1))
    # Density = chars per unit area; normalised heuristically.
    density = chars / (area / 1000.0)

    # Role baseline
    base = {
        "body":       0.85,
        "subheading": 0.75,
        "headline":   0.55,  # big bold text survives busier bg
        "tagline":    0.40,
        "footer":     0.40,
        "annotation": 0.40,
    }.get(role, 0.60)

    # Dense body bumps up; sparse tagline bumps down.
    if role == "body" and density > 4.0:
        base = min(0.95, base + 0.10)
    if role in ("tagline", "footer", "annotation") and lines == 1 and chars < 20:
        base = max(0.25, base - 0.10)

    # Multi-line text of any role needs a clean zone
    if lines >= 3:
        base = min(0.95, base + 0.05)

    return max(0.0, min(1.0, base))


def build_mask(elements: List[dict], width: int, height: int,
               feather_px: int = 16) -> bytes:
    """Render elements to a greyscale PNG mask.

    Each bbox is filled at `strength * 255`; if bboxes overlap the max
    value wins (max-compositing). A gaussian blur of `feather_px` softens
    the edges so FLUX doesn't produce hard rectangle seams.

    Returns raw PNG bytes.
    """
    arr = np.zeros((height, width), dtype=np.uint8)

    for el in elements:
        bbox = el.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = bbox
        px0 = int(round(x0 / NORMALIZED * width))
        py0 = int(round(y0 / NORMALIZED * height))
        px1 = int(round(x1 / NORMALIZED * width))
        py1 = int(round(y1 / NORMALIZED * height))
        if px1 <= px0 or py1 <= py0:
            continue
        px0 = max(0, min(width, px0))
        px1 = max(0, min(width, px1))
        py0 = max(0, min(height, py0))
        py1 = max(0, min(height, py1))

        value = int(round(_strength_for_element(el) * 255))
        region = arr[py0:py1, px0:px1]
        np.maximum(region, value, out=region)

    mask = Image.fromarray(arr, mode="L")
    if feather_px > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather_px))

    buf = BytesIO()
    mask.save(buf, format="PNG")
    return buf.getvalue()
