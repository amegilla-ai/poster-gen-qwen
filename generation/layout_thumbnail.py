"""Render layout templates as thumbnails, and compose multi-candidate contact sheets
for multimodal layout-picking prompts.

Pure PIL, no ML. Used by VisualPickLayoutPredictor.
"""
import io
from pathlib import Path
from typing import List, Optional

from PIL import Image, ImageDraw, ImageFont

# Raise decompression-bomb limit for our bounded renders (sheets are ~1-2M px).
# This module never loads external images so the bomb protection isn't relevant.
Image.MAX_IMAGE_PIXELS = None


# Color scheme: muted role-coded boxes on white, dark labels.
# Each role gets a distinct hue so a VLM can read composition at a glance.
BG_COLOR = (255, 255, 255)
STROKE_W = 3
LABEL_COLOR = (25, 25, 30)

# (fill_rgb, stroke_rgb) per role
ROLE_COLORS = {
    "headline":   ((240, 175, 155), (165,  70,  50)),   # warm red-orange
    "header":     ((180, 210, 205), ( 70, 120, 115)),   # teal
    "subheading": ((180, 200, 235), ( 65, 105, 170)),   # blue
    "body":       ((195, 220, 185), ( 80, 125,  85)),   # green
    "footer":     ((220, 215, 205), (120, 115, 105)),   # warm grey
    "annotation": ((215, 195, 225), (120,  90, 155)),   # purple
}
DEFAULT_COLORS = ((210, 215, 220), (100, 105, 115))

# Target-preview specific colors (kept for the unused render_target_preview fn).
TARGET_BG_COLOR = (250, 247, 230)
TARGET_BOX_FILL = (220, 205, 140)
TARGET_BOX_STROKE = (120, 95, 40)

ROLE_ABBREV = {
    "headline": "HEADLINE",
    "header": "HEADER",
    "subheading": "SUB",
    "body": "BODY",
    "footer": "FOOTER",
    "annotation": "NOTE",
}


def _role_colors(role: str):
    return ROLE_COLORS.get(role, DEFAULT_COLORS)

CONTACT_WIDTH_MAX = 2048
THUMB_W_DEFAULT = 400
THUMB_H_DEFAULT = 500
SHEET_PAD = 24
NUMBER_STRIP_H = 70


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    """Best-effort load a sans font; fall back to default bitmap."""
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fit_text(draw: ImageDraw.ImageDraw, text: str, max_w: int, max_h: int,
              max_size: int = 28) -> ImageFont.FreeTypeFont:
    """Pick the largest font size that fits text in max_w x max_h."""
    # Hard ceilings - sanity guard against upstream values going haywire.
    max_size = max(8, min(48, int(max_size)))
    max_w = max(8, min(3000, int(max_w)))
    max_h = max(8, min(3000, int(max_h)))
    for size in range(max_size, 7, -2):
        font = _load_font(size)
        try:
            bbox = draw.textbbox((0, 0), text, font=font)
        except Exception:
            continue
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        if w <= max_w and h <= max_h:
            return font
    return _load_font(8)


def _target_aspect_to_dims(canvas: dict, thumb_w: int, thumb_h: int) -> tuple:
    """Letterbox the canvas aspect into the thumbnail dims."""
    cw = max(1, int(canvas.get("width", 1000) or 1000))
    ch = max(1, int(canvas.get("height", 1000) or 1000))
    # Fit (cw,ch) inside (thumb_w, thumb_h) preserving aspect
    scale = min(thumb_w / cw, thumb_h / ch)
    w = max(1, int(round(cw * scale)))
    h = max(1, int(round(ch * scale)))
    return w, h


def render_layout_thumbnail(layout_elements: List[dict], canvas: dict,
                            thumb_w: int = THUMB_W_DEFAULT,
                            thumb_h: int = THUMB_H_DEFAULT,
                            bg_color=BG_COLOR) -> Image.Image:
    # Defensive: clamp requested thumbnail size to sane range
    thumb_w = max(50, min(2000, int(thumb_w)))
    thumb_h = max(50, min(2000, int(thumb_h)))
    """Render one layout's bboxes (in 0-1000 coords) as labeled boxes on a canvas.

    The output is `thumb_w x thumb_h` with the layout area letterboxed inside
    to preserve the template's canvas aspect ratio.
    """
    img = Image.new("RGB", (thumb_w, thumb_h), bg_color)
    draw = ImageDraw.Draw(img)

    layout_w, layout_h = _target_aspect_to_dims(canvas, thumb_w, thumb_h)
    offset_x = (thumb_w - layout_w) // 2
    offset_y = (thumb_h - layout_h) // 2

    # Draw a thin outline of the canvas area
    draw.rectangle([offset_x, offset_y, offset_x + layout_w - 1, offset_y + layout_h - 1],
                   outline=(180, 180, 180), width=1)

    for el in layout_elements:
        bb = el.get("bbox")
        if not bb or len(bb) != 4:
            continue
        x0, y0, x1, y1 = bb
        # Map 0-1000 -> letterboxed canvas area
        px0 = offset_x + int(round(x0 / 1000 * layout_w))
        py0 = offset_y + int(round(y0 / 1000 * layout_h))
        px1 = offset_x + int(round(x1 / 1000 * layout_w))
        py1 = offset_y + int(round(y1 / 1000 * layout_h))
        if px1 <= px0:
            px1 = px0 + 1
        if py1 <= py0:
            py1 = py0 + 1

        rot = float(el.get("rotation", 0) or 0)

        canvas_clip = (offset_x, offset_y, offset_x + layout_w, offset_y + layout_h)
        cx0, cy0, cx1, cy1 = canvas_clip
        dx0, dy0 = max(px0, cx0), max(py0, cy0)
        dx1, dy1 = min(px1, cx1), min(py1, cy1)
        if dx1 > dx0 and dy1 > dy0:
            fill, stroke = _role_colors(el.get("role", ""))
            draw.rectangle([dx0, dy0, dx1 - 1, dy1 - 1],
                           fill=fill, outline=stroke, width=STROKE_W)

    return img


def _draw_role_label(draw: ImageDraw.ImageDraw, el: dict,
                     x0: int, y0: int, x1: int, y1: int,
                     img: Optional[Image.Image] = None):
    role = el.get("role", "")
    text = ROLE_ABBREV.get(role, role.upper()[:8]) or "?"
    bw, bh = x1 - x0, y1 - y0

    # If the box is tall & narrow, draw the label rotated 90 CCW so it reads
    # bottom-to-top along the strip.
    if bh > bw * 1.5 and bh > 60 and img is not None:
        font = _fit_text(draw, text, max_w=max(10, bh - 8), max_h=max(10, bw - 8), max_size=24)
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        layer = Image.new("RGBA", (tw + 4, th + 4), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.text((-tb[0] + 2, -tb[1] + 2), text, fill=LABEL_COLOR, font=font)
        rotated = layer.rotate(90, resample=Image.BICUBIC, expand=True)
        rx = x0 + (bw - rotated.width) // 2
        ry = y0 + (bh - rotated.height) // 2
        img.paste(rotated, (rx, ry), rotated)
        return

    font = _fit_text(draw, text, max_w=max(10, bw - 8), max_h=max(10, bh - 8), max_size=28)
    tb = draw.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    cx = x0 + (bw - tw) // 2 - tb[0]
    cy = y0 + (bh - th) // 2 - tb[1]
    draw.text((cx, cy), text, fill=LABEL_COLOR, font=font)


def _draw_rotated_box(canvas_img: Image.Image, el: dict,
                       x0: int, y0: int, x1: int, y1: int, rot: float,
                       box_fill, box_stroke,
                       clip_rect: Optional[tuple] = None):
    w, h = x1 - x0, y1 - y0
    if w < 2 or h < 2:
        return
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    ld.rectangle([0, 0, w - 1, h - 1], fill=box_fill, outline=box_stroke, width=STROKE_W)
    _draw_role_label(ld, el, 0, 0, w, h)
    rotated = layer.rotate(-rot, resample=Image.BICUBIC, expand=True)
    rx0 = x0 + (w - rotated.width) // 2
    ry0 = y0 + (h - rotated.height) // 2

    if clip_rect is not None:
        cx0, cy0, cx1, cy1 = clip_rect
        # Compute intersection of (rx0,ry0,rx0+rw,ry0+rh) with clip_rect
        rw, rh = rotated.size
        ix0 = max(rx0, cx0)
        iy0 = max(ry0, cy0)
        ix1 = min(rx0 + rw, cx1)
        iy1 = min(ry0 + rh, cy1)
        if ix1 <= ix0 or iy1 <= iy0:
            return
        # Crop the rotated layer to the intersection in layer coords
        crop = rotated.crop((ix0 - rx0, iy0 - ry0, ix1 - rx0, iy1 - ry0))
        canvas_img.paste(crop, (ix0, iy0), crop)
    else:
        canvas_img.paste(rotated, (rx0, ry0), rotated)


def render_target_preview(poster_json: dict,
                           thumb_w: int = THUMB_W_DEFAULT,
                           thumb_h: int = THUMB_H_DEFAULT) -> Image.Image:
    """Render a 'sketch' of what the target needs: an empty canvas with
    placeholder boxes sized roughly by each element's text volume.

    This is NOT a layout prediction - it just visualizes the role sizes so the
    model can see what it's fitting. Boxes are stacked top-to-bottom with
    heights proportional to words*lines; horizontal extent scales by chars.
    """
    canvas = poster_json.get("canvas", {})
    elements = poster_json.get("elements", [])
    if not elements:
        return Image.new("RGB", (thumb_w, thumb_h), TARGET_BG_COLOR)

    layout_w, layout_h = _target_aspect_to_dims(canvas, thumb_w, thumb_h)
    img = Image.new("RGB", (thumb_w, thumb_h), TARGET_BG_COLOR)
    draw = ImageDraw.Draw(img)
    offset_x = (thumb_w - layout_w) // 2
    offset_y = (thumb_h - layout_h) // 2
    draw.rectangle([offset_x, offset_y, offset_x + layout_w - 1, offset_y + layout_h - 1],
                   outline=(180, 180, 180), width=1)

    # Height proportional to role priority (visual weight), not raw text volume.
    # Headlines are visually dominant regardless of word count; footers are thin.
    # Within a role, lines gives a small vertical boost for wrapped text.
    ROLE_WEIGHT = {
        "headline": 4.0, "header": 3.5,
        "subheading": 2.0,
        "body": 2.5,
        "annotation": 1.2, "footer": 1.0,
    }
    weights = []
    for e in elements:
        base = ROLE_WEIGHT.get(e.get("role", ""), 1.5)
        # Small nudge for lines count (multi-line bodies get a bit taller)
        weights.append(base * (1.0 + 0.15 * max(0, e.get("lines", 1) - 1)))
    total_w = sum(weights) or 1

    inner_pad = 12
    avail_h = layout_h - 2 * inner_pad - (len(elements) - 1) * 6  # gaps
    y = offset_y + inner_pad
    for el, w in zip(elements, weights):
        box_h = max(28, int(round(avail_h * w / total_w)))
        # Width: headlines full-width, subheadings wide, body wide, footer narrower.
        role = el.get("role", "")
        width_frac = {
            "headline": 0.95, "header": 0.80,
            "subheading": 0.80,
            "body": 0.90,
            "annotation": 0.55, "footer": 0.60,
        }.get(role, 0.75)
        box_w = max(100, int(round((layout_w - 2 * inner_pad) * width_frac)))
        x0 = offset_x + (layout_w - box_w) // 2
        y0 = y
        x1 = x0 + box_w
        y1 = min(offset_y + layout_h - inner_pad, y0 + box_h)
        draw.rectangle([x0, y0, x1, y1], fill=TARGET_BOX_FILL, outline=TARGET_BOX_STROKE, width=STROKE_W)
        _draw_role_label(draw, el, x0, y0, x1, y1)
        y = y1 + 6

    return img


TAG_STRIP_H = 110  # space under each thumbnail for style tag labels


def compose_contact_sheet(candidates: List[Image.Image],
                          labels: Optional[List[str]] = None,
                          tag_lines: Optional[List[List[str]]] = None,
                          pad: int = SHEET_PAD) -> Image.Image:
    """Compose a single image: one row of numbered candidate thumbnails.

    If ``tag_lines`` is provided, each candidate gets a strip UNDER its thumbnail
    listing its style tags (with shared tags bolded via highlight). Helps a VLM
    read the candidate's tags directly from the image rather than relying on
    text-only prompt content.

    Downscales if the result would exceed CONTACT_WIDTH_MAX.
    """
    n = len(candidates)
    if n == 0:
        raise ValueError("at least one candidate required")

    labels = labels or [str(i + 1) for i in range(n)]
    has_tags = tag_lines is not None

    cand_w = candidates[0].width
    cand_h = candidates[0].height

    num_strip_h = NUMBER_STRIP_H
    tag_strip_h = TAG_STRIP_H if has_tags else 0
    sheet_w = n * cand_w + (n + 1) * pad
    sheet_h = pad + num_strip_h + cand_h + (tag_strip_h + 6 if has_tags else 0) + pad

    sheet = Image.new("RGB", (sheet_w, sheet_h), (240, 240, 240))
    draw = ImageDraw.Draw(sheet)

    num_font = _load_font(60)
    tag_font = _load_font(18) if has_tags else None

    for i, (cand, label) in enumerate(zip(candidates, labels)):
        x = pad + i * (cand_w + pad)
        nb = draw.textbbox((0, 0), label, font=num_font)
        nx = x + (cand_w - (nb[2] - nb[0])) // 2 - nb[0]
        ny = pad + (num_strip_h - (nb[3] - nb[1])) // 2 - nb[1]
        draw.text((nx, ny), label, fill=(20, 20, 20), font=num_font)
        sheet.paste(cand, (x, pad + num_strip_h))

        if has_tags and tag_lines and i < len(tag_lines):
            tag_y_start = pad + num_strip_h + cand_h + 6
            tags = tag_lines[i]
            # Each tag on its own line so the VLM can read them clearly.
            for j, tag in enumerate(tags[:5]):
                ty = tag_y_start + j * 20
                tb = draw.textbbox((0, 0), tag, font=tag_font)
                tx = x + (cand_w - (tb[2] - tb[0])) // 2 - tb[0]
                draw.text((tx, ty), tag, fill=(40, 40, 40), font=tag_font)

    if sheet.width > CONTACT_WIDTH_MAX:
        ratio = CONTACT_WIDTH_MAX / sheet.width
        new_w = CONTACT_WIDTH_MAX
        new_h = int(round(sheet.height * ratio))
        sheet = sheet.resize((new_w, new_h), Image.LANCZOS)

    return sheet


def image_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def save_image(img: Image.Image, path: Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
