"""Write the text-layer SVG alongside the PNG at render time.

Called by the pipeline after Pango has finished laying out text. Consumes the
same element dict the PNG renderer used plus two fields the renderer records
onto each element during layout:

  - resolved_font_size_px    : fitted size after Pango auto-shrink
  - resolved_text_height_px  : measured Pango text-block height

With the measured height we can size the Inkscape flowRegion rect to exactly
the space Pango used, so the SVG text block lands at the same vertical
position as in the PNG (bbox vertical centre), while still reflowing when
the user drags the region edges in Inkscape.

Effects supported (mirroring the PNG renderer):

  - background : sibling <rect> drawn before the flowRoot, sized to the
                 measured text block + padding, fill + fill-opacity from
                 the effect's RGBA color.
  - outline    : CSS `stroke`+`paint-order:stroke fill` on the flowRoot.
                 Confirmed to render on flowRoot in Inkscape 1.4.
  - shadow     : wrap the flowRoot in <g filter="url(#shadow_N)"> pointing
                 at an SVG filter in <defs>. CSS drop-shadow failed on
                 flowRoot; filter elements work.

Image embedding: the background PNG is LINKED by filename (`href="<id>_bg.png"`)
so the saved SVG stays small. The download endpoint can inline the bg as
base64 on the fly when the user downloads for portability.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import List, Optional
from xml.sax.saxutils import escape


WEIGHT_MAP = {
    "thin": 100, "extralight": 200, "ultralight": 200, "light": 300,
    "normal": 400, "regular": 400, "medium": 500, "semibold": 600,
    "demibold": 600, "bold": 700, "extrabold": 800, "ultrabold": 800,
    "black": 900, "heavy": 900,
}

TEXT_ALIGN_CSS = {"left": "start", "center": "center", "right": "end"}


def _weight(w) -> int:
    return WEIGHT_MAP.get(str(w).lower().replace("_", "").replace("-", ""), 400)


def _color_hex(c) -> str:
    if not c:
        return "#ffffff"
    r, g, b = (int(max(0.0, min(1.0, v)) * 255) for v in c[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def _color_alpha(c) -> float:
    if not c or len(c) < 4:
        return 1.0
    return max(0.0, min(1.0, float(c[3])))


def _mime_for_font(path: Path) -> str:
    ext = path.suffix.lower()
    return {".ttf": "application/x-font-ttf", ".otf": "application/x-font-opentype",
            ".woff": "application/font-woff", ".woff2": "application/font-woff2"}.get(
        ext, "application/x-font-ttf")


def _format_hint(path: Path) -> str:
    ext = path.suffix.lower()
    return {".ttf": "truetype", ".otf": "opentype",
            ".woff": "woff", ".woff2": "woff2"}.get(ext, "truetype")


def _font_face_rules(elements) -> str:
    """Emit one @font-face per (family, weight) used, base64-embedding the
    TTF/OTF file so the SVG is self-contained (no external font dependency)."""
    emitted: set = set()
    rules = []
    for el in elements:
        font_info = el.get("font") or {}
        weight = _weight(font_info.get("weight", "normal"))
        fp = el.get("resolved_font_path")
        if not fp:
            continue
        path = Path(fp)
        if not path.exists():
            continue
        family = el.get("resolved_font_family") or font_info.get("family", "")
        style = el.get("resolved_font_style") or "Regular"
        key = (family, weight, str(path))
        if key in emitted:
            continue
        emitted.add(key)
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        is_italic = "italic" in style.lower() or "oblique" in style.lower()
        rules.append(
            f"@font-face {{\n"
            f"  font-family: {json.dumps(family)};\n"
            f"  font-style: {'italic' if is_italic else 'normal'};\n"
            f"  font-weight: {weight};\n"
            f"  src: url(\"data:{_mime_for_font(path)};base64,{data}\") "
            f"format({json.dumps(_format_hint(path))});\n"
            f"}}"
        )
    return "\n".join(rules)


def _greedy_wrap(text: str, box_w: float, font_size: int,
                 target_lines: int) -> list[str]:
    """Wrap `text` to fit in `box_w` at approximately `font_size`-sized glyphs,
    aiming for `target_lines` lines (the count Pango produced). Returns a list
    of strings.

    Width estimate: avg glyph width ≈ font_size × 0.5. This is rough - wide
    fonts like Archivo Black run closer to 0.6, narrow sans closer to 0.45.
    But it's good enough that the line count usually matches Pango's, and if
    Inkscape renders slightly differently the user can tweak.
    """
    words = text.split(" ")
    if not words:
        return [""]
    if target_lines <= 1 or len(words) == 1:
        return [text]

    # Rough char budget per line to hit target_lines.
    avg_glyph_w = max(1.0, font_size * 0.5)
    target_chars = max(1, int(len(text) / target_lines))

    lines: list[str] = []
    current: list[str] = []
    current_len = 0
    for word in words:
        tentative = current_len + (1 if current else 0) + len(word)
        if current and tentative > target_chars:
            lines.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len = tentative
    if current:
        lines.append(" ".join(current))
    return lines


def _shadow_filter(filter_id: str, dx: float, dy: float, blur: float,
                   color_hex: str, alpha: float) -> str:
    """SVG <filter> element that reproduces the PNG shadow effect.

    Confirmed (test_flowroot_shadow.svg) that `filter="url(#...)"` works on
    flowRoot in Inkscape, while CSS filter:drop-shadow does not.
    """
    return (
        f'<filter id="{filter_id}" x="-50%" y="-50%" width="200%" height="200%">'
        f'<feGaussianBlur in="SourceAlpha" stdDeviation="{blur}"/>'
        f'<feOffset dx="{dx}" dy="{dy}" result="offsetblur"/>'
        f'<feFlood flood-color="{color_hex}" flood-opacity="{alpha}"/>'
        f'<feComposite in2="offsetblur" operator="in"/>'
        f'<feMerge>'
        f'<feMergeNode/>'
        f'<feMergeNode in="SourceGraphic"/>'
        f'</feMerge>'
        f'</filter>'
    )


def _element_nodes(el, canvas_w: int, canvas_h: int, normalized: int, idx: int):
    """Return (defs_fragment, body_fragment) for one text element.

    defs_fragment carries any <filter> definitions this element needs.
    body_fragment is the background rect (if any) plus the flowRoot(s),
    optionally wrapped in <g filter="..."> for shadow.
    """
    text = el.get("text", "")
    if not text:
        return "", ""

    bbox = el.get("bbox", [0, 0, normalized, normalized])
    x0, y0, x1, y1 = bbox
    x0p = x0 / normalized * canvas_w
    y0p = y0 / normalized * canvas_h
    x1p = x1 / normalized * canvas_w
    y1p = y1 / normalized * canvas_h
    box_w = x1p - x0p
    box_h = y1p - y0p

    # Use the measured Pango text height if available (exact), else estimate
    # from resolved font size and line count.
    text_h = el.get("resolved_text_height_px")
    if text_h is None:
        font_size = el.get("resolved_font_size_px") or max(1, int(box_h * 0.8))
        lines_count = max(1, text.count("\n") + 1)
        text_h = int(font_size * 1.15 * lines_count)
    text_h = min(text_h, int(box_h))

    # Centre the flow region vertically inside the bbox. Region height is
    # exactly the measured text height so Inkscape top-anchoring lands the
    # text at the same y as the PNG renderer. Dragging the region handles
    # in Inkscape reflows within whatever size the user chooses.
    region_y = y0p + (box_h - text_h) / 2.0
    region_h = text_h

    font_size = el.get("resolved_font_size_px") or max(1, int(box_h * 0.8))
    font_info = el.get("font") or {}
    family = el.get("resolved_font_family") or font_info.get("family", "sans-serif")
    weight = _weight(font_info.get("weight", "normal"))
    style = "italic" if "italic" in str(font_info.get("style", "")).lower() else "normal"
    alignment = el.get("alignment", "center")
    text_align = TEXT_ALIGN_CSS.get(alignment, "center")
    anchor = {"left": "start", "center": "middle", "right": "end"}.get(alignment, "middle")
    fill_hex = _color_hex(el.get("color"))
    fill_alpha = _color_alpha(el.get("color"))

    effects = el.get("effects") if isinstance(el.get("effects"), dict) else {}

    # Background rect (drawn first, sits behind text).
    bg_frag = ""
    bg = effects.get("background") if isinstance(effects, dict) else None
    if isinstance(bg, dict):
        pad = bg.get("padding", 0)
        bg_hex = _color_hex(bg.get("color"))
        bg_a = _color_alpha(bg.get("color"))
        bg_frag = (
            f'<rect id="bg{idx}" x="{x0p - pad:.2f}" y="{region_y - pad:.2f}" '
            f'width="{box_w + pad * 2:.2f}" height="{region_h + pad * 2:.2f}" '
            f'fill="{bg_hex}" fill-opacity="{bg_a:.3f}"/>'
        )

    # Outline as stroke + paint-order on the flowRoot's CSS. Confirmed working.
    stroke_css = ""
    outline = effects.get("outline") if isinstance(effects, dict) else None
    if isinstance(outline, dict):
        ow = outline.get("width", 2)
        oc_hex = _color_hex(outline.get("color"))
        oc_a = _color_alpha(outline.get("color"))
        stroke_css = (
            f"stroke:{oc_hex};"
            f"stroke-opacity:{oc_a:.3f};"
            f"stroke-width:{ow}px;"
            f"paint-order:stroke fill;"
            f"stroke-linejoin:round;"
        )

    style_css = (
        f"font-family:{escape(family)};"
        f"font-size:{font_size}px;"
        f"font-weight:{weight};"
        f"font-style:{style};"
        f"fill:{fill_hex};"
        f"fill-opacity:{fill_alpha:.3f};"
        f"text-align:{text_align};"
        f"text-anchor:{anchor};"
        f"line-height:1.15;"
        + stroke_css
    )

    rotation = el.get("rotation", 0) or 0
    transform = ""
    if rotation:
        cx = (x0p + x1p) / 2.0
        cy = (y0p + y1p) / 2.0
        transform = f' transform="rotate({rotation:.2f} {cx:.2f} {cy:.2f})"'

    # Pre-wrap each newline-separated chunk into the number of lines Pango
    # actually used. Inkscape's flowRoot auto-wraps inside the flowRegion,
    # but its wrap decisions (font metrics, kerning) differ subtly from
    # Pango's, so long text at large font sizes sometimes stays on one line
    # in Inkscape while Pango wrapped it to 2+ for the PNG. By splitting
    # pre-wrapped lines into separate <flowPara> elements here, we force
    # Inkscape to honour the Pango wrap choice while still allowing the
    # user to resize the region and reflow.
    target_lines = max(1, round(text_h / (font_size * 1.15)))
    wrapped_lines = []
    for chunk in text.split("\n"):
        if not chunk:
            wrapped_lines.append("")
            continue
        # Distribute this chunk across roughly (target_lines / chunk_count)
        # lines by greedy word wrap at the character count that Pango seems
        # to have chosen. If we can't split, emit as-is.
        wrapped_lines.extend(_greedy_wrap(chunk, box_w, font_size, target_lines))
    paragraphs = "".join(
        f'<flowPara>{escape(line) if line else "&#160;"}</flowPara>'
        for line in wrapped_lines
    )

    flow = (
        f'<flowRoot xml:space="preserve" id="flow{idx}" '
        f'style="{style_css}"{transform}>'
        f'<flowRegion id="region{idx}">'
        f'<rect x="{x0p:.2f}" y="{region_y:.2f}" '
        f'width="{box_w:.2f}" height="{region_h:.2f}"/>'
        f'</flowRegion>'
        f'{paragraphs}'
        f'</flowRoot>'
    )

    # Shadow: filter in defs, <g filter="..."> wrapping the flowRoot.
    defs_frag = ""
    shadow = effects.get("shadow") if isinstance(effects, dict) else None
    if isinstance(shadow, dict):
        dx, dy = (shadow.get("offset") or [2, 2])[:2]
        blur = shadow.get("blur", 0)
        sc_hex = _color_hex(shadow.get("color"))
        sc_a = shadow.get("alpha", _color_alpha(shadow.get("color")))
        filter_id = f"shadow{idx}"
        defs_frag = _shadow_filter(filter_id, dx, dy, blur, sc_hex, sc_a)
        flow = f'<g filter="url(#{filter_id})">{flow}</g>'

    return defs_frag, bg_frag + flow


def write_svg(poster_json: dict, background_path: Path, svg_path: Path,
              normalized: int = 1000) -> Path:
    """Write the text-layer SVG next to the PNG with the background PNG
    inlined as base64. Self-contained: open the SVG from any folder and
    the background appears without needing a sibling _bg.png. Disk cost
    per poster is the bg size (~3 MB) - acceptable to make the download
    path match the PNG download path exactly (static serve, no endpoint).

    Emits from the poster_json element dicts, which at this point carry
    `resolved_font_size_px` and `resolved_text_height_px` from
    the Pango render that just finished.
    """
    canvas = poster_json.get("canvas", {})
    w = int(canvas.get("width", 1000))
    h = int(canvas.get("height", 1000))
    elements = poster_json.get("elements", [])

    face_css = _font_face_rules(elements)

    defs_parts = []
    body_parts = []
    for i, el in enumerate(elements):
        if not el.get("text"):
            continue
        defs_frag, body_frag = _element_nodes(el, w, h, normalized, i)
        if defs_frag:
            defs_parts.append(defs_frag)
        if body_frag:
            body_parts.append(body_frag)

    defs_block = (
        f'<defs><style type="text/css"><![CDATA[\n{face_css}\n]]></style>'
        f'{"".join(defs_parts)}</defs>'
    )

    # Inline the background PNG as base64 so the SVG is fully self-contained.
    # Allows downloading via the plain /posters/ static mount (same as PNG).
    if background_path.exists():
        bg_data = base64.b64encode(background_path.read_bytes()).decode("ascii")
        bg_href = f"data:image/png;base64,{bg_data}"
    else:
        bg_href = background_path.name  # fallback to filename link

    svg = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f'  {defs_block}\n'
        f'  <image href="{bg_href}" x="0" y="0" width="{w}" height="{h}"/>\n'
        f'  {"".join(body_parts)}\n'
        f'</svg>\n'
    )

    svg_path.write_text(svg, encoding="utf-8")
    return svg_path


def inline_background(svg_path: Path) -> str:
    """Return the SVG content with the linked <image href="..."> replaced by
    a base64-embedded data URI. Used by the download endpoint so saved files
    are portable. Does not modify the file on disk.
    """
    text = svg_path.read_text(encoding="utf-8")
    # Find <image href="x.png" - x.png is relative to the svg's directory.
    import re
    m = re.search(r'<image\s+href="([^"]+)"', text)
    if not m:
        return text
    bg_name = m.group(1)
    bg_path = svg_path.parent / bg_name
    if not bg_path.exists():
        return text
    data = base64.b64encode(bg_path.read_bytes()).decode("ascii")
    data_uri = f'data:image/png;base64,{data}'
    return text.replace(f'href="{bg_name}"', f'href="{data_uri}"', 1)
