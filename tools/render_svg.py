"""Render a poster variant as editable SVG from a sidecar JSON.

Input: path to a sidecar JSON written by the pipeline (beside the PNG).
Output: an SVG file next to the PNG with <image> for the background (linked
or embedded) and one <text> per layout element. Fonts used by the poster
are embedded as base64 @font-face so the SVG is self-contained and editable
in Inkscape.

Usage:
    python tools/render_svg.py posters/<poster_id>_v0.json [--embed-bg]
"""
import argparse
import base64
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fonts.font_builder import build_font_library, get_font
from utilities.config import FONTS_DIR


WEIGHT_MAP = {
    "thin": 100, "extralight": 200, "ultralight": 200, "light": 300,
    "normal": 400, "regular": 400, "medium": 500, "semibold": 600,
    "demibold": 600, "bold": 700, "extrabold": 800, "ultrabold": 800,
    "black": 900, "heavy": 900,
}

ANCHOR_MAP = {"left": "start", "center": "middle", "right": "end"}


def _color_hex(c):
    if not c:
        return "#ffffff"
    r, g, b = (int(max(0.0, min(1.0, v)) * 255) for v in c[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def _mime_for_font(path: Path) -> str:
    # Use the legacy application/x-font-* types - Inkscape 1.4 is picky about
    # the newer font/* types in @font-face src url() data URLs.
    ext = path.suffix.lower()
    return {".ttf": "application/x-font-ttf", ".otf": "application/x-font-opentype",
            ".woff": "application/font-woff", ".woff2": "application/font-woff2"}.get(ext, "application/x-font-ttf")


def _format_hint(path: Path) -> str:
    ext = path.suffix.lower()
    return {".ttf": "truetype", ".otf": "opentype",
            ".woff": "woff", ".woff2": "woff2"}.get(ext, "truetype")


def _weight_value(weight_str: str) -> int:
    return WEIGHT_MAP.get(str(weight_str).lower().replace("_", "").replace("-", ""), 400)


def _collect_fonts(elements, font_library):
    """Return dict keyed by (family, requested_weight) -> (style, path).
    One entry per distinct weight a poster element requests - so Inkscape has
    a matching @font-face for every weight on a <text> element. Italic is
    inferred from the font entry's style, not from the requested style, since
    we only have one file per family."""
    out = {}
    for el in elements:
        font_info = el.get("font") or {}
        weight = _weight_value(font_info.get("weight", "normal"))
        fp = el.get("resolved_font_path")
        if fp:
            path = Path(fp)
            family = el.get("resolved_font_family") or font_info.get("family", "")
            style = el.get("resolved_font_style") or "Regular"
        else:
            family = font_info.get("family")
            if not family:
                continue
            try:
                entry = get_font(font_library, family, "Regular")
            except Exception:
                continue
            path = entry.path
            style = entry.style
        if not path.exists():
            continue
        out[(family, weight)] = (style, path)
    return out


def _font_face_block(fonts_per_weight):
    """Emit one @font-face per (family, weight) pair used in the poster, all
    pointing at the same base64 TTF. Inkscape 1.4 doesn't understand CSS4
    weight-range syntax, so we declare each weight separately - Inkscape
    synthesizes bold from the Regular file when requested."""
    rules = []
    emitted = set()
    for (family, weight), (style, path) in fonts_per_weight.items():
        key = (family, weight, str(path))
        if key in emitted:
            continue
        emitted.add(key)
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        mime = _mime_for_font(path)
        fmt = _format_hint(path)
        is_italic = "italic" in style.lower() or "oblique" in style.lower()
        font_style = "italic" if is_italic else "normal"
        rules.append(
            f"@font-face {{\n"
            f"  font-family: {json.dumps(family)};\n"
            f"  font-style: {font_style};\n"
            f"  font-weight: {weight};\n"
            f"  src: url(\"data:{mime};base64,{data}\") format({json.dumps(fmt)});\n"
            f"}}"
        )
    return "\n".join(rules)


TEXT_ALIGN_CSS = {"left": "start", "center": "center", "right": "end"}


def _text_element(el, canvas_w, canvas_h, normalized=1000, idx=0):
    """Emit an Inkscape flowRoot that wraps text inside the bbox.

    <flowRoot> / <flowRegion> / <flowPara> is Inkscape's native flowed-text
    construct (SVG 1.2 draft). It wraps on spaces to fit the rectangle and
    remains editable - you can drag the rect edges and the text reflows.
    """
    text = el.get("text", "")
    if not text:
        return ""
    bbox = el.get("bbox", [0, 0, normalized, normalized])
    x0, y0, x1, y1 = bbox
    x0p = x0 / normalized * canvas_w
    y0p = y0 / normalized * canvas_h
    x1p = x1 / normalized * canvas_w
    y1p = y1 / normalized * canvas_h
    box_w = x1p - x0p
    box_h = y1p - y0p

    font_size = el.get("resolved_font_size_px")
    if font_size is None:
        intended = max(1, el.get("lines", 1))
        font_size = max(1, int((box_h / intended) * el.get("font_size_ratio", 0.8)))

    font_info = el.get("font") or {}
    family = el.get("resolved_font_family") or font_info.get("family", "sans-serif")
    weight = _weight_value(font_info.get("weight", "normal"))
    style = "italic" if "italic" in str(font_info.get("style", "")).lower() else "normal"
    color = _color_hex(el.get("color"))
    alignment = el.get("alignment", "center")
    text_align = TEXT_ALIGN_CSS.get(alignment, "center")

    rotation = el.get("rotation", 0) or 0
    transform = ""
    if rotation:
        cx = (x0p + x1p) / 2.0
        cy = (y0p + y1p) / 2.0
        transform = f' transform="rotate({rotation:.2f} {cx:.2f} {cy:.2f})"'

    style_css = (
        f"font-family:{escape(family)};"
        f"font-size:{font_size}px;"
        f"font-weight:{weight};"
        f"font-style:{style};"
        f"fill:{color};"
        f"text-align:{text_align};"
        f"text-anchor:{'middle' if text_align == 'center' else ('start' if text_align == 'start' else 'end')};"
        f"line-height:1.15;"
    )

    paragraphs = "".join(
        f'<flowPara>{escape(line) if line else "&#160;"}</flowPara>'
        for line in text.split("\n")
    )

    return (
        f'<flowRoot xml:space="preserve" id="flow{idx}" style="{style_css}"{transform}>'
        f'<flowRegion id="flowregion{idx}">'
        f'<rect x="{x0p:.2f}" y="{y0p:.2f}" width="{box_w:.2f}" height="{box_h:.2f}"/>'
        f'</flowRegion>'
        f'{paragraphs}'
        f'</flowRoot>'
    )


def render_svg(sidecar_path: Path, embed_bg: bool = False) -> Path:
    data = json.loads(sidecar_path.read_text())
    canvas = data.get("canvas", {})
    w = int(canvas.get("width", 1000))
    h = int(canvas.get("height", 1000))
    elements = data.get("elements", [])
    bg_path = Path(data["background_path"])

    font_library = build_font_library(FONTS_DIR / "font_dir")
    fonts_used = _collect_fonts(elements, font_library)
    face_css = _font_face_block(fonts_used)

    if embed_bg:
        bg_data = base64.b64encode(bg_path.read_bytes()).decode("ascii")
        bg_href = f"data:image/png;base64,{bg_data}"
    else:
        bg_href = bg_path.name

    text_nodes = "\n  ".join(
        _text_element(el, w, h, idx=i)
        for i, el in enumerate(elements) if el.get("text")
    )

    svg = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f'  <defs>\n    <style type="text/css"><![CDATA[\n{face_css}\n    ]]></style>\n  </defs>\n'
        f'  <image href="{bg_href}" x="0" y="0" width="{w}" height="{h}"/>\n'
        f'  {text_nodes}\n'
        f'</svg>\n'
    )

    out = sidecar_path.with_suffix(".svg")
    out.write_text(svg, encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description="Render a poster variant to editable SVG.")
    ap.add_argument("sidecar", type=Path, help="Path to variant sidecar JSON.")
    ap.add_argument("--embed-bg", action="store_true",
                    help="Base64-embed the background PNG (default: link by filename).")
    args = ap.parse_args()
    out = render_svg(args.sidecar, embed_bg=args.embed_bg)
    print(f"SVG written: {out}")


if __name__ == "__main__":
    main()
