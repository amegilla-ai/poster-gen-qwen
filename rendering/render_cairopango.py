import os
import json
import math
import cairo
import gi
from pathlib import Path
from io import BytesIO

from utilities.config import FONTS_DIR

# Point fontconfig at fonts.conf — override via FONTS_CONF env var if needed
_fontconfig_path = Path(os.environ.get('FONTS_CONF', str(FONTS_DIR / "fonts.conf")))
if not _fontconfig_path.exists():
    raise FileNotFoundError(f"fonts.conf not found at {_fontconfig_path}")
os.environ['FONTCONFIG_FILE'] = str(_fontconfig_path)

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo

from fonts.font_builder import get_font, make_font_desc, FontEntry

_FONT_LIBRARY_CACHE = None
_FONTS_REGISTERED = False

# Layouts handled by native Pango (high quality, proper kerning/hinting)
NATIVE_LAYOUTS = {"straight", "vertical"}

# Layouts that require per-character positioning
EXOTIC_LAYOUTS = {"arc", "curved_up", "curved_down", "wavy", "circle"}


# -----------------------------
# HELPERS
# -----------------------------

def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip('#')
    return [int(hex_color[i:i+2], 16) / 255.0 for i in (0, 2, 4)]


def _normalize_color(color):
    if isinstance(color, str):
        return hex_to_rgb(color)
    elif isinstance(color, (int, float)):
        return [float(color)] * 3
    elif isinstance(color, list):
        if len(color) >= 3:
            return [color[0], color[1], color[2]]
    return [1.0, 1.0, 1.0]


def _load_fonts():
    global _FONT_LIBRARY_CACHE, _FONTS_REGISTERED
    if _FONT_LIBRARY_CACHE is not None:
        return _FONT_LIBRARY_CACHE

    # Reuse pipeline's cache if already built in this process
    try:
        import generation.pipeline as _pipe
        if _pipe._FONT_LIBRARY_CACHE is not None:
            _FONT_LIBRARY_CACHE = _pipe._FONT_LIBRARY_CACHE
            return _FONT_LIBRARY_CACHE
    except Exception:
        pass

    from fonts.font_builder import build_font_library
    project_root = Path(__file__).resolve().parents[1]
    font_root = project_root / "fonts" / "font_dir"

    _FONT_LIBRARY_CACHE = build_font_library(font_root)
    _FONTS_REGISTERED = True
    return _FONT_LIBRARY_CACHE

def _parse_style(filename):
    lower = filename.lower()
    styles = {
        "thin": ("Thin", 100), "extralight": ("ExtraLight", 200),
        "light": ("Light", 300), "regular": ("Regular", 400),
        "medium": ("Medium", 500), "semibold": ("SemiBold", 600),
        "bold": ("Bold", 700), "extrabold": ("ExtraBold", 800),
        "black": ("Black", 900)
    }
    for key, val in styles.items():
        if key in lower:
            return val
    return "Regular", 400


def _register_fonts(library):
    pass  # Pango uses system fontconfig via custom fonts.conf


def _make_pango_layout(cr, font_entry, font_size, requested_style=None):
    """Create a Pango layout with good rendering options for print."""
    layout = PangoCairo.create_layout(cr)
    font_options = cairo.FontOptions()
    font_options.set_hint_style(cairo.HINT_STYLE_NONE)
    font_options.set_antialias(cairo.ANTIALIAS_GRAY)
    PangoCairo.context_set_font_options(layout.get_context(), font_options)
    layout.set_font_description(make_font_desc(font_entry, font_size, requested_style))
    return layout


# -----------------------------
# EFFECT HELPERS
# -----------------------------

def apply_gradient(cr, x, y, w, h, gradient_params):
    if not gradient_params:
        return False
    gtype = gradient_params.get("type", "linear")
    stops = gradient_params.get("stops", [])
    if gtype == "linear":
        angle = gradient_params.get("angle", 0)
        rad = math.radians(angle)
        x1, y1 = x + w/2, y + h/2
        length = math.sqrt(w**2 + h**2) / 2
        x2 = x1 + length * math.cos(rad)
        y2 = y1 + length * math.sin(rad)
        gradient = cairo.LinearGradient(x1, y1, x2, y2)
    else:
        cx = x + w * gradient_params.get("center_x", 0.5)
        cy = y + h * gradient_params.get("center_y", 0.5)
        radius = min(w, h) * gradient_params.get("radius", 0.5)
        gradient = cairo.RadialGradient(cx, cy, 0, cx, cy, radius)
    for stop in stops:
        gradient.add_color_stop_rgba(stop["offset"], *stop["color"])
    cr.set_source(gradient)
    return True


def apply_shadow(cr, layout, x_offset, y_offset, blur, color, alpha):
    r, g, b = (color[0], color[1], color[2]) if len(color) >= 3 else (0, 0, 0)
    if blur > 0:
        for i in range(int(blur)):
            offset = (i - blur/2) / 2
            cr.save()
            cr.set_source_rgba(r, g, b, alpha * 0.3)
            cr.rel_move_to(x_offset + offset, y_offset + offset)
            PangoCairo.show_layout(cr, layout)
            cr.restore()
    else:
        cr.save()
        cr.set_source_rgba(r, g, b, alpha)
        cr.rel_move_to(x_offset, y_offset)
        PangoCairo.show_layout(cr, layout)
        cr.restore()


def apply_outline(cr, layout, width, color):
    """Draw outline by stroking first, then caller fills on top."""
    r, g, b = (color[0], color[1], color[2]) if len(color) >= 3 else (0, 0, 0)
    a = color[3] if len(color) >= 4 else 1.0
    cr.save()
    cr.set_line_width(width * 2)  # doubled: half hidden under fill
    cr.set_line_join(cairo.LINE_JOIN_ROUND)
    cr.set_source_rgba(r, g, b, a)
    PangoCairo.layout_path(cr, layout)
    cr.stroke()  # stroke only, no preserve — fill covers inner strokes
    cr.restore()


def _draw_text_background(cr, x, y, w, h, bg_effect):
    """Filled rect behind text with optional semi-transparency."""
    color = bg_effect.get("color", [0, 0, 0, 0.5])
    padding = bg_effect.get("padding", 10)
    r, g, b = color[0], color[1], color[2]
    a = color[3] if len(color) >= 4 else 1.0
    cr.save()
    cr.set_source_rgba(r, g, b, a)
    cr.rectangle(x - padding, y - padding, w + padding * 2, h + padding * 2)
    cr.fill()
    cr.restore()


# -----------------------------
# LAYOUT ENGINES (exotic only)
# -----------------------------

def layout_arc(chars, char_metrics, x, y, w, h, params):
    direction = params.get("direction", "down")
    sagitta_fraction = params.get("sagitta_fraction", 0.25)
    max_rotation = params.get("max_letter_rotation", 10)
    total_width = sum(m["width"] for m in char_metrics)
    max_height = max(m["height"] for m in char_metrics)
    max_sagitta = h * sagitta_fraction
    radius = (total_width ** 2) / (8 * max_sagitta) + max_sagitta / 2
    center_x = x + w / 2
    sign = 1 if direction == "down" else -1
    center_y = y + radius if direction == "down" else y + h - radius
    total_angle = -total_width / (2 * radius)
    current_angle = total_angle
    positions = []
    for metric in char_metrics:
        theta = current_angle + metric["width"] / (2 * radius)
        px = center_x + radius * math.sin(theta)
        py = center_y - sign * radius * math.cos(theta)
        offset = (px - (x + w/2)) / (w/2) if w > 0 else 0
        rotation = math.radians(max_rotation) * offset * (1 if direction == "down" else -1)
        positions.append({"x": px, "y": py, "rotation": rotation})
        current_angle += metric["width"] / radius
    if positions:
        min_y = min(p["y"] - max_height/2 for p in positions)
        max_y = max(p["y"] + max_height/2 for p in positions)
        v_offset = (y + h/2) - (min_y + (max_y - min_y)/2)
        for p in positions:
            p["y"] += v_offset
    return positions


def layout_wavy(chars, char_metrics, x, y, w, h, params):
    num_cycles = params.get("wave_cycles", 2)
    amplitude_fraction = params.get("amplitude_fraction", 0.3)
    total_width = sum(m["width"] for m in char_metrics)
    max_height = max(m["height"] for m in char_metrics)
    amplitude = (h - max_height) / 2 * amplitude_fraction
    x_cursor = x + (w - total_width) / 2
    positions = []
    for metric in char_metrics:
        rel_x = (x_cursor - x) / max(w, 1)
        py = y + h / 2 + amplitude * math.sin(rel_x * 2 * math.pi * num_cycles)
        positions.append({"x": x_cursor + metric["width"] / 2, "y": py, "rotation": 0})
        x_cursor += metric["width"]
    return positions


def layout_circle(chars, char_metrics, x, y, w, h, params):
    max_height = max(m["height"] for m in char_metrics)
    max_width = max(m["width"] for m in char_metrics)
    radius = (min(w, h) / 2) - max_height
    center_x = x + w / 2
    center_y = y + h / 2
    start_angle = params.get("start_angle", -90)
    spacing_factor = params.get("spacing_factor", 0.5)
    avg_width = sum(m["width"] for m in char_metrics) / len(char_metrics)
    total_angle = math.radians(start_angle)
    positions = []
    for metric in char_metrics:
        angle = (avg_width * spacing_factor) / radius
        theta = total_angle
        baseline_x = center_x + radius * math.sin(theta)
        baseline_y = center_y - radius * math.cos(theta)
        px = baseline_x + (metric["height"] / 2) * math.sin(theta)
        py = baseline_y - (metric["height"] / 2) * math.cos(theta)
        positions.append({"x": px, "y": py, "rotation": theta})
        total_angle += angle
    if positions:
        min_x = min(p["x"] - max_width/2 for p in positions)
        max_x = max(p["x"] + max_width/2 for p in positions)
        min_y = min(p["y"] - max_height/2 for p in positions)
        max_y = max(p["y"] + max_height/2 for p in positions)
        h_offset = (x + w/2) - (min_x + (max_x - min_x)/2)
        v_offset = (y + h/2) - (min_y + (max_y - min_y)/2)
        for p in positions:
            p["x"] += h_offset
            p["y"] += v_offset
    return positions


LAYOUT_ENGINES = {
    "arc":         layout_arc,
    "curved_up":   lambda c, m, x, y, w, h, p: layout_arc(c, m, x, y, w, h, {**p, "direction": "up"}),
    "curved_down": lambda c, m, x, y, w, h, p: layout_arc(c, m, x, y, w, h, {**p, "direction": "down"}),
    "wavy":        layout_wavy,
    "circle":      layout_circle,
}


# -----------------------------
# NATIVE PANGO RENDERING (straight + vertical)
# -----------------------------

def _fit_font_size(layout, text, font_entry, font_size, w, h, font_size_ratio):
    """Scale font down until text fits within w. Returns final font_size."""
    layout.set_text(text, -1)
    layout.set_width(int(w * Pango.SCALE))
    layout.set_wrap(Pango.WrapMode.WORD_CHAR)
    tw, th = layout.get_pixel_size()
    # If single line and overflows width, scale down
    if tw > w:
        font_size = max(1, int(font_size * w / tw))
        layout.set_font_description(make_font_desc(font_entry, font_size))
        layout.set_text(text, -1)
    return font_size


def _draw_native_straight(cr, text, font_entry, x, y, w, h, params):
    """
    Render straight text using native Pango — proper kerning, hinting, subpixel.
    Handles alignment via Pango.Alignment. Vertically centres within bbox.
    """
    effects = params.get("effects", {})
    font_size_ratio = params.get("font_size_ratio", 1.0)
    alignment = params.get("alignment", "center")
    global_rotation = params.get("rotation", 0)
    requested_style = params.get("style")
    intended_lines = params.get("intended_lines", max(len(text.split('\n')), 1))
    role = params.get("role", "")
    # Allow wrapping for tagline/body even if lines=1 to prevent extreme scale-down
    allow_wrap = intended_lines > 1 or role in ("tagline", "body", "subheading")

    font_size = max(1, int((h / intended_lines) * font_size_ratio))
    layout = _make_pango_layout(cr, font_entry, font_size, requested_style)

    if allow_wrap and '\n' not in text:
        # Let Pango wrap at the intended line count by constraining width
        layout.set_width(int(w * Pango.SCALE))
        layout.set_wrap(Pango.WrapMode.WORD_CHAR)
        layout.set_text(text, -1)
        tw, th = layout.get_pixel_size()
        # Scale down if it wrapped to more lines than intended
        while th > h and font_size > 1:
            font_size = max(1, int(font_size * h / th))
            layout.set_font_description(make_font_desc(font_entry, font_size, requested_style))
            layout.set_text(text, -1)
            tw, th = layout.get_pixel_size()
    else:
        # Single line or explicit \n — measure unwrapped first
        layout.set_width(-1)
        layout.set_text(text, -1)
        tw, th = layout.get_pixel_size()

        # Scale down if wider than bbox
        if tw > w:
            font_size = max(1, int(font_size * w / tw))
            layout.set_font_description(make_font_desc(font_entry, font_size, requested_style))
            layout.set_text(text, -1)
            tw, th = layout.get_pixel_size()

        # Scale down until text fits height
        while th > h and font_size > 1:
            font_size = max(1, int(font_size * h / th))
            layout.set_font_description(make_font_desc(font_entry, font_size, requested_style))
            layout.set_text(text, -1)
            tw, th = layout.get_pixel_size()

    # Now apply alignment and width for final render
    pango_align = {
        "left":   Pango.Alignment.LEFT,
        "right":  Pango.Alignment.RIGHT,
        "center": Pango.Alignment.CENTER,
    }.get(alignment, Pango.Alignment.CENTER)
    layout.set_alignment(pango_align)
    layout.set_width(int(w * Pango.SCALE))
    tw, th = layout.get_pixel_size()

    # Re-check after width constraint — Pango may wrap due to kerning/rounding
    while th > h and font_size > 1:
        font_size = max(1, int(font_size * h / th))
        layout.set_font_description(make_font_desc(font_entry, font_size, requested_style))
        layout.set_text(text, -1)
        tw, th = layout.get_pixel_size()

    record = params.get("_record_fitted_size")
    if record:
        record(font_size)

    # Record the actual measured text height so the SVG writer can size its
    # flowRegion rect to exactly the space Pango used.
    record_th = params.get("_record_text_height")
    if record_th:
        record_th(th)

    # Vertically centre within bbox
    text_y = y + (h - th) / 2

    if global_rotation != 0:
        cr.save()
        cx, cy = x + w/2, y + h/2
        cr.translate(cx, cy)
        cr.rotate(-math.radians(global_rotation))
        cr.translate(-cx, -cy)

    if "background" in effects:
        _draw_text_background(cr, x, text_y, w, th, effects["background"])

    if "shadow" in effects:
        shadow = effects["shadow"]
        cr.move_to(x, text_y)
        apply_shadow(cr, layout,
                     shadow.get("offset", (2, 2))[0],
                     shadow.get("offset", (2, 2))[1],
                     shadow.get("blur", 0),
                     shadow.get("color", (0, 0, 0)),
                     shadow.get("alpha", 0.5))

    # Outline stroked first, fill drawn on top
    if "outline" in effects:
        cr.move_to(x, text_y)
        outline = effects["outline"]
        apply_outline(cr, layout, outline.get("width", 2), outline.get("color", (0, 0, 0)))

    cr.move_to(x, text_y)
    if "gradient" in effects:
        if not apply_gradient(cr, x, text_y, tw, th, effects["gradient"]):
            pass  # keep existing source color
    PangoCairo.show_layout(cr, layout)

    if global_rotation != 0:
        cr.restore()


def _draw_native_vertical(cr, text, font_entry, x, y, w, h, params):
    """
    Render vertical text character by character using Pango for each char,
    but stacked vertically rather than positioned by an engine.
    """
    effects = params.get("effects", {})
    font_size_ratio = params.get("font_size_ratio", 1.0)
    spacing = params.get("spacing", 0)
    top_to_bottom = params.get("top_to_bottom", True)
    global_rotation = params.get("rotation", 0)
    requested_style = params.get("style")

    font_size = max(1, int(h * font_size_ratio))
    layout = _make_pango_layout(cr, font_entry, font_size, requested_style)

    record = params.get("_record_fitted_size")
    if record:
        record(font_size)

    # Measure all chars
    char_sizes = []
    for char in text:
        layout.set_text(char, -1)
        cw, ch = layout.get_pixel_size()
        char_sizes.append((char, cw, ch))

    total_h = sum(ch for _, _, ch in char_sizes) + spacing * (len(char_sizes) - 1)
    current_y = y + (h - total_h) / 2 if top_to_bottom else y + h - (h - total_h) / 2

    if global_rotation != 0:
        cr.save()
        cx, cy = x + w/2, y + h/2
        cr.translate(cx, cy)
        cr.rotate(-math.radians(global_rotation))
        cr.translate(-cx, -cy)

    if "background" in effects:
        _draw_text_background(cr, x, y, w, h, effects["background"])

    for char, cw, ch in char_sizes:
        layout.set_text(char, -1)
        char_x = x + (w - cw) / 2
        char_y = current_y if top_to_bottom else current_y - ch

        if "shadow" in effects:
            shadow = effects["shadow"]
            cr.move_to(char_x, char_y)
            apply_shadow(cr, layout,
                         shadow.get("offset", (2, 2))[0],
                         shadow.get("offset", (2, 2))[1],
                         shadow.get("blur", 0),
                         shadow.get("color", (0, 0, 0)),
                         shadow.get("alpha", 0.5))

        if "outline" in effects:
            cr.move_to(char_x, char_y)
            outline = effects["outline"]
            apply_outline(cr, layout, outline.get("width", 2), outline.get("color", (0, 0, 0)))

        cr.move_to(char_x, char_y)
        PangoCairo.show_layout(cr, layout)
        current_y += (ch + spacing) if top_to_bottom else -(ch + spacing)

    if global_rotation != 0:
        cr.restore()


# -----------------------------
# EXOTIC PER-CHARACTER RENDERING
# -----------------------------

def _draw_exotic(cr, text, font_entry, x, y, w, h, params):
    """
    Render exotic layouts (arc, wavy, circle) by placing each character
    individually at its computed position and rotation.
    """
    effects = params.get("effects", {})
    font_size_ratio = params.get("font_size_ratio", 1.0)
    layout_type = params.get("layout", "straight")
    global_rotation = params.get("rotation", 0)
    requested_style = params.get("style")

    font_size = max(1, int(h * font_size_ratio))
    layout = _make_pango_layout(cr, font_entry, font_size, requested_style)

    # Measure each character
    char_metrics = []
    for char in text:
        layout.set_text(char, -1)
        cw, ch = layout.get_pixel_size()
        char_metrics.append({"width": cw, "height": ch})

    # Scale down if total width overflows
    total_width = sum(m["width"] for m in char_metrics)
    if total_width > w:
        font_size = max(1, int(font_size * w / total_width))
        layout.set_font_description(make_font_desc(font_entry, font_size, requested_style))
        char_metrics = []
        for char in text:
            layout.set_text(char, -1)
            cw, ch = layout.get_pixel_size()
            char_metrics.append({"width": cw, "height": ch})

    engine = LAYOUT_ENGINES.get(layout_type)
    if engine is None:
        # Fallback to straight if engine not found
        _draw_native_straight(cr, text, font_entry, x, y, w, h, params)
        return

    positions = engine(text, char_metrics, x, y, w, h, params)

    # Scale down if positions exceed bbox height
    if positions:
        max_ch = max(m["height"] for m in char_metrics)
        actual_h = max(p["y"] for p in positions) - min(p["y"] for p in positions) + max_ch
        if actual_h > h and font_size > 1:
            font_size = max(1, int(font_size * h / actual_h))
            layout.set_font_description(make_font_desc(font_entry, font_size, requested_style))
            char_metrics = []
            for char in text:
                layout.set_text(char, -1)
                cw, ch = layout.get_pixel_size()
                char_metrics.append({"width": cw, "height": ch})
            positions = engine(text, char_metrics, x, y, w, h, params)

    if "background" in effects:
        _draw_text_background(cr, x, y, w, h, effects["background"])

    if global_rotation != 0:
        cr.save()
        cx, cy = x + w/2, y + h/2
        cr.translate(cx, cy)
        cr.rotate(-math.radians(global_rotation))
        cr.translate(-cx, -cy)

    for i, char in enumerate(text):
        layout.set_text(char, -1)
        cw, ch = char_metrics[i]["width"], char_metrics[i]["height"]
        pos = positions[i]

        cr.save()
        cr.translate(pos["x"], pos["y"])
        cr.rotate(pos["rotation"])

        if "shadow" in effects:
            shadow = effects["shadow"]
            cr.move_to(-cw/2, -ch/2)
            apply_shadow(cr, layout,
                         shadow.get("offset", (2, 2))[0],
                         shadow.get("offset", (2, 2))[1],
                         shadow.get("blur", 0),
                         shadow.get("color", (0, 0, 0)),
                         shadow.get("alpha", 0.5))

        # Outline before fill
        if "outline" in effects:
            cr.move_to(-cw/2, -ch/2)
            outline = effects["outline"]
            apply_outline(cr, layout, outline.get("width", 2), outline.get("color", (0, 0, 0)))

        cr.move_to(-cw/2, -ch/2)
        if "gradient" in effects:
            if not apply_gradient(cr, -cw/2, -ch/2, cw, ch, effects["gradient"]):
                pass
        PangoCairo.show_layout(cr, layout)
        cr.restore()

    if global_rotation != 0:
        cr.restore()


# -----------------------------
# MAIN DRAW ENTRY POINT
# -----------------------------

def draw_text(cr, text, font_entry, x, y, w, h, params):
    """
    Route to the appropriate renderer based on layout type.

    straight/vertical → native Pango (high quality, proper kerning)
    arc/wavy/circle   → per-character exotic renderer
    """
    if not text:
        return

    layout_type = params.get("layout", "straight")

    if layout_type == "straight":
        # Native Pango handles multiline via \n directly
        _draw_native_straight(cr, text, font_entry, x, y, w, h, params)

    elif layout_type == "vertical":
        _draw_native_vertical(cr, text, font_entry, x, y, w, h, params)

    else:
        # Exotic: split on \n and render each line separately
        lines = text.split('\n')
        line_h = h / max(len(lines), 1)
        for i, line in enumerate(lines):
            if line.strip():
                line_params = {**params, "layout": layout_type}
                _draw_exotic(cr, line, font_entry, x, y + i * line_h, w, line_h, line_params)


# -----------------------------
# MAIN RENDER
# -----------------------------

def render_poster_cairo(
    poster_data,
    output_prefix="rendered",
    normalized_size=1000,
    output_dir="rendered/",
    show_bboxes=True,
    bbox_color=(1, 0, 0),
    bbox_line_width=2,
    render_svg=True,
    svg_background_path="/rendered/svg/",
    log_fn=None,
):
    def _log(msg):
        print(msg)
        if log_fn:
            log_fn(msg)

    font_library = _load_fonts()
    output_bytes_list = []

    for poster in poster_data:
        width, height = poster["size"]
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        cr = cairo.Context(surface)

        cr.set_source_rgba(0, 0, 0, 0)
        cr.rectangle(0, 0, width, height)
        cr.fill()

        poster_json = json.loads(poster["content"]) if isinstance(poster["content"], str) else poster["content"]

        for element in poster_json["elements"]:
            try:
                text = element["text"]
                font_info = element.get("font", {})
                family = font_info.get("family", "Archivo Black")

                requested_style = {
                    "weight": font_info.get("weight", "normal"),
                    "style": font_info.get("style", "normal"),
                    "stretch": font_info.get("stretch", "normal"),
                    "variant": font_info.get("variant", "normal"),
                }

                color = _normalize_color(element.get("color", [1, 1, 1]))
                color_hex = "#{:02x}{:02x}{:02x}".format(
                    int(color[0]*255), int(color[1]*255), int(color[2]*255))

                try:
                    font_entry = get_font(font_library, family, "Regular")
                except Exception as e:
                    _log(f"Render ERROR: font '{family}' not found — {e}. Available: {list(font_library.keys())[:10]}")
                    raise

                norm_x0, norm_y0, norm_x1, norm_y1 = element["bbox"]
                x1 = norm_x0 / normalized_size * width
                y1 = norm_y0 / normalized_size * height
                x2 = norm_x1 / normalized_size * width
                y2 = norm_y1 / normalized_size * height
                box_w = x2 - x1
                box_h = y2 - y1

                layout_type = element.get("layout", "straight")
                font_size_ratio = element.get("font_size_ratio", 0.8)
                intended_lines = element.get("lines", max(text.count("\n") + 1, 1))
                approx_font_size = max(1, int((box_h / intended_lines) * font_size_ratio))
                element["resolved_font_size_px"] = approx_font_size
                element["resolved_font_family"] = font_entry.family
                element["resolved_font_style"] = font_entry.style
                element["resolved_font_path"] = str(font_entry.path)

                _log(
                    f"Render element {element.get('order', '?')} ({element.get('role', '?')}): "
                    f"'{text[:40]}{'…' if len(text)>40 else ''}' | "
                    f"font={font_entry.family} weight={requested_style['weight']} | "
                    f"color={color_hex} | layout={layout_type} | "
                    f"bbox=[{norm_x0},{norm_y0},{norm_x1},{norm_y1}] "
                    f"({int(box_w)}x{int(box_h)}px) | "
                    f"~font_size={approx_font_size}px (ratio={font_size_ratio})"
                )

                if show_bboxes:
                    cr.save()
                    cr.set_source_rgba(*bbox_color)
                    cr.set_line_width(bbox_line_width)
                    cr.rectangle(x1, y1, box_w, box_h)
                    cr.stroke()
                    cr.restore()

                params = {
                    "layout":              layout_type,
                    "font_size_ratio":     font_size_ratio,
                    "intended_lines":      intended_lines,
                    "role":                element.get("role", ""),
                    "rotation":            element.get("rotation", 0),
                    "sagitta_fraction":    element.get("sagitta_fraction", 0.25),
                    "max_letter_rotation": element.get("max_letter_rotation", 10),
                    "direction":           element.get("direction", "down"),
                    "vertical_offset":     element.get("vertical_offset", 0),
                    "wave_cycles":         element.get("wave_cycles", 2),
                    "amplitude_fraction":  element.get("amplitude_fraction", 0.3),
                    "top_to_bottom":       element.get("top_to_bottom", True),
                    "spacing":             element.get("spacing", 0),
                    "start_angle":         element.get("start_angle", -90),
                    "alignment":           element.get("alignment", "center"),
                    "effects":             {k: v for k, v in (element.get("effects") if isinstance(element.get("effects"), dict) else {}).items() if isinstance(v, dict)},
                    "style":               requested_style,
                    # Callback the draw funcs use to record their final fitted
                    # font size, so the sidecar can emit accurate SVG sizing.
                    "_record_fitted_size":  lambda px, el=element: el.__setitem__("resolved_font_size_px", int(px)),
                    # Records the measured text-block height for SVG region sizing.
                    "_record_text_height":  lambda th, el=element: el.__setitem__("resolved_text_height_px", int(th)),
                }

                if "curve_strength" in element:
                    strength_map = {"subtle": 0.1, "medium": 0.25, "strong": 0.4}
                    params["sagitta_fraction"] = strength_map.get(element["curve_strength"], 0.25)

                cr.save()
                if not params["effects"].get("gradient"):
                    cr.set_source_rgba(color[0], color[1], color[2], 1.0)
                draw_text(cr, text, font_entry, x1, y1, box_w, box_h, params)
                cr.restore()

            except Exception as e:
                _log(f"Render ERROR: failed to render element {element.get('order','?')} "
                     f"'{element.get('text', '')[:40]}': {e}")
                continue

        buf = BytesIO()
        surface.write_to_png(buf)
        buf.seek(0)
        png_bytes = buf.read()
        output_bytes_list.append(png_bytes)

        os.makedirs(output_dir, exist_ok=True)

        poster_id = poster_json.get("poster_id") or poster.get("poster_id", "unknown")
        output_path = os.path.join(output_dir, f"{output_prefix}_{poster_id}.png")
        with open(output_path, "wb") as f:
            f.write(png_bytes)
        _log(f"Render: saved PNG → {output_path}")


    return output_bytes_list[0] if len(output_bytes_list) == 1 else output_bytes_list
    