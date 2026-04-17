"""Derive a text-zone directive from a layout's element bboxes.

Projects bboxes onto a 3x3 grid of the normalized canvas, classifies each
cell as text-heavy or open, and emits a short prose directive that tells
FLUX.2 which regions to keep calm (for text readability) and which can
carry detailed subject matter.

Used when LAYOUT_FIRST_ENABLED is on, so the image prompt is conditioned
on the already-picked template's bbox distribution.
"""
from typing import List, Tuple


NORMALIZED = 1000


def _bbox_overlap_fraction(bbox: list, cell: Tuple[int, int, int, int]) -> float:
    """Fraction of the CELL covered by the bbox (0.0-1.0)."""
    bx0, by0, bx1, by1 = bbox
    cx0, cy0, cx1, cy1 = cell
    ox0 = max(bx0, cx0)
    oy0 = max(by0, cy0)
    ox1 = min(bx1, cx1)
    oy1 = min(by1, cy1)
    if ox1 <= ox0 or oy1 <= oy0:
        return 0.0
    overlap = (ox1 - ox0) * (oy1 - oy0)
    cell_area = (cx1 - cx0) * (cy1 - cy0)
    return overlap / max(cell_area, 1)


def _grid_coverage(elements: List[dict]) -> List[List[float]]:
    """Return 3x3 matrix of text coverage fractions (0.0-1.0 per cell)."""
    rows, cols = 3, 3
    step_x = NORMALIZED // cols
    step_y = NORMALIZED // rows
    grid = [[0.0] * cols for _ in range(rows)]
    for el in elements:
        bbox = el.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        for r in range(rows):
            for c in range(cols):
                cell = (c * step_x, r * step_y, (c + 1) * step_x, (r + 1) * step_y)
                grid[r][c] = min(1.0, grid[r][c] + _bbox_overlap_fraction(bbox, cell))
    return grid


def _summarize_zones(grid: List[List[float]], threshold: float = 0.25) -> dict:
    """Classify each of 9 cells as 'text' or 'open' by coverage threshold.
    Returns counts of text cells in each row and column region."""
    text_cells = [[grid[r][c] >= threshold for c in range(3)] for r in range(3)]
    row_counts = [sum(text_cells[r]) for r in range(3)]  # top, mid, bot
    col_counts = [sum(text_cells[r][c] for r in range(3)) for c in range(3)]  # L,C,R
    return {"row_counts": row_counts, "col_counts": col_counts,
            "total_text_cells": sum(row_counts)}


def directive_for_layout(layout: dict) -> str:
    """Return a short directive string to append to the image prompt, or
    empty string if the layout has no bbox signal. The directive describes
    which regions of the canvas should stay open (for text) and which can
    carry detailed subject matter, without asking FLUX to leave literal
    holes - instead it asks for calm backgrounds (sky, wall, ground)
    in the text zones."""
    elements = layout.get("elements") or []
    if not elements:
        return ""

    summary = _summarize_zones(_grid_coverage(elements))
    row_counts = summary["row_counts"]  # [top, mid, bot]
    col_counts = summary["col_counts"]  # [left, center, right]

    # Decide the dominant axis. A template with text stacked top+bottom
    # calls for a horizontal directive; a template with a side column of
    # text calls for a vertical directive.
    top, mid, bot = row_counts
    left, center, right = col_counts

    horizontal_spread = (top >= 1) + (bot >= 1)
    vertical_spread = (left >= 1) + (right >= 1)

    clauses = []

    if top >= 1 and mid == 0:
        clauses.append(
            "The upper third of the canvas should be visually calm - "
            "open sky, flat wall, or uncluttered background - to support a text block."
        )
    if bot >= 1 and mid == 0:
        clauses.append(
            "The lower third of the canvas should be visually calm - "
            "a simple horizon, ground plane, or flat surface - to support a text block."
        )
    if mid >= 1 and top == 0 and bot == 0:
        clauses.append(
            "The central band of the canvas should be dominated by flat or "
            "low-detail colour so a text block reads cleanly against it."
        )

    # Vertical-strip case: most text sits in one column
    if left >= 2 and right == 0:
        clauses.append(
            "The left quarter of the canvas should be kept as calm negative "
            "space - a wall, shadow, or flat colour field - for a vertical text block."
        )
    elif right >= 2 and left == 0:
        clauses.append(
            "The right quarter of the canvas should be kept as calm negative "
            "space - a wall, shadow, or flat colour field - for a vertical text block."
        )

    # If nothing triggered, fall back to a general directive based on total density
    if not clauses:
        if summary["total_text_cells"] >= 4:
            clauses.append(
                "Keep the overall composition airy with large areas of flat "
                "colour, sky, or simple background so text can be overlaid readably."
            )
        else:
            # Sparse text - no strong directive needed
            return ""

    return " ".join(clauses)
