"""Smoke-test the layout thumbnail + contact sheet renderer.

Picks 4 templates from the index and renders a contact sheet with the
Midnight Ramen target preview. Writes output to /tmp/contact_sheet.png.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generation.layout_thumbnail import (
    render_layout_thumbnail,
    compose_contact_sheet,
    save_image,
)


def main():
    with open("data/layout_index.jsonl") as f:
        entries = [json.loads(line) for line in f if line.strip()]

    # Grab 4 templates with 4 elements each
    four_elem = [e for e in entries if e["element_count"] == 4][:4]
    if len(four_elem) < 4:
        raise SystemExit("need 4 four-element templates in index")

    candidates = [render_layout_thumbnail(t["layout"], t["canvas"]) for t in four_elem]
    sheet = compose_contact_sheet(candidates)

    out = Path("/tmp/contact_sheet.png")
    save_image(sheet, out)
    print(f"wrote {out} ({sheet.width}x{sheet.height})")
    for i, t in enumerate(four_elem, 1):
        print(f"  #{i}: {t['id']}  roles={[el.get('role') for el in t['layout']]}")


if __name__ == "__main__":
    main()
