"""Structural filter + archetype-diverse selection for the visual-pick path.

Selects a small set of layout templates that:
  1. Structurally match the target (element count + role composition).
  2. Are visually DIVERSE from each other (different archetypes).

The predicted compositions are then shown to the VLM as a contact sheet to
pick from. The archetype signature is derived from bbox positions on the
canvas, so diversity means "different compositional patterns" (top-anchored,
bottom-anchored, edge-hugging, tight-centered, etc.).
"""
import datetime as _dt
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

EXCEPTIONS_LOG_PATH = Path("logs/template_selection_exceptions.jsonl")
SELECTIONS_LOG_PATH = Path("logs/template_selections.jsonl")


_STYLE_SUFFIX_STRIP = {"animation_style", "cartoon_style", "graphic_style"}

# Fold near-duplicate surface forms onto one canonical tag.
# Canonical was chosen by corpus frequency (see tools inspection 2026-04-17).
# `theatre` vs `theatrical` are intentionally NOT aliased - they carry distinct
# meanings (subject-matter vs visual register) and co-occur 22 times.
_TAG_ALIASES = {
    "flat_colour": "flat_color",
    "full_color": "full_colour",
    "portrait": "portraiture",
    "illustrated": "illustration",
    "graphic": "graphic_design",
    "education": "educational",
    "architecture": "architectural",
    "australia": "australian",
    "comic_book": "comic_style",
}


def normalize_tag(t: str) -> str:
    if not t:
        return t
    t = t.strip().lower()
    t = re.sub(r"[\s\-]+", "_", t)
    t = re.sub(r"_+", "_", t)
    if t in _STYLE_SUFFIX_STRIP:
        t = t[: -len("_style")]
    return _TAG_ALIASES.get(t, t)


def _tag_vocabulary_from_index(entries: List[dict]) -> set:
    vocab = set()
    for e in entries:
        for t in e.get("style_tags", []) or []:
            vocab.add(normalize_tag(t))
    return vocab


# Role substitutions allowed when matching target role composition to a template.
# Format: input_role -> list of template roles that can substitute (in priority order).
# Priority: major content roles (headline, subheading, body) claim their
# natural slots before auxiliary roles (footer, annotation, header) may
# substitute upward. Headline may use a header slot if needed; body may use
# a subheading slot; the reverse is NOT allowed so auxiliary/secondary roles
# can't steal a primary slot.
ROLE_EQUIVALENCES = {
    "headline": ["headline", "header"],
    "subheading": ["subheading"],
    "body": ["body", "subheading"],
    "header": ["header"],
    "footer": ["footer", "annotation"],
    "annotation": ["annotation", "footer"],
    # Common synonyms callers may supply that aren't in the training data
    "tagline": ["footer", "annotation"],
    "subtitle": ["subheading"],
    "byline": ["annotation", "footer"],
    "caption": ["annotation", "footer"],
    "cta": ["footer", "annotation"],
}


def _role_multiset(slots: List[dict]) -> Counter:
    return Counter(s.get("role", "body") for s in slots)


def _role_composition_matches(target_roles: Counter,
                              template_roles: Counter) -> bool:
    """True if template's role counts can cover target's, allowing the
    substitutions in ROLE_EQUIVALENCES."""
    # Greedy: for each target role, consume from template (exact first, then subs).
    remaining = Counter(template_roles)
    for role, need in target_roles.items():
        subs = ROLE_EQUIVALENCES.get(role, [role])
        for sub in subs:
            take = min(need, remaining.get(sub, 0))
            remaining[sub] -= take
            need -= take
            if need == 0:
                break
        if need > 0:
            return False
    return True


def _layout_archetype(layout: List[dict]) -> Tuple:
    """Derive a coarse signature describing the compositional style.

    Bins positions/extents so visually-similar layouts share the same tuple.
    The granularity is intentionally rough so distinct archetypes cluster.
    """
    if not layout:
        return ()

    def _bin(v, size):
        return int(max(0, min(9, v // size)))

    bboxes = [el.get("bbox") for el in layout if el.get("bbox")]
    if not bboxes:
        return ()

    # Canvas divided into 10 bins per axis.
    centroids_y = [((b[1] + b[3]) // 2) for b in bboxes]
    centroids_x = [((b[0] + b[2]) // 2) for b in bboxes]
    widths = [b[2] - b[0] for b in bboxes]
    heights = [b[3] - b[1] for b in bboxes]

    min_y_bin = _bin(min(centroids_y), 100)
    max_y_bin = _bin(max(centroids_y), 100)
    spread_y_bin = _bin(max(centroids_y) - min(centroids_y), 150)
    mean_x_bin = _bin(sum(centroids_x) // len(centroids_x), 100)
    max_w_bin = _bin(max(widths), 150)
    mean_h_bin = _bin(sum(heights) // len(heights), 150)

    # Edge-hugging indicator (any box touches canvas edges)
    touches_left = any(b[0] <= 20 for b in bboxes)
    touches_right = any(b[2] >= 980 for b in bboxes)
    touches_top = any(b[1] <= 20 for b in bboxes)
    touches_bottom = any(b[3] >= 980 for b in bboxes)

    # Any rotated element
    has_rot = any(abs(float(el.get("rotation", 0) or 0)) >= 1 for el in layout)

    # Thin vertical strip (width << height, on edge)
    has_vert_strip = any(
        (b[2] - b[0]) <= 100 and (b[3] - b[1]) >= 200 and (b[0] <= 20 or b[2] >= 980)
        for b in bboxes
    )

    return (
        min_y_bin, max_y_bin, spread_y_bin, mean_x_bin, max_w_bin, mean_h_bin,
        int(touches_left), int(touches_right), int(touches_top), int(touches_bottom),
        int(has_rot), int(has_vert_strip),
    )


def _archetype_key_level(sig: Tuple, level: int) -> Tuple:
    """Return a coarsened archetype key at a given level.

    Level 0 uses the full signature (all features) - strictest.
    Higher levels drop features, producing fewer distinct keys.
    """
    if not sig:
        return ()
    if level <= 0:
        return sig
    # Drop finer features progressively.
    # Order chosen so the "interesting" features (edge touches, rotation, vertical
    # strip) are retained longest.
    drop_order = [2, 5, 3, 4, 0, 1]  # indices into sig
    to_drop = set(drop_order[: min(level, len(drop_order))])
    return tuple(v for i, v in enumerate(sig) if i not in to_drop)


# Per-role bbox capacity thresholds for pass-4 fallback. Calibrated from
# data/layout_index.jsonl via tools/calibrate_capacity_thresholds.py (p25 of
# bbox_area/chars and bbox_height/lines across 1038 training posters).
# Roles not listed fall back to BBOX_CAPACITY_DEFAULTS.
BBOX_CAPACITY_DEFAULTS = {"area_per_char": 300.0, "min_height_per_line": 25}
BBOX_CAPACITY_BY_ROLE: Dict[str, Dict[str, float]] = {
    "body":       {"area_per_char": 293.0,  "min_height_per_line": 20},
    "headline":   {"area_per_char": 2160.0, "min_height_per_line": 50},
    "subheading": {"area_per_char": 740.0,  "min_height_per_line": 30},
    "footer":     {"area_per_char": 308.0,  "min_height_per_line": 24},
    "annotation": {"area_per_char": 154.0,  "min_height_per_line": 20},
    "header":     {"area_per_char": 700.0,  "min_height_per_line": 31},
    "tagline":    {"area_per_char": 2200.0, "min_height_per_line": 80},
}


def _match_slot_to_target(target_el: dict, slot_el: dict,
                          chars_factor: float, lines_buffer: int,
                          layout_el: Optional[dict] = None) -> bool:
    """True if this template slot can host this target element under the
    current cascade settings. Assumes role compatibility has already been
    verified by the caller (assignment-time check), or should be checked here
    when called in isolation.

    Dual check:
      - EITHER the slot's recorded chars/lines cover the target under
        the cascade's chars_factor / lines_buffer (trusts the index),
      - OR the slot's bbox area is physically large enough to host the
        target at role-appropriate sizing (trusts the geometry).
    The geometric check catches hero-sized bboxes whose indexed
    chars_count reflects a SHORT original text ("CHAGALL" = 7 chars)
    but whose real capacity is much larger.
    """
    t_chars = target_el.get("chars_count", 0) or 0
    t_lines = target_el.get("lines", 1) or 1
    s_chars = slot_el.get("chars_count", 0) or 0
    s_lines = slot_el.get("lines", 1) or 1

    # Path A: indexed chars/lines are sufficient.
    chars_ok = (t_chars == 0) or (t_chars <= s_chars * chars_factor)
    lines_ok = t_lines <= s_lines + lines_buffer
    if chars_ok and lines_ok:
        return True

    # Path B: bbox geometry is sufficient even when indexed chars are not.
    if layout_el is not None and _bbox_slot_hosts_target(target_el, layout_el):
        return True

    return False


# Role priority for assignment: headline claims slots before subheading, etc.
# Targets with higher-priority roles get first pick of template slots, so
# structural elements (headline, body) can't be starved by auxiliary elements
# that happen to appear earlier in the input JSON.
_ROLE_ASSIGNMENT_PRIORITY = [
    "headline",
    "subheading",
    "body",
    "header",
    "footer",
    "annotation",
    "tagline",
    "subtitle",
    "byline",
    "caption",
    "cta",
]


def _role_priority_index(role: str) -> int:
    try:
        return _ROLE_ASSIGNMENT_PRIORITY.index(role)
    except ValueError:
        return len(_ROLE_ASSIGNMENT_PRIORITY)


def _ordered_target_indices(target_slots: List[dict]) -> List[int]:
    """Return target indices ordered by role priority, ties broken by the
    target's own reading order (input JSON order).
    """
    indexed = list(enumerate(target_slots))
    indexed.sort(key=lambda pair: (
        _role_priority_index(pair[1].get("role", "body")),
        pair[1].get("order", pair[0]),
    ))
    return [i for i, _ in indexed]


def _assign_slots(target_slots: List[dict], template: dict,
                  chars_factor: float, lines_buffer: int) -> Optional[List[int]]:
    """Bipartite assignment of target elements to template slots, by role
    priority (headline first, then subheading, then body, etc.).

    Within each role, the LARGEST compatible slot (by bbox area) wins.
    This matters when a template has multiple slots for the same role of
    different sizes - e.g. a poster with a small top-left headline AND a
    huge hero headline. Our one target headline should claim the hero one.

    Compatibility is dual: either the slot's indexed chars/lines cover the
    target under the current cascade factor, OR the slot's bbox has
    geometric capacity. See `_match_slot_to_target` for details.

    Returns a list mapping target_index -> template_slot_index, or None if
    any target element cannot be satisfied. Template slots not chosen remain
    unused (template may have extras).
    """
    tmpl_slots = template.get("slots") or []
    tmpl_layout = template.get("layout") or []
    if not tmpl_slots:
        return None

    def _slot_area(j: int) -> int:
        if j >= len(tmpl_layout):
            return 0
        bb = tmpl_layout[j].get("bbox") or [0, 0, 0, 0]
        w = max(0, bb[2] - bb[0])
        h = max(0, bb[3] - bb[1])
        return w * h

    used = [False] * len(tmpl_slots)
    mapping: List[Optional[int]] = [None] * len(target_slots)
    for ti in _ordered_target_indices(target_slots):
        t = target_slots[ti]
        role = t.get("role", "body")
        subs = ROLE_EQUIVALENCES.get(role, [role])
        chosen = -1
        for sub in subs:
            best_area = -1
            for j, s in enumerate(tmpl_slots):
                if used[j]:
                    continue
                if s.get("role", "body") != sub:
                    continue
                layout_el = tmpl_layout[j] if j < len(tmpl_layout) else None
                if not _match_slot_to_target(t, s, chars_factor, lines_buffer,
                                             layout_el=layout_el):
                    continue
                a = _slot_area(j)
                if a > best_area:
                    best_area = a
                    chosen = j
            if chosen >= 0:
                break
        if chosen < 0:
            return None
        used[chosen] = True
        mapping[ti] = chosen
    return [m for m in mapping if m is not None] if None not in mapping else None


def _role_capacity(role: str) -> Dict[str, float]:
    return BBOX_CAPACITY_BY_ROLE.get(role, BBOX_CAPACITY_DEFAULTS)


def _bbox_slot_hosts_target(target_el: dict, layout_el: dict) -> bool:
    """Pass-4 fallback check: does the template's bbox have enough area AND
    height to host the target element's text at a role-appropriate font size,
    ignoring the slot's original chars/lines?
    """
    bb = layout_el.get("bbox")
    if not bb or len(bb) != 4:
        return False
    w = max(0, bb[2] - bb[0])
    h = max(0, bb[3] - bb[1])
    if w <= 0 or h <= 0:
        return False
    role = target_el.get("role", "body")
    cap = _role_capacity(role)
    t_chars = target_el.get("chars_count", 0) or 0
    t_lines = target_el.get("lines", 1) or 1
    required_area = t_chars * cap["area_per_char"]
    required_height = t_lines * cap["min_height_per_line"]
    return (w * h) >= required_area and h >= required_height


def _assign_slots_bbox(target_slots: List[dict], template: dict) -> Optional[List[int]]:
    """Pass-4 fallback assignment: by role priority, match target elements to
    template layout entries (which carry bbox info) using role compatibility +
    bbox capacity, ignoring slot chars/lines. Returns mapping into
    template['slots'] indexed the same way as template['layout'] (parallel
    arrays from the index builder).
    """
    layout_els = template.get("layout") or []
    if not layout_els:
        return None

    def _el_area(el: dict) -> int:
        bb = el.get("bbox") or [0, 0, 0, 0]
        w = max(0, bb[2] - bb[0])
        h = max(0, bb[3] - bb[1])
        return w * h

    used = [False] * len(layout_els)
    mapping: List[Optional[int]] = [None] * len(target_slots)
    for ti in _ordered_target_indices(target_slots):
        t = target_slots[ti]
        role = t.get("role", "body")
        subs = ROLE_EQUIVALENCES.get(role, [role])
        chosen = -1
        for sub in subs:
            # Largest compatible bbox wins within this sub-role.
            best_area = -1
            for j, el in enumerate(layout_els):
                if used[j]:
                    continue
                if el.get("role", "body") != sub:
                    continue
                if not _bbox_slot_hosts_target(t, el):
                    continue
                a = _el_area(el)
                if a > best_area:
                    best_area = a
                    chosen = j
            if chosen >= 0:
                break
        if chosen < 0:
            return None
        used[chosen] = True
        mapping[ti] = chosen
    return [m for m in mapping if m is not None] if None not in mapping else None


def _fit_score(target_slots: List[dict], template: dict, mapping: List[int]) -> float:
    """Mean fit score in [0, 1]: how snugly matched slots hold target text.
    1.0 = slot chars/lines fully cover target at original sizing.
    """
    tmpl_slots = template.get("slots") or []
    if not tmpl_slots or not mapping:
        return 0.0
    total = 0.0
    n = 0
    for i, t in enumerate(target_slots):
        if i >= len(mapping):
            break
        j = mapping[i]
        if j < 0 or j >= len(tmpl_slots):
            continue
        s = tmpl_slots[j]
        t_chars = max(1, t.get("chars_count", 0) or 0)
        t_lines = max(1, t.get("lines", 1) or 1)
        s_chars = s.get("chars_count", 0) or 0
        s_lines = s.get("lines", 1) or 1
        chars_ratio = min(1.0, s_chars / t_chars)
        lines_ratio = min(1.0, s_lines / t_lines)
        total += 0.5 * chars_ratio + 0.5 * lines_ratio
        n += 1
    return total / n if n else 0.0


_PRIMARY_ROLES_FOR_FIT = ("headline", "subheading", "body")


def _role_fit_score(target_roles: Counter, template_slots: List[dict]) -> float:
    """Penalise templates whose PRIMARY-role slot count greatly exceeds the
    target's. Excess auxiliary slots (footer, annotation, header, tagline
    substitutes) don't count - we care about unused primary-role geometry
    that visually "speaks for" content we won't place.

    Returns a value in (0.0, 1.0]. 1.0 = exact match on primary roles.
    """
    tmpl_roles = Counter(s.get("role", "body") for s in template_slots)
    excess = 0
    for role in _PRIMARY_ROLES_FOR_FIT:
        t = target_roles.get(role, 0)
        s = tmpl_roles.get(role, 0)
        if s > t:
            excess += s - t
    return 1.0 / (1.0 + excess)


def _per_role_nearest(target_slots: List[dict], entries: List[dict]) -> Dict[str, dict]:
    """For each target role, compute the max slot chars/lines that appears in
    ANY template slot with a compatible role. Used only for the exceptions log.
    """
    out: Dict[str, dict] = {}
    for t in target_slots:
        role = t.get("role", "body")
        subs = ROLE_EQUIVALENCES.get(role, [role])
        max_chars = 0
        max_lines = 0
        for e in entries:
            for s in e.get("slots", []):
                if s.get("role", "body") in subs:
                    max_chars = max(max_chars, s.get("chars_count", 0) or 0)
                    max_lines = max(max_lines, s.get("lines", 1) or 1)
        out[role] = {
            "target_chars": t.get("chars_count", 0) or 0,
            "max_slot_chars": max_chars,
            "target_lines": t.get("lines", 1) or 1,
            "max_slot_lines": max_lines,
        }
    return out


def _log_selection_exception(path: Path, payload: dict) -> None:
    """Append a JSON line to the exceptions log. Swallow I/O errors so a
    logging failure never blocks template selection."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, separators=(",", ":")) + "\n")
    except OSError:
        pass


class VisualLayoutRetriever:
    def __init__(self, index_path: Path, ratings_path: Optional[Path] = None):
        self.index_path = Path(index_path)
        # Default sidecar location: data/template_ratings.jsonl next to the index
        if ratings_path is None:
            ratings_path = self.index_path.parent / "template_ratings.jsonl"
        self.ratings_path = Path(ratings_path)
        self._ratings: Dict[str, str] = self._load_ratings()
        self._entries: List[dict] = self._load()
        self._tag_vocabulary: set = _tag_vocabulary_from_index(self._entries)

    def _load_ratings(self) -> Dict[str, str]:
        """Read per-template ratings from the sidecar file.

        Format: one JSON per line, {"id": "<template_id>", "rating": "preferred|rejected"}.
        Any line without a valid id or rating is skipped.
        Missing file is fine - all templates treated as unrated.
        """
        out: Dict[str, str] = {}
        if not self.ratings_path.exists():
            return out
        with self.ratings_path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tid = d.get("id")
                rating = d.get("rating")
                if tid and rating in ("preferred", "loved", "rejected"):
                    out[tid] = rating
        import logging
        counts = Counter(out.values())
        logging.getLogger(__name__).info(
            f"layout retrieval: loaded {len(out)} template ratings from "
            f"{self.ratings_path} - loved={counts.get('loved', 0)}, "
            f"preferred={counts.get('preferred', 0)}, "
            f"rejected={counts.get('rejected', 0)}"
        )
        return out

    def _load(self) -> List[dict]:
        """Load all index entries. Ratings are attached per-entry so ranking
        can prefer loved > preferred > unrated > rejected, but rejected
        templates are NOT removed - they can still surface when nothing better
        matches the target."""
        out = []
        with self.index_path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                raw = entry.get("style_tags") or []
                entry["style_tags"] = sorted({normalize_tag(t) for t in raw if t})
                r = self._ratings.get(entry.get("id"))
                if r:
                    entry["_rating"] = r
                out.append(entry)
        return out

    def __len__(self):
        return len(self._entries)

    def select(self, poster_json: dict, design_data: dict,
               k: int = 4,
               exclude_id: Optional[str] = None,
               min_style_overlap: float = 0.0,
               unrated_quota: int = 0) -> List[dict]:
        """Return up to K capacity-matching, archetype-diverse templates
        ranked by (shared_tags, fit_score, style_overlap).

        `unrated_quota` (default 0) reserves that many of the K output slots
        for UNRATED templates so the caller always sees exploration candidates
        alongside the usual rated/loved picks. Clamped to [0, k]. Setting 0
        preserves the original rating-weighted behaviour. When the unrated
        pool is smaller than the quota, the reserved slots fall back to the
        best remaining survivors (rated or not).

        Strategy:
          1. Structural pre-filter: element_count >= target, role composition covers target.
          2. Capacity cascade: each target element must map to a template slot
             whose chars/lines can host it. Cascade loosens chars_factor +
             lines_buffer until pool >= k*2, then falls back to bbox geometry.
          3. Style tag cascade: keep templates sharing the most style tags.
          4. Rank by (shared_tags, fit_score, style_overlap).
          5. Archetype-diverse pick across the ranked list.

        Templates carry extras: archetype, fit_score, style_overlap,
        shared_tags, _slot_mapping, _capacity_pass (1-4 or -1 for bbox).
        Returns [] if no template can host the target -> caller -> Plan B.
        """
        import logging
        logger = logging.getLogger(__name__)

        target_slots = self._extract_slots(poster_json)
        target_roles = Counter(s["role"] for s in target_slots)
        n_target = len(target_slots)
        raw_tags = [normalize_tag(t) for t in (design_data.get("style_tags", []) or []) if t]
        target_style = {t for t in raw_tags if t in self._tag_vocabulary}
        dropped = [t for t in raw_tags if t not in self._tag_vocabulary]
        if dropped:
            logger.info(
                f"visual-pick: dropped {len(dropped)} out-of-vocab tags: {dropped}; "
                f"kept {len(target_style)}: {sorted(target_style)}"
            )

        # 1) Structural pre-filter: element count and role composition.
        pre: List[Tuple[dict, Tuple, float, int]] = []
        for t in self._entries:
            if exclude_id and t.get("id") == exclude_id:
                continue
            if t.get("element_count", 0) < n_target:
                continue
            tmpl_roles = Counter(s.get("role", "body") for s in t.get("slots", []))
            if not _role_composition_matches(target_roles, tmpl_roles):
                continue
            arch = _layout_archetype(t.get("layout", []))
            tmpl_style = set(t.get("style_tags", []) or [])
            shared = len(target_style & tmpl_style)
            style_ovlp = (
                shared / len(target_style | tmpl_style)
                if (target_style | tmpl_style) else 0.0
            )
            pre.append((t, arch, style_ovlp, shared))

        if not pre:
            self._log_exception(poster_json, target_slots, target_style,
                                final_pass=-1, survivors=0)
            self._log_selection(poster_json, target_slots, target_style,
                                final_pass=-1, picked=[])
            return []

        # 2) Capacity cascade: assign target elements to template slots by
        # chars/lines. Each pass loosens. Pass 4 falls back to bbox geometry.
        min_pool = max(k * 2, 8)
        passes: List[Tuple[int, float, int]] = [
            (1, 1.00, 0),
            (2, 1.15, 1),
            (3, 1.30, 2),
        ]
        # row: (template, arch, style_ovlp, shared, mapping, fit_score, pass_id)
        survivors: List[Tuple[dict, Tuple, float, int, List[int], float, int]] = []
        chosen_pass = None
        for pass_id, cf, lb in passes:
            candidates = []
            for tmpl, arch, style_ovlp, shared in pre:
                mapping = _assign_slots(target_slots, tmpl, cf, lb)
                if mapping is None:
                    continue
                fs = _fit_score(target_slots, tmpl, mapping)
                candidates.append((tmpl, arch, style_ovlp, shared, mapping, fs, pass_id))
            if len(candidates) >= min_pool:
                survivors = candidates
                chosen_pass = pass_id
                break
            # Keep the best we saw in case we have to stop early below.
            if len(candidates) > len(survivors):
                survivors = candidates
                chosen_pass = pass_id

        if not survivors:
            # Pass 4: bbox-geometry fallback. Ignores slot chars/lines; uses
            # role-aware per-char area and per-line height on the template bbox.
            bbox_candidates = []
            for tmpl, arch, style_ovlp, shared in pre:
                mapping = _assign_slots_bbox(target_slots, tmpl)
                if mapping is None:
                    continue
                # Fit score falls back to 0.5 for bbox-matched entries (no
                # slot chars/lines to compare). Ranking uses tags first anyway.
                bbox_candidates.append(
                    (tmpl, arch, style_ovlp, shared, mapping, 0.5, -1)
                )
            survivors = bbox_candidates
            chosen_pass = -1

        if not survivors:
            self._log_exception(poster_json, target_slots, target_style,
                                final_pass=-1, survivors=0)
            self._log_selection(poster_json, target_slots, target_style,
                                final_pass=-1, picked=[])
            return []

        logger.info(
            f"visual-pick: capacity pass={chosen_pass} survivors={len(survivors)} "
            f"(of {len(pre)} pre-filtered)"
        )

        # If cascade fell through (pass 1 miss), log an exception for corpus review.
        if chosen_pass is None or chosen_pass in (2, 3, -1):
            self._log_exception(poster_json, target_slots, target_style,
                                final_pass=chosen_pass if chosen_pass is not None else -1,
                                survivors=len(survivors))

        # 3) Style-tag cascade: prefer templates sharing the MOST tags with
        # the target, walking the threshold down (including 0) until we have
        # at least (k * 3) candidates. Threshold=0 means "no tag filter" -
        # capacity-passing templates are always eligible even without tag overlap.
        min_style_pool = max(k * 3, 12)
        desired_min_shared = max(row[3] for row in survivors)
        filtered = survivors
        for shared_threshold in range(desired_min_shared, -1, -1):
            filtered = [row for row in survivors if row[3] >= shared_threshold]
            if len(filtered) >= min_style_pool:
                break
        if not filtered:
            filtered = survivors

        # 4) Rank the survivor pool by:
        #    a. shared_tags desc  (primary: style overlap count)
        #    b. role_fit_score desc  (primary-role count closeness)
        #    c. rating_score desc  (loved=+2, preferred=+1, unrated=0, rejected=-1)
        #       Lower-weight than tags/roles so ratings nudge rather than
        #       dominate - addresses the earlier concern that rating-as-primary
        #       distorted selection when the rated set was sparse.
        #    d. fit_score desc  (capacity tightness)
        #    e. style_overlap desc  (Jaccard)
        #    f. random per-poster tiebreaker  so equally-scored templates
        #       rotate across different posters instead of the same few
        #       always winning on insertion-order alone. Seeded by poster_id
        #       so reruns of the same brief pick the same templates.
        _rating_weight = {"loved": 2, "preferred": 1, "rejected": -1}

        def _role_fit(row) -> float:
            return _role_fit_score(target_roles, row[0].get("slots") or [])

        def _rating_score(row) -> int:
            return _rating_weight.get(row[0].get("_rating"), 0)

        poster_id = poster_json.get("poster_id") or ""
        rng = random.Random(hash(poster_id) & 0xFFFFFFFF)
        # Stable per-row jitter: key by the template's `id` field (its filename).
        # Same poster_id -> same jitter per template -> reproducible. Different
        # poster_id -> different jitter -> equal-scored templates rotate.
        jitter = {row[0].get("id"): rng.random() for row in filtered}

        # Round fit_score and style_overlap to 1 decimal so "close enough"
        # templates tie at the pre-jitter stage and rotation kicks in. Raw
        # floats make every tuple unique and jitter never fires. A 0.95 fit
        # and 0.91 fit are indistinguishable in practice.
        filtered.sort(
            key=lambda r: (
                r[3],                      # shared_tags (exact int)
                round(_role_fit(r), 1),    # role fit (quantised)
                _rating_score(r),          # rating (-1/0/1/2)
                round(r[5], 1),            # fit_score (quantised)
                round(r[2], 1),            # style_overlap (quantised)
                jitter.get(r[0].get("id"), 0.0),
            ),
            reverse=True,
        )
        survivors = filtered

        # 5) Archetype-diverse pick. Coarsen key if not enough distinct archetypes.
        def _decorate(row) -> dict:
            tmpl, arch, style_ovlp, shared, mapping, fs, pass_id = row
            entry = dict(tmpl)
            entry["archetype"] = arch
            entry["fit_score"] = fs
            entry["style_overlap"] = style_ovlp
            entry["shared_tags"] = shared
            entry["role_fit_score"] = _role_fit_score(
                target_roles, tmpl.get("slots") or []
            )
            entry["_slot_mapping"] = mapping
            entry["_capacity_pass"] = pass_id
            # _rating already copied from tmpl; normalise to None when absent
            entry["_rating"] = tmpl.get("_rating")
            return entry

        # Exploration quota: clamp to [0, k]. Split target count into rated
        # and unrated phases so the user always sees `unrated_quota` fresh
        # candidates in the output (guards against being stuck on the small
        # set of already-rated templates).
        q = max(0, min(unrated_quota, k))
        target_rated = k - q
        target_unrated = q

        def _archetype_pick(pool, need, seen_keys=None):
            """Archetype-diverse pick from `pool`, stopping at `need` picks.
            Walks increasing archetype coarsening levels until it can fill
            the quota. `seen_keys` carries across multiple calls so phase-2
            picks don't duplicate phase-1 archetype signatures.
            """
            if seen_keys is None:
                seen_keys = set()
            picked_rows = []
            for level in range(0, 7):
                local_seen = set(seen_keys)
                trial = []
                for row in pool:
                    key = _archetype_key_level(row[1], level)
                    if key in local_seen:
                        continue
                    local_seen.add(key)
                    trial.append(row)
                    if len(trial) >= need:
                        break
                if len(trial) >= need:
                    picked_rows = trial
                    seen_keys.update(local_seen)
                    break
                # Remember best partial in case level=6 still short
                if len(trial) > len(picked_rows):
                    picked_rows = trial
                    best_seen = local_seen
            else:
                seen_keys.update(best_seen)
            return picked_rows, seen_keys

        rated_pool = [r for r in survivors if r[0].get("_rating") in ("loved", "preferred")]
        unrated_pool = [r for r in survivors if r[0].get("_rating") is None]

        seen_archetypes: set = set()
        picked_rows: List = []

        # Phase 1: fill the rated slots from rated-only pool. If the rated
        # pool can't fill them, we'll backfill from the full pool below.
        if target_rated > 0:
            rated_picks, seen_archetypes = _archetype_pick(
                rated_pool, target_rated, seen_archetypes)
            picked_rows.extend(rated_picks)

        # Phase 2: fill the unrated slots from unrated-only pool, respecting
        # archetypes already used by phase-1 picks.
        if target_unrated > 0:
            unrated_picks, seen_archetypes = _archetype_pick(
                unrated_pool, target_unrated, seen_archetypes)
            picked_rows.extend(unrated_picks)

        # Backfill: if either pool was too thin to hit its quota, top up
        # from the full ranked pool (any rating) skipping anything already
        # picked.
        if len(picked_rows) < k:
            chosen_ids = {row[0].get("id") for row in picked_rows}
            for row in survivors:
                tid = row[0].get("id")
                if tid in chosen_ids:
                    continue
                picked_rows.append(row)
                chosen_ids.add(tid)
                if len(picked_rows) >= k:
                    break

        picked = [_decorate(row) for row in picked_rows]

        self._log_selection(poster_json, target_slots, target_style,
                            final_pass=chosen_pass if chosen_pass is not None else -1,
                            picked=picked)

        return picked

    def _log_exception(self, poster_json: dict, target_slots: List[dict],
                       target_style: set, final_pass: int, survivors: int) -> None:
        """Append a line to logs/template_selection_exceptions.jsonl when the
        strict capacity match missed. Used to surface corpus gaps over time.
        """
        payload = {
            "ts": _dt.datetime.now().isoformat(timespec="seconds"),
            "target_id": poster_json.get("id") or poster_json.get("poster_id"),
            "style_tags": sorted(target_style),
            "elements": [
                {
                    "role": s.get("role"),
                    "chars_count": s.get("chars_count"),
                    "lines": s.get("lines"),
                    "word_count": s.get("word_count"),
                }
                for s in target_slots
            ],
            "final_pass": final_pass,
            "survivors_at_final_pass": survivors,
            "per_role_nearest": _per_role_nearest(target_slots, self._entries),
        }
        _log_selection_exception(EXCEPTIONS_LOG_PATH, payload)

    def _log_selection(self, poster_json: dict, target_slots: List[dict],
                       target_style: set, final_pass: int,
                       picked: List[dict]) -> None:
        """Append a line to logs/template_selections.jsonl with the input
        target shape and the candidates offered to the VLM. One line per call.
        """
        payload = {
            "ts": _dt.datetime.now().isoformat(timespec="seconds"),
            "target_id": poster_json.get("id") or poster_json.get("poster_id"),
            "style_tags": sorted(target_style),
            "elements": [
                {
                    "role": s.get("role"),
                    "chars_count": s.get("chars_count"),
                    "lines": s.get("lines"),
                    "word_count": s.get("word_count"),
                }
                for s in target_slots
            ],
            "final_pass": final_pass,
            "offered": [
                {
                    "id": p.get("id"),
                    "shared_tags": p.get("shared_tags"),
                    "role_fit_score": round(p.get("role_fit_score", 0.0), 3),
                    "fit_score": round(p.get("fit_score", 0.0), 3),
                    "style_overlap": round(p.get("style_overlap", 0.0), 3),
                    "capacity_pass": p.get("_capacity_pass"),
                    "slot_mapping": p.get("_slot_mapping"),
                    "style_tags": p.get("style_tags"),
                }
                for p in picked
            ],
        }
        _log_selection_exception(SELECTIONS_LOG_PATH, payload)

    @staticmethod
    def _extract_slots(poster_json: dict) -> List[dict]:
        out = []
        for i, e in enumerate(poster_json.get("elements", [])):
            text = e.get("text", "")
            out.append({
                "order": e.get("order", i),
                "role": e.get("role", "body"),
                "word_count": e.get("word_count", len(text.split())),
                "chars_count": e.get("chars_count", len(text)),
                "lines": e.get("lines", 1),
            })
        return out
