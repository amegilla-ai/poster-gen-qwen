"""Staged retrieval over the layout template index.

Matches templates to an input poster in role-priority order: headlines must fit
well first, then subheadings, then body/header/footer/annotation. Within the
surviving pool, style tag overlap ranks templates.

Rationale: a template with a perfect body fit but wrong headline sizing
produces a bad poster. Layout-dominant elements (headlines) must be visually
compatible; less-dominant elements tolerate looser matches.
"""
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Role priority: higher = filtered first / weighted more.
ROLE_PRIORITY = {
    "headline": 3,
    "header": 3,
    "subheading": 2,
    "body": 2,
    "footer": 1,
    "annotation": 1,
}

# Allowed soft substitutions when comparing roles (input_role, template_role) -> penalty factor
ROLE_SUBSTITUTIONS = {
    ("subheading", "body"): 0.7,
    ("body", "subheading"): 0.7,
    ("annotation", "footer"): 0.7,
    ("footer", "annotation"): 0.7,
    ("header", "headline"): 0.7,
    ("headline", "header"): 0.7,
}


def _norm_sim(a: float, b: float) -> float:
    """exp(-2*rel_gap). 0 gap=1.0, 50% gap=0.37, 100% gap=0.14."""
    a = max(0, a)
    b = max(0, b)
    m = max(a, b, 1)
    return math.exp(-2.0 * abs(a - b) / m)


def _slot_text_sim(a: dict, b: dict) -> float:
    metrics = ("word_count", "chars_count", "lines")
    return sum(_norm_sim(a.get(m, 0), b.get(m, 0)) for m in metrics) / len(metrics)


def _group_by_role(slots: List[dict]) -> Dict[str, List[dict]]:
    out = defaultdict(list)
    for s in slots:
        out[s.get("role", "body")].append(s)
    return out


def _role_fit(in_slots_by_role: Dict[str, List[dict]],
              t_slots_by_role: Dict[str, List[dict]],
              role: str) -> Tuple[bool, float]:
    """For a given role, do the input and template have matching count?
    If yes, return (True, mean text similarity over best slot-pairing).
    If no, return (False, 0).

    Allows soft substitutions: if the input wants 'subheading' and the template
    has none but has extra 'body' slots, try matching against those with penalty.
    """
    in_s = in_slots_by_role.get(role, [])
    t_s = t_slots_by_role.get(role, [])

    if len(in_s) != len(t_s):
        # Try substitution pool: e.g. subheading<->body, header<->headline
        sub_target = None
        for (inrole, trole), _penalty in ROLE_SUBSTITUTIONS.items():
            if inrole == role and len(in_s) == len(t_slots_by_role.get(trole, [])):
                sub_target = (trole, _penalty)
                break
        if not sub_target:
            return False, 0.0
        trole, penalty = sub_target
        t_s = t_slots_by_role.get(trole, [])
    else:
        penalty = 1.0

    if not in_s:
        return True, 1.0  # both zero of this role = trivially fit

    # Pair input slots to template slots in order (they share 'order' ascending)
    sims = [_slot_text_sim(a, b) for a, b in zip(in_s, t_s)]
    return True, penalty * (sum(sims) / len(sims))


def _style_overlap(a: List[str], b: List[str]) -> float:
    sa, sb = set(a or []), set(b or [])
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _is_layout_near_duplicate(a: List[dict], b: List[dict], tol: int = 40) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        bx, by = x.get("bbox"), y.get("bbox")
        if not bx or not by:
            return False
        if any(abs(bx[i] - by[i]) > tol for i in range(4)):
            return False
    return True


class LayoutRetriever:
    """Staged retrieval: filter by role in priority order, rank survivors by style."""

    def __init__(self, index_path: Path,
                 text_fit_floor: float = 0.35,
                 min_pool: int = 20):
        self.index_path = Path(index_path)
        # Any role that requires a fit score below this fails the stage.
        self.text_fit_floor = text_fit_floor
        # If a stage reduces survivors below this, relax the floor for that stage only.
        self.min_pool = min_pool
        self._entries: List[dict] = self._load()

    def _load(self) -> List[dict]:
        entries = []
        with self.index_path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
        return entries

    def __len__(self):
        return len(self._entries)

    def _extract_input(self, poster_json: dict) -> List[dict]:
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

    def _ordered_roles(self, in_by_role: Dict[str, List[dict]]) -> List[str]:
        """Roles present in input, ordered by (priority desc, count desc)."""
        roles = [(r, ROLE_PRIORITY.get(r, 1), len(s)) for r, s in in_by_role.items() if s]
        roles.sort(key=lambda x: (-x[1], -x[2]))
        return [r for r, _, _ in roles]

    def _stage_filter(self, candidates: List[Tuple[float, dict]],
                      in_by_role: Dict[str, List[dict]],
                      role: str, floor: float) -> List[Tuple[float, dict]]:
        """Filter candidates by fit for a specific role. Each candidate's running
        score is multiplied by the role fit (so compounded across stages).
        """
        out = []
        for running_score, t in candidates:
            t_by_role = _group_by_role(t.get("slots", []))
            ok, fit = _role_fit(in_by_role, t_by_role, role)
            if not ok or fit < floor:
                continue
            out.append((running_score * fit, t))
        return out

    def retrieve_top_k(self, poster_json: dict, design_data: dict,
                       k: int = 4, exclude_id: Optional[str] = None,
                       element_count_flex: int = 0,
                       sampling_temperature: float = 0.0,
                       seed: Optional[int] = None,
                       style_weight: float = 0.4) -> List[dict]:
        """Return up to K templates after cascaded role-priority filtering.

        Pipeline:
            1. Pre-filter: exclude_id + element_count within flex.
            2. For each role (priority-ordered), keep candidates whose same-role
               slot text fit >= text_fit_floor. If pool drops below min_pool,
               progressively relax the floor for that stage only.
            3. Final score = compounded_text_fit * (1 + style_weight * style_overlap).
            4. Optional softmax sampling over top pool for variety across variants.
            5. Diversity filter to avoid duplicate layouts in picks.
        """
        in_slots = self._extract_input(poster_json)
        in_by_role = _group_by_role(in_slots)
        n_in = len(in_slots)

        # Pre-filter
        candidates: List[Tuple[float, dict]] = []
        for t in self._entries:
            if exclude_id and t.get("id") == exclude_id:
                continue
            if abs(t.get("element_count", 0) - n_in) > element_count_flex:
                continue
            candidates.append((1.0, t))

        # Cascaded role filters
        roles_in_priority = self._ordered_roles(in_by_role)
        for role in roles_in_priority:
            floor = self.text_fit_floor
            attempt = self._stage_filter(candidates, in_by_role, role, floor)
            # Relax floor if pool too small
            while len(attempt) < self.min_pool and floor > 0.0:
                floor = max(0.0, floor - 0.1)
                attempt = self._stage_filter(candidates, in_by_role, role, floor)
            candidates = attempt
            if not candidates:
                break

        if not candidates:
            return []

        # Final rerank: apply style overlap bonus
        in_style = design_data.get("style_tags", [])
        reranked = []
        for running_score, t in candidates:
            style = _style_overlap(in_style, t.get("style_tags", []))
            final = running_score * (1.0 + style_weight * style)
            reranked.append((final, t))
        reranked.sort(key=lambda x: x[0], reverse=True)

        # Optional softmax sampling for variant diversity
        if sampling_temperature > 0.0 and len(reranked) > k:
            pool = reranked[: max(k * 3, 12)]
            rng = random.Random(seed)
            top = pool[0][0]
            weights = [math.exp((s - top) / sampling_temperature) for s, _ in pool]
            chosen = []
            remaining = list(zip(weights, pool))
            while remaining and len(chosen) < len(pool):
                total = sum(w for w, _ in remaining)
                r = rng.random() * total
                acc = 0.0
                idx = 0
                for i, (w, _) in enumerate(remaining):
                    acc += w
                    if acc >= r:
                        idx = i
                        break
                _, item = remaining.pop(idx)
                chosen.append(item)
            reranked = chosen

        # Diversity filter + pick K
        picked: List[dict] = []
        for s, t in reranked:
            if len(picked) >= k:
                break
            if any(_is_layout_near_duplicate(t["layout"], p["layout"]) for p in picked):
                continue
            entry = dict(t)
            entry["score"] = s
            picked.append(entry)

        return picked
