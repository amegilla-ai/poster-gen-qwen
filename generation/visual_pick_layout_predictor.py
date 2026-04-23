"""Visual-pick layout predictor (Plan A).

Flow per request:
    1. Structural + archetype-diverse retrieval -> up to K candidate templates.
    2. Render each as a role-coded thumbnail, compose a numbered contact sheet.
    3. Send sheet + target description to a multimodal VLM endpoint (A3B etc).
    4. Parse the model's pick (index).
    5. Proportionally resize the picked template's bboxes to fit target text.
    6. Return layout elements in the existing schema.

If no candidates pass the structural filter, returns None so the caller can
invoke Plan B (a separate zero-shot or LoRA fallback).

This module is standalone: it does not import or modify the existing
LayoutPredictor or FewShotLayoutPredictor paths.
"""
import base64
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from generation.layout_visual_retrieval import VisualLayoutRetriever
from generation.layout_thumbnail import (
    render_layout_thumbnail,
    compose_contact_sheet,
    image_to_png_bytes,
)


logger = logging.getLogger(__name__)


def _ranking_schema(n: int) -> dict:
    return {
        "type": "object",
        "properties": {
            "ranking": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1, "maximum": n},
                "minItems": n, "maxItems": n,
            },
            "reason": {"type": "string"},
        },
        "required": ["ranking"],
    }


def _parse_ranking(text: str, n: int) -> Tuple[List[int], str]:
    """Parse {"ranking":[...], "reason":"..."}. Returns a deduped, valid
    permutation of 1..n; any missing indices are appended in natural order."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    last = text.rfind("}")
    if last != -1:
        text = text[: last + 1]
    obj = json.loads(text)
    raw = obj.get("ranking", [])
    reason = str(obj.get("reason", ""))

    # Sanitize: keep only ints in 1..n, dedupe preserving order
    seen = set()
    clean: List[int] = []
    for v in raw:
        try:
            i = int(v)
        except (TypeError, ValueError):
            continue
        if 1 <= i <= n and i not in seen:
            seen.add(i)
            clean.append(i)
    # Fill any missing indices
    for i in range(1, n + 1):
        if i not in seen:
            clean.append(i)
    return clean, reason


def _format_target_description(poster_json: dict, design_data: dict,
                               corpus_vocab: Optional[set] = None) -> str:
    from generation.layout_visual_retrieval import normalize_tag
    canvas = poster_json.get("canvas", {})
    elements = poster_json.get("elements", [])
    user_poster_style = (poster_json.get("style", {}) or {}).get("poster_style", []) or []
    design_tags = [normalize_tag(t) for t in (design_data.get("style_tags", []) or []) if t]
    # Keep only tags that actually exist in the template corpus vocabulary.
    # Out-of-vocab tags contribute nothing to retrieval/ranking, so showing
    # them as "corpus tags" would mislead the VLM into thinking there is a
    # tag-match signal to weigh.
    if corpus_vocab is not None:
        corpus_tags = [t for t in design_tags if t in corpus_vocab]
    else:
        corpus_tags = design_tags
    lines = [
        f"Canvas: {canvas.get('width', '?')}x{canvas.get('height', '?')}",
        f"User-requested style: {', '.join(user_poster_style) if user_poster_style else '(none)'}",
        f"Corpus style tags (in template vocabulary): "
        f"{', '.join(corpus_tags) if corpus_tags else '(none)'}",
        f"Font style: {design_data.get('font_style_tags', '') or '(none)'}",
        "Elements:",
    ]
    for i, e in enumerate(elements):
        role = e.get("role", "body")
        wc = e.get("word_count", 0)
        cc = e.get("chars_count", 0)
        ln = e.get("lines", 1)
        lines.append(f"  {i}. {role}: {wc} words / {cc} chars / {ln} line(s)")
    return "\n".join(lines)


def _resize_layout_for_target(picked_layout: List[dict],
                              target_elements: List[dict],
                              slot_mapping: Optional[List[int]] = None) -> List[dict]:
    """Pass template bboxes through unchanged. Target text metrics + roles
    are copied into each template slot picked for that target element.

    When ``slot_mapping`` is supplied (from the retriever's capacity-aware
    assignment), target element i is paired with template layout entry
    ``picked_layout[slot_mapping[i]]``. Without a mapping, falls back to
    sorted-by-order pairing (legacy behaviour).

    Typography stage handles font sizing to fit text into each bbox.
    """
    tgt = sorted(target_elements, key=lambda e: e.get("order", 0))

    if slot_mapping is not None:
        # Use the assignment from retrieval. picked_layout is ALREADY in slot
        # order (matches the index's layout[] array), so indices are direct.
        out: List[dict] = []
        n = min(len(tgt), len(slot_mapping))
        for i in range(n):
            j = slot_mapping[i]
            if j < 0 or j >= len(picked_layout):
                continue
            t = dict(picked_layout[j])
            g = tgt[i]
            t["order"] = g.get("order", i)
            t["role"] = g.get("role", t.get("role", "body"))
            t["word_count"] = g.get("word_count", 0)
            t["chars_count"] = g.get("chars_count", 0)
            t["lines"] = g.get("lines", 1)
            out.append(t)
        # Target elements beyond the mapping get placeholder bboxes.
        for j in range(n, len(tgt)):
            g = tgt[j]
            out.append({
                "order": g.get("order", j),
                "role": g.get("role", "body"),
                "word_count": g.get("word_count", 0),
                "chars_count": g.get("chars_count", 0),
                "lines": g.get("lines", 1),
                "bbox": [100, 900 + 20 * (j - n), 900, 980 + 20 * (j - n)],
                "layout": "straight",
                "rotation": 0.0,
                "alignment": "center",
            })
        return out

    tmpl = sorted(picked_layout, key=lambda e: e.get("order", 0))
    n = min(len(tmpl), len(tgt))

    out = []
    for i in range(n):
        t = dict(tmpl[i])
        g = tgt[i]
        t["order"] = g.get("order", i)
        t["role"] = g.get("role", t.get("role", "body"))
        t["word_count"] = g.get("word_count", 0)
        t["chars_count"] = g.get("chars_count", 0)
        t["lines"] = g.get("lines", 1)
        out.append(t)

    for j in range(n, len(tgt)):
        g = tgt[j]
        out.append({
            "order": g.get("order", j),
            "role": g.get("role", "body"),
            "word_count": g.get("word_count", 0),
            "chars_count": g.get("chars_count", 0),
            "lines": g.get("lines", 1),
            "bbox": [100, 900 + 20 * (j - n), 900, 980 + 20 * (j - n)],
            "layout": "straight",
            "rotation": 0.0,
            "alignment": "center",
        })

    return out


class VisualPickLayoutPredictor:
    def __init__(self, endpoint: str, model: str,
                 index_path: Path, prompt_path: Path,
                 k: int = 4, temperature: float = 0.1, top_p: float = 0.9,
                 max_tokens: int = 128, timeout: int = 300,
                 debug_dump_dir: Optional[Path] = None,
                 use_vlm_ranking: bool = True):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.prompt_path = Path(prompt_path)
        self.retriever = VisualLayoutRetriever(index_path)
        self.k = k
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.debug_dump_dir = Path(debug_dump_dir) if debug_dump_dir else None
        self.use_vlm_ranking = use_vlm_ranking
        self._session = requests.Session()

    def _post_vision(self, system_text: str, user_text: str,
                     image_bytes: bytes, n_candidates: int) -> str:
        data_url = "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_text},
                {"role": "user", "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ]},
            ],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "ranking", "schema": _ranking_schema(n_candidates)},
            },
            "chat_template_kwargs": {"enable_thinking": False},
        }
        url = f"{self.endpoint}/chat/completions"
        resp = self._session.post(url, json=payload, timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"visual pick request failed: {resp.status_code} - {resp.text[:500]}")
        return resp.json()["choices"][0]["message"]["content"]

    def rank_candidates(self, poster_json: dict,
                        design_data: dict) -> Optional[Tuple[List[dict], List[int], str]]:
        """Retrieve candidates, (optionally) have the VLM rank them. Returns
        (candidates, ranking, reason). ``candidates`` are in retrieval order;
        ``ranking`` is a permutation of indices 1..len(candidates), best-first.

        When use_vlm_ranking=False, ranking = [1,2,3,...N] (retrieval order)
        and no VLM call is made - saves ~5s at the cost of the VLM's visual
        judgment tiebreaker.

        Returns None if retrieval finds no structural matches (caller -> Plan B).
        """
        logger.info("visual-pick: retrieving structural candidates...")
        from utilities.config import LAYOUT_PICK_UNRATED_QUOTA
        candidates = self.retriever.select(
            poster_json, design_data, k=self.k,
            unrated_quota=LAYOUT_PICK_UNRATED_QUOTA,
        )
        if not candidates:
            logger.info("visual-pick: no structural candidates - Plan B needed")
            return None
        logger.info(f"visual-pick: got {len(candidates)} candidates")

        if not self.use_vlm_ranking:
            ranking = list(range(1, len(candidates) + 1))
            if self.debug_dump_dir:
                self.debug_dump_dir.mkdir(parents=True, exist_ok=True)
                (self.debug_dump_dir / "ranking.json").write_text(
                    json.dumps({"ranking": ranking,
                                "reason": "(retrieval order - no VLM call)",
                                "candidate_ids": [c["id"] for c in candidates]}, indent=2)
                )
                (self.debug_dump_dir / "candidates.json").write_text(
                    json.dumps([{"id": c["id"], "style_tags": c.get("style_tags"),
                                 "roles": [s.get("role") for s in c.get("slots", [])]}
                                for c in candidates], indent=2)
                )
            logger.info(f"visual-pick: skipping VLM ranking (retrieval order used)")
            return candidates, ranking, "retrieval-order"
        logger.info(f"visual-pick: rendering thumbnails...")

        target_style = set(design_data.get("style_tags", []) or [])
        tag_lines = []
        for c in candidates:
            tags = c.get("style_tags", []) or []
            # Mark shared tags for the VLM by uppercasing them (bold font already
            # set uniformly; uppercase is the simplest visual distinction).
            annotated = [t.upper() if t in target_style else t for t in tags]
            tag_lines.append(annotated)

        thumbs = [render_layout_thumbnail(c["layout"], c.get("canvas", {}))
                  for c in candidates]
        logger.info("visual-pick: composing contact sheet...")
        sheet = compose_contact_sheet(thumbs, tag_lines=tag_lines)
        sheet_bytes = image_to_png_bytes(sheet)
        logger.info(f"visual-pick: sheet bytes = {len(sheet_bytes)}; sending to VLM...")

        system_text = self.prompt_path.read_text(encoding="utf-8").strip()
        corpus_vocab = getattr(self.retriever, "_tag_vocabulary", None)
        target_text = _format_target_description(poster_json, design_data, corpus_vocab)
        shared_counts = [c.get("shared_tags", 0) for c in candidates]
        shared_summary = ", ".join(
            f"candidate {i+1} shares {shared_counts[i]} tag(s)"
            for i in range(len(candidates))
        )
        user_text = (
            f"TARGET:\n{target_text}\n\n"
            f"The attached image shows {len(candidates)} numbered candidates in a row. "
            f"Each candidate's style tags are printed beneath its thumbnail; tags that "
            f"also appear in the target's corpus style tags are shown in UPPERCASE.\n\n"
            f"Shared-tag counts vs target: {shared_summary}.\n\n"
            f"Rank all {len(candidates)} from best to worst fit. Prioritize in this order:\n"
            f"1. Visual match to the User-requested style above — judge the thumbnails' "
            f"look (colour, line weight, era, compositional character) against what a "
            f"poster in that style would look like. This is the primary signal, "
            f"especially when the User-requested style is not present in the corpus "
            f"style tags.\n"
            f"2. Overlap with the corpus style tags (the UPPERCASE tags beneath "
            f"thumbnails).\n"
            f"3. Compositional fit for the element list above — bbox geometry that "
            f"suits the role and text density of each element.\n"
        )

        if self.debug_dump_dir:
            self.debug_dump_dir.mkdir(parents=True, exist_ok=True)
            (self.debug_dump_dir / "contact_sheet.png").write_bytes(sheet_bytes)
            (self.debug_dump_dir / "prompt.txt").write_text(
                f"SYSTEM:\n{system_text}\n\nUSER:\n{user_text}\n"
            )
            (self.debug_dump_dir / "candidates.json").write_text(
                json.dumps([{"id": c["id"], "style_tags": c.get("style_tags"),
                             "roles": [s.get("role") for s in c.get("slots", [])]}
                            for c in candidates], indent=2)
            )

        content = self._post_vision(system_text, user_text, sheet_bytes, len(candidates))
        ranking, reason = _parse_ranking(content, n=len(candidates))
        logger.info(f"visual-pick: ranking={ranking} - {reason!r}")

        if self.debug_dump_dir:
            (self.debug_dump_dir / "ranking.json").write_text(
                json.dumps({"ranking": ranking, "reason": reason,
                            "candidate_ids": [c["id"] for c in candidates]}, indent=2)
            )
        return candidates, ranking, reason

    def _finalize_for_target(self, chosen: dict, target_elements: List[dict]) -> List[dict]:
        mapping = chosen.get("_slot_mapping")
        resized = _resize_layout_for_target(chosen["layout"], target_elements,
                                            slot_mapping=mapping)
        text_by_order = {
            e.get("order", i): e.get("text", "")
            for i, e in enumerate(target_elements)
        }
        for el in resized:
            if el.get("order") in text_by_order:
                el["text"] = text_by_order[el["order"]]
        return resized

    def predict_layout(self, poster_json: dict, design_data: dict) -> Optional[List[dict]]:
        """Single-variant convenience: use the top-ranked candidate."""
        out = self.rank_candidates(poster_json, design_data)
        if out is None:
            return None
        candidates, ranking, _reason = out
        chosen = candidates[ranking[0] - 1]
        return self._finalize_for_target(chosen, poster_json.get("elements", []))

    def predict_layouts_for_variants(self, poster_json: dict, design_data: dict,
                                     num_variants: int) -> Optional[List[List[dict]]]:
        """Return one layout per variant, using successive entries in the
        VLM's ranking so variants are meaningfully different.

        Single VLM call; resizing is per-variant and cheap.

        Each returned layout carries a synthetic `_picked_template_id` field on
        every element so the caller can trace which template was chosen without
        changing the return signature.
        """
        out = self.rank_candidates(poster_json, design_data)
        if out is None:
            return None
        candidates, ranking, _reason = out

        # Summary log line for "which templates competed and what got picked"
        picked_ids = [candidates[ranking[v % len(ranking)] - 1].get("id") for v in range(num_variants)]
        shortlist = [c.get("id") for c in candidates]
        logger.info(
            f"visual-pick: shortlist={shortlist} picked_per_variant={picked_ids}"
        )

        layouts: List[List[dict]] = []
        target_elements = poster_json.get("elements", [])
        # Each variant picks the next-ranked candidate; wrap if fewer candidates
        # than variants (still diverse because retrieval returns distinct archetypes).
        for v in range(num_variants):
            idx = ranking[v % len(ranking)] - 1
            chosen = candidates[idx]
            finalized = self._finalize_for_target(chosen, target_elements)
            tid = chosen.get("id")
            for el in finalized:
                el["_picked_template_id"] = tid
            layouts.append(finalized)
        return layouts
