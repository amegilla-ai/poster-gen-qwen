# Template Selection Criteria

How the visual-pick layout path chooses candidate templates from the index.

Source: `generation/layout_visual_retrieval.py` (`VisualLayoutRetriever.select`).

The caller asks for `k` candidates (default 4). Selection runs as a pipeline of filters, then a ranking step, then a diversity-aware pick.

---

## Stage 1: Structural pre-filter

Cheap gates, run first to narrow the pool before the heavier capacity assignment.

### 1a. Element count (minimum)

```
template.element_count >= target.element_count
```

- Templates with fewer elements than the target are dropped (cannot hold all the content).
- Templates with extras are kept; whether those extras are usable is decided later by the assignment stage.

### 1b. Role composition (coarse)

The template must contain enough of each role (with substitutions) to cover the target. Uses `_role_composition_matches` as a fast pre-check.

Substitution table (`ROLE_EQUIVALENCES`). Priority: headline/subheading/body claim their natural slots first; auxiliary roles (footer, annotation, header) may substitute upward but cannot take a primary slot.

| target role | template roles that can cover it (priority order) |
|---|---|
| `headline` | headline, header |
| `subheading` | subheading (only) |
| `body` | body, subheading |
| `header` | header (only - no longer steals headline slots) |
| `footer` | footer, annotation |
| `annotation` | annotation, footer |
| `tagline` | footer, annotation |
| `subtitle` | subheading |
| `byline` | annotation, footer |
| `caption` | annotation, footer |
| `cta` | footer, annotation |

This is a role-count check only. The real per-element gate is Stage 2.

---

## Stage 2: Capacity assignment (primary structural gate)

Every target element must map to a distinct template slot whose text metrics can host it. If any target element cannot be matched, the template is rejected.

### Match rule (per target element -> template slot)

All three must hold:

1. **Role compatible** - template slot's role is in `ROLE_EQUIVALENCES[target.role]`.
2. **Chars capacity** - `target.chars_count <= slot.chars_count * chars_factor`
3. **Lines capacity** - `target.lines <= slot.lines + lines_buffer`

The index slot's `chars_count` and `lines` are what the original poster's text actually was. Treating those as the reference means a slot that held 140 chars / 3 lines is trusted to host target text of similar volume.

### Assignment algorithm

Assignment is by **role priority**, not by target reading order. Targets are processed in this order:

```
headline → subheading → body → header → footer → annotation → tagline/subtitle/byline/caption/cta
```

For each target in that order: try its role's primary template-role first (e.g. `headline` tries template slots of role `headline`), then substitutes from `ROLE_EQUIVALENCES`. Pick the first still-unused slot that satisfies the match rule. If any target has no valid slot, reject the template.

Ties within a role (multiple target headlines, say) break on the target's own `order` field (input JSON reading order).

Why role-priority: structural content (headline, subheading, body) gets first pick of template slots, so auxiliary roles in unusual input orderings can't starve the primaries. Unused template slots (when the template has extras) stay unused. `_finalize_for_target` uses the returned mapping to pair each target element with its ASSIGNED slot.

### Global cascade

One cascade pass applies to the whole pool, not per-template. Stop at the first pass yielding >= `max(k*2, 8)` survivors.

| Pass | chars_factor | lines_buffer | notes |
|---|---|---|---|
| 1 (strict) | 1.00 | 0 | target fits within slot's original text metrics |
| 2          | 1.15 | 1 | 15% extra chars, 1 extra line |
| 3          | 1.30 | 2 | 30% extra, 2 extra lines |
| 4 (bbox fallback) | -- | -- | drop slot chars/lines; use bbox geometry with role-aware thresholds |

### Pass 4: bbox fallback

Only engages if passes 1-3 all underfill. For each target element, the match rule becomes:

- Role compatible (same table).
- `slot.bbox_area >= target.chars_count * area_per_char[role]`
- `slot.bbox_height >= target.lines * min_height_per_line[role]`

Role-specific thresholds (p25 of bbox area/chars and bbox height/lines across 1038 training posters, via `tools/calibrate_capacity_thresholds.py`):

| role | area_per_char | min_height_per_line |
|---|---|---|
| body       | 293  | 20 |
| headline   | 2160 | 50 |
| subheading | 740  | 30 |
| footer     | 308  | 24 |
| annotation | 154  | 20 |
| header     | 700  | 31 |
| tagline    | 2200 | 80 |
| other      | 300  | 25 (defaults) |

Pass 4 assignments get `fit_score = 0.5` since they have no slot chars/lines baseline to measure tightness against.

---

## Stage 3: Style-tag cascade

Among capacity-qualifying templates, keep those sharing the most style tags with the target.

1. Find max `shared_tags` across survivors.
2. Filter to `shared_tags >= threshold`.
3. If pool < `max(k * 3, 12)`, decrement threshold by 1 and retry.
4. Walks down to `threshold = 0` (all survivors).

### Tag normalization

`normalize_tag` applies two transforms in order:

1. **Surface normalization** - lowercase; whitespace and dashes -> underscores; collapse multiple underscores. Also strips `_style` suffix from `animation_style`, `cartoon_style`, `graphic_style`.
2. **Alias folding** - maps known near-duplicates onto one canonical form. Applied at both index load and query time, so index tags and design LLM tags land in the same space.

Alias map (`_TAG_ALIASES` in `generation/layout_visual_retrieval.py`):

| Input | Canonical | Reason |
|---|---|---|
| `flat_colour` | `flat_color` | Corpus has 493 `flat_color`, 0 `flat_colour` |
| `full_color` | `full_colour` | Corpus has 350 `full_colour`, 0 `full_color` |
| `portrait` | `portraiture` | 142 vs 1 |
| `illustrated` | `illustration` | 11 vs 1 |
| `graphic` | `graphic_design` | Canonical picks longer form |
| `education` | `educational` | Descriptor form (129) > noun (36) |
| `architecture` | `architectural` | Descriptor form (64) > noun (1) |
| `australia` | `australian` | Adjective form |
| `comic_book` | `comic_style` | Canonical picks `_style` pattern |

`theatre` and `theatrical` are intentionally *not* aliased - they carry distinct meanings (subject-matter vs visual register) and co-occur naturally in 22 posters.

Target tags absent from the post-alias vocabulary are dropped before matching; the drop is logged via `visual-pick: dropped N out-of-vocab tags`.

### Vocabulary source

The vocabulary is built at load time from the tags actually present in `data/layout_index.jsonl` (after alias folding). There is no separate vocabulary file driving the matcher - the index *is* the vocabulary. `data/style_tag_vocabulary.txt` is the reference list used by `tools/retag_posters.py` when the VLM re-tags posters and by the design-LLM prompt (`prompts/1_design_prompt.txt`), not by the retriever itself.

Concretely: if you want a new tag to become matchable, it has to appear in the index (run retag or hand-edit entries). Adding it only to the vocab file does nothing for retrieval.

---

## Stage 4: Rank

Text element fit is **not** a ranker - it is the hard gate in Stage 2. A template that cannot host every element is rejected outright. Ranking only orders the templates that already fit; there is no way for a beautifully-tagged or loved template to surface here if the text won't fit it.

Sort survivors by this key (all descending):

```
(rating_score, shared_tags, fit_score, style_overlap)
```

Where `rating_score` comes from the ratings sidecar: loved=+2, preferred=+1, unrated=0, rejected=-1.

### Why this order

Every survivor already fits. The question at ranking is: among templates that can all host the text, which do we prefer?

- **rating first** - your explicit judgments on *fit-passing* templates (loved / rejected) beat automatic scores. A rejected template that fits still surfaces if nothing better exists.
- **shared_tags second** - style match is what makes the poster feel right.
- **fit_score third** - a tightness tiebreaker (0.5-1.0). Among equally-tagged templates, prefer the one whose slots host the target most snugly.
- **style_overlap last** (Jaccard) - finer tiebreaker than shared count: 2 of 3 tags beats 2 of 10.

### fit_score

Mean over matched (target, slot) pairs of how tightly the slot holds the target:

```
fit_score = mean_i:
    0.5 * min(1.0, slot_i.chars_count / max(1, target_i.chars_count))
  + 0.5 * min(1.0, slot_i.lines       / max(1, target_i.lines))
```

- `1.0` - every slot fully contains its target (>= original chars and lines).
- Lower when the cascade's 1.15 or 1.30 buffer was needed.
- `0.5` fixed for pass-4 bbox fallback entries (no slot metrics to compare).

---

## Stage 5: Archetype-diverse pick

Walk the ranked list, pick templates with distinct compositional archetypes until `k` chosen.

### Archetype signature

12-tuple from bbox geometry (`_layout_archetype`):

| Feature | Bin size |
|---|---|
| min centroid-y across slots | 100 |
| max centroid-y across slots | 100 |
| spread in centroid-y | 150 |
| mean centroid-x | 100 |
| max bbox width | 150 |
| mean bbox height | 150 |
| touches left edge (<=20) | binary |
| touches right edge (>=980) | binary |
| touches top edge (<=20) | binary |
| touches bottom edge (>=980) | binary |
| any rotated element (>=1 deg) | binary |
| any thin vertical edge strip | binary |

Thin vertical strip: width <= 100, height >= 200, on left or right edge.

### Coarsening

Each archetype key must be unique across picks. If the pool can't produce `k` distinct signatures at the current granularity, coarsen by dropping features:

- Level 0: full 12-feature signature.
- Levels 1-6: progressively drop `spread_y`, `mean_h`, `mean_x`, `max_w`, `min_y`, `max_y`.
- Edge-touch, rotation, and vertical-strip features are retained longest (they signal the most visually distinct archetypes).

### Fallback

If even level 6 yields fewer than `k` picks, fill from the best-scoring remaining survivors regardless of archetype overlap.

---

## Ratings sidecar

File: `data/template_ratings.jsonl` (one JSON per line: `{"id": ..., "rating": "loved"|"preferred"|"rejected"}`).

Written by the UI rating buttons (👍 Good / 💖 Great / 👎 Bad) via `/rate/{poster_id}/{variant}/{rating}`.

Retrieval impact:
- All templates are loaded into the index regardless of rating - nothing is hard-dropped.
- Ratings drive Stage 4 ranking via a `rating_score`: loved (+2) > preferred (+1) > unrated (0) > rejected (-1).
- So a loved template beats a preferred one with equal other factors, and a rejected template still surfaces when nothing better matches the target (acts as a tiebreaker penalty, not a blocklist).

---

## Logs

Two JSONL logs are written to `logs/`:

- **`logs/template_selections.jsonl`** - one line per `select()` call. Full audit trail: target shape (role/chars/lines/words per element), style tags, which cascade pass was used, and every candidate offered to the VLM (with fit_score, shared_tags, capacity_pass, slot_mapping, template style_tags).
- **`logs/template_selection_exceptions.jsonl`** - subset of the above, only when pass 1 missed (cascade landed on pass 2/3, pass 4 bbox fallback, or empty). Adds `per_role_nearest` showing the corpus maxima for each target role - use to spot shapes the template corpus can't host.

### Exceptions log

Fired whenever pass 1 (strict) missed - i.e. final_pass was 2, 3, -1 (bbox fallback), or empty. Pass 1 success is silent.

Each line records:

```json
{
  "ts": "2026-04-17T10:23:45",
  "target_id": "<poster_id if available>",
  "style_tags": [...],
  "elements": [{"role": "...", "chars_count": ..., "lines": ..., "word_count": ...}, ...],
  "final_pass": 4,            // 1-3 = pass number; 4 = bbox fallback; -1 = empty
  "survivors_at_final_pass": 0,
  "per_role_nearest": {
    "headline": {"target_chars": 120, "max_slot_chars": 90, "target_lines": 4, "max_slot_lines": 3},
    "body":     {"target_chars": 600, "max_slot_chars": 480, "target_lines": 15, "max_slot_lines": 12}
  }
}
```

`per_role_nearest` tells you which role's chars or lines dimension the corpus is thin on. A target with `headline chars=120` but `max_slot_chars=90` across the whole index means: no poster in training has a 120-char headline - add one.

---

## Corpus maintenance (where the tags come from)

`data/layout_index.jsonl` is the runtime index. Each line is a training poster with slot metrics, bboxes, and style tags. The retriever's entire vocabulary is derived from whatever tags appear here.

### How the index gets its tags

`tools/retag_posters.py` runs a VLM pass over every training poster and writes a new `style_tags` list per entry. The VLM is constrained by `data/style_tag_vocabulary.txt` (a flat list grouped into movements / era / genre / descriptors) and may emit one freeform tag per poster when nothing in the vocab covers a real feature; freeform additions are logged to `logs/freeform_tags.jsonl` for vocab-refresh review.

Typical retag run (1038 posters, concurrency 30): ~75 minutes wall time, ~1 tag added or modified on most posters, average ~10 tags per poster.

### Relationship between the three files

| File | Purpose | Who reads it |
|---|---|---|
| `data/layout_index.jsonl` | Runtime index | `VisualLayoutRetriever` - this is the ground truth for retrieval |
| `data/style_tag_vocabulary.txt` | Controlled vocab for tagging and design-LLM emission | `tools/retag_posters.py` (VLM), `prompts/1_design_prompt.txt` (LLM) |
| `prompts/1_design_prompt.txt` ALLOWED VOCABULARY | Design LLM's emit list | The design LLM at request time |

Keep the three in sync when adding or removing vocabulary: retag the index (or hand-edit), update the vocab file, update the prompt's allowed list. The alias map absorbs minor drift (spelling variants, noun/adjective forms) without needing a retag.

### Swapping indexes

A retag run writes to `data/layout_index.jsonl.new` by convention and is resume-safe (`--resume`). The canonical swap is:

```bash
cp data/layout_index.jsonl data/layout_index.jsonl.v1   # backup
cp data/layout_index.jsonl.new data/layout_index.jsonl  # promote
```

No code changes needed - the retriever picks up the new vocabulary on next load.

---

## Returned fields

Each picked template is a copy of the index entry with extras:

| Field | Source |
|---|---|
| `archetype` | Stage 5 signature tuple |
| `fit_score` | Stage 2 mean fit ratio (used in Stage 4 ranking) |
| `style_overlap` | Stage 3 Jaccard |
| `shared_tags` | Stage 3 count |
| `_slot_mapping` | Stage 2 assignment: `list[int]` mapping target index -> template slot index |
| `_capacity_pass` | Stage 2 cascade pass used (1-3) or `-1` for bbox fallback |
| `_rating` | loved / preferred / rejected / absent, from the ratings sidecar |

---

## End-to-end summary

```
index entries
   |
   v
[ Stage 1a ] element_count >= target
   |
   v
[ Stage 1b ] role composition coarsely covers target
   |
   v
[ Stage 2  ] per-element assignment: chars/lines gate per target->slot (cascade 4 passes)
   |        HARD FILTER - templates that cannot host every element are dropped here.
   |        (fallthrough -> append to logs/template_selection_exceptions.jsonl)
   v
[ Stage 3  ] shared style tags >= threshold (cascade until pool >= k*3)
   |        tags are alias-folded on both sides before comparison.
   v
[ Stage 4  ] rank by (rating_score, shared_tags, fit_score, style_overlap)
   |        rating beats tags beats fit-tightness beats style_overlap.
   v
[ Stage 5  ] walk ranked list, skip duplicate archetypes until k picked
   |
   v
k candidates -> contact sheet -> VLM ranking
```

Return value: up to `k` candidates. Empty list if no template can host every target element -> caller falls back to Plan B.
