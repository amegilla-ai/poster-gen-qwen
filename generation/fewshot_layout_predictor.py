"""Few-shot layout prediction via a dedicated vLLM endpoint (e.g. A3B MoE).

Mirrors the public signature of LayoutPredictor.predict_layout so pipeline.py
can swap between them based on a config flag. Internally:

    1. retrieve top-K similar templates from the layout index
    2. build a few-shot prompt including those templates + the target input
    3. POST directly to the configured endpoint with guided_json enabled
    4. parse the JSON response, re-attach input text, return element list

This module deliberately does NOT go through utilities.backends / LLMClient, so
the shared backend abstraction is untouched. Requires: requests, that's it.
"""
import json
import logging
import re
from pathlib import Path
from typing import List, Optional

import requests

from generation.layout_retrieval import LayoutRetriever
from generation.layout_prompt_builder import build_prompt


logger = logging.getLogger(__name__)


LAYOUT_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "elements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "order": {"type": "integer", "minimum": 0},
                    "role": {"type": "string",
                             "enum": ["headline", "subheading", "body",
                                      "header", "footer", "annotation"]},
                    "word_count": {"type": "integer", "minimum": 0},
                    "chars_count": {"type": "integer", "minimum": 0},
                    "lines": {"type": "integer", "minimum": 1},
                    "bbox": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0, "maximum": 1000},
                        "minItems": 4, "maxItems": 4,
                    },
                    "layout": {"type": "string",
                               "enum": ["straight", "curved_up", "curved_down",
                                        "vertical", "circle", "arc", "wavy"]},
                    "rotation": {"type": "number"},
                    "alignment": {"type": "string",
                                  "enum": ["left", "center", "right"]},
                },
                "required": ["order", "role", "bbox", "layout", "rotation",
                             "alignment"],
            },
        }
    },
    "required": ["elements"],
}


def _parse_json(text: str) -> dict:
    """Strip thinking + fences, parse JSON."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    # trim trailing junk after the final closing brace
    last = text.rfind("}")
    if last != -1:
        text = text[:last + 1]
    return json.loads(text)


class FewShotLayoutPredictor:
    """Layout predictor driven by retrieval-augmented few-shot prompting."""

    def __init__(self, endpoint: str, model: str,
                 index_path: Path, prompt_path: Path,
                 k: int = 4,
                 temperature: float = 0.3, top_p: float = 0.8,
                 max_tokens: int = 4000, timeout: int = 300,
                 retrieval_temperature: float = 0.0,
                 retrieval_seed: Optional[int] = None):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.prompt_path = Path(prompt_path)
        self.retriever = LayoutRetriever(index_path)
        self.k = k
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retrieval_temperature = retrieval_temperature
        self.retrieval_seed = retrieval_seed
        self._session = requests.Session()

    def _post(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "layout", "schema": LAYOUT_JSON_SCHEMA},
            },
            "chat_template_kwargs": {"enable_thinking": False},
        }
        url = f"{self.endpoint}/chat/completions"
        resp = self._session.post(url, json=payload, timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"A3B request failed: {resp.status_code} - {resp.text[:500]}")
        result = resp.json()
        return result["choices"][0]["message"]["content"]

    def predict_layout(self, poster_json: dict, design_data: dict) -> List[dict]:
        templates = self.retriever.retrieve_top_k(
            poster_json, design_data, k=self.k,
            sampling_temperature=self.retrieval_temperature,
            seed=self.retrieval_seed,
        )
        if not templates:
            # nothing matched even at wide flex — fall back to no-shot (rare)
            logger.warning("fewshot: no retrieved templates; prompting zero-shot")
        prompt = build_prompt(self.prompt_path, templates, poster_json, design_data)
        logger.info(f"fewshot: k={len(templates)} prompt_chars={len(prompt)}")

        content = self._post(prompt)
        parsed = _parse_json(content)
        layout_elements = parsed.get("elements", [])

        # Clamp + repair bboxes: ensure 0<=x0<x1<=1000, 0<=y0<y1<=1000
        for el in layout_elements:
            bb = el.get("bbox")
            if not bb or len(bb) != 4:
                continue
            x0, y0, x1, y1 = bb
            x0 = max(0, min(1000, int(x0)))
            y0 = max(0, min(1000, int(y0)))
            x1 = max(0, min(1000, int(x1)))
            y1 = max(0, min(1000, int(y1)))
            if x1 <= x0:
                x1 = min(1000, x0 + 20)
            if y1 <= y0:
                y1 = min(1000, y0 + 20)
            el["bbox"] = [x0, y0, x1, y1]

        # Re-attach text from the original poster elements (by order)
        text_by_order = {
            e.get("order", i): e.get("text", "")
            for i, e in enumerate(poster_json.get("elements", []))
        }
        for le in layout_elements:
            order = le.get("order")
            if order in text_by_order:
                le["text"] = text_by_order[order]
        return layout_elements
