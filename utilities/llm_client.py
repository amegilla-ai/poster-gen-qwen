"""LLM Client for vLLM with LoRA routing via model field"""
import requests
import base64
import json
import logging
from io import BytesIO
from PIL import Image
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


class LLMClient:
    """Client for a single vLLM server with LoRA adapter routing.
    
    All calls go to the same endpoint. The `model` param in the payload
    selects which LoRA adapter (or base model) handles the request.
    Uses a persistent Session for connection pooling across all calls.
    """

    def __init__(self, endpoint: str = None, enable_cache: bool = None):
        from utilities.config import VLLM_ENDPOINT, ENABLE_CACHE
        self.endpoint = (endpoint or VLLM_ENDPOINT).rstrip("/")
        self.enable_cache = ENABLE_CACHE if enable_cache is None else enable_cache
        self._cache = None
        if self.enable_cache:
            from utilities.cache import get_cache
            self._cache = get_cache()
        # Persistent session — reuses TCP connections across all calls
        self._session = requests.Session()

    def _url(self):
        return f"{self.endpoint}/chat/completions"

    def generate(self, prompt: str, model: str = None, system_prompt: str = None,
                 temperature: float = 0.7, top_p: float = 0.8, top_k: int = 20,
                 max_tokens: int = 4096, presence_penalty: float = 0.0,
                 repetition_penalty: float = 1.0, **kwargs) -> str:
        """Generate text via vLLM OpenAI-compatible API."""
        from utilities.config import VLLM_BASE_MODEL, LLM_REQUEST_TIMEOUT
        model = model or VLLM_BASE_MODEL

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Cache lookup
        if self._cache:
            cache_key = f"{model}:{prompt}:{system_prompt or ''}"
            cached = self._cache.get_llm_response(cache_key, model)
            if cached:
                logger.info(f"Cache hit for {model}")
                return cached

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "presence_penalty": presence_penalty,
            "repetition_penalty": repetition_penalty,
            "extra_body": {"top_k": top_k},
        }

        resp = self._session.post(self._url(), json=payload, timeout=LLM_REQUEST_TIMEOUT)
        if resp.status_code != 200:
            raise Exception(f"LLM request failed: {resp.status_code} - {resp.text}")

        result = resp.json()
        content = result["choices"][0]["message"]["content"]

        if self._cache:
            self._cache.set_llm_response(f"{model}:{prompt}:{system_prompt or ''}", content, model)

        if "usage" in result:
            u = result["usage"]
            logger.info(f"Tokens: {u.get('prompt_tokens','?')} prompt + {u.get('completion_tokens','?')} completion")

        return content

    def generate_with_image(self, prompt: str, image_bytes: bytes, model: str = None,
                            system_prompt: str = None, temperature: float = None,
                            max_tokens: int = None, **kwargs) -> str:
        """Generate with image input (Qwen3.5 native vision)."""
        from utilities.config import (
            VLLM_BASE_MODEL, VLM_TEMPERATURE, VLM_TOP_P, VLM_TOP_K,
            VLM_MAX_TOKENS, VLM_REQUEST_TIMEOUT,
            MULTIMODAL_MAX_IMAGE_SIZE, MULTIMODAL_IMAGE_QUALITY,
        )
        model = model or VLLM_BASE_MODEL
        temperature = temperature if temperature is not None else VLM_TEMPERATURE
        max_tokens = max_tokens or VLM_MAX_TOKENS

        # Resize and encode
        try:
            img = Image.open(BytesIO(image_bytes)).convert("RGB")
            scale = min(MULTIMODAL_MAX_IMAGE_SIZE / img.width, MULTIMODAL_MAX_IMAGE_SIZE / img.height, 1.0)
            if scale < 1.0:
                img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS)
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=MULTIMODAL_IMAGE_QUALITY)
            b64 = base64.b64encode(buf.getvalue()).decode()
        except Exception:
            b64 = base64.b64encode(image_bytes).decode()

        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": VLM_TOP_P,
            "max_tokens": max_tokens,
            "extra_body": {"top_k": VLM_TOP_K},
        }

        resp = self._session.post(self._url(), json=payload, timeout=VLM_REQUEST_TIMEOUT)
        if resp.status_code != 200:
            raise Exception(f"VLM request failed: {resp.status_code} - {resp.text}")

        return resp.json()["choices"][0]["message"]["content"]

    def parse_json_response(self, response: str) -> Dict[str, Any]:
        content = response.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            # Strip trailing commas and retry
            import re
            sanitized = re.sub(r",\s*([}\]])", r"\1", content)
            try:
                return json.loads(sanitized)
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse VLM JSON response: {e}\nContent: {content[:500]}")
                return {"elements": []}
