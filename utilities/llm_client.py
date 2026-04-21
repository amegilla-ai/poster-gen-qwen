"""LLM Client — backend-agnostic, delegates payload construction to the active backend."""
import requests
import base64
import json
import logging
from io import BytesIO
from PIL import Image
from typing import Dict, Any

logger = logging.getLogger(__name__)


class LLMClient:
    """Client for an OpenAI-compatible LLM server.

    Payload construction is delegated to the active LLMBackend so that
    backend-specific fields (vLLM's chat_template_kwargs, extra_body, etc.)
    are kept out of this class.
    Uses a persistent Session for connection pooling across all calls.
    """

    def __init__(self, endpoint: str = None):
        from utilities.config import LLM_ENDPOINT
        from utilities.backends import get_backend
        self.backend = get_backend()
        self.endpoint = (endpoint or LLM_ENDPOINT).rstrip("/")
        self._session = requests.Session()
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _url(self):
        return f"{self.endpoint}/chat/completions"

    def generate(self, prompt: str, model: str = None, system_prompt: str = None,
                 temperature: float = 0.7, top_p: float = 0.8, top_k: int = 20,
                 max_tokens: int = 4096, presence_penalty: float = 0.0,
                 repetition_penalty: float = 1.0, **kwargs) -> str:
        """Generate text via OpenAI-compatible chat completions API."""
        from utilities.config import LLM_BASE_MODEL, LLM_REQUEST_TIMEOUT
        model = model or LLM_BASE_MODEL

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = self.backend.build_payload(
            model=model, messages=messages,
            temperature=temperature, top_p=top_p, top_k=top_k,
            max_tokens=max_tokens, presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
        )

        logger.debug(f"LLM request: model={model} lora={payload.get('lora')} endpoint={self._url()}")
        resp = self._session.post(self._url(), json=payload, timeout=LLM_REQUEST_TIMEOUT)
        if resp.status_code != 200:
            raise Exception(f"LLM request failed: {resp.status_code} - {resp.text}")

        result = resp.json()
        content = result["choices"][0]["message"]["content"]

        if "usage" in result:
            u = result["usage"]
            self.prompt_tokens += u.get("prompt_tokens", 0)
            self.completion_tokens += u.get("completion_tokens", 0)
            logger.info(f"Tokens: {u.get('prompt_tokens','?')} prompt + {u.get('completion_tokens','?')} completion")

        return content

    def generate_with_image(self, prompt: str, image_bytes: bytes, model: str = None,
                            system_prompt: str = None, temperature: float = None,
                            max_tokens: int = None, **kwargs) -> str:
        """Generate with image input (Qwen3.5 native vision)."""
        from utilities.config import (
            LLM_BASE_MODEL, VLM_TEMPERATURE, VLM_TOP_P, VLM_TOP_K,
            VLM_MAX_TOKENS, VLM_REQUEST_TIMEOUT,
            MULTIMODAL_MAX_IMAGE_SIZE, MULTIMODAL_IMAGE_QUALITY,
        )
        model = model or LLM_BASE_MODEL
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

        payload = self.backend.build_vision_payload(
            model=model, messages=messages,
            temperature=temperature, top_p=VLM_TOP_P, top_k=VLM_TOP_K,
            max_tokens=max_tokens,
        )

        from utilities.config import VLM_ENDPOINT
        vlm_url = VLM_ENDPOINT.rstrip("/") + "/chat/completions"
        resp = self._session.post(vlm_url, json=payload, timeout=VLM_REQUEST_TIMEOUT)
        if resp.status_code != 200:
            raise Exception(f"VLM request failed: {resp.status_code} - {resp.text}")

        result = resp.json()
        if "usage" in result:
            u = result["usage"]
            self.prompt_tokens += u.get("prompt_tokens", 0)
            self.completion_tokens += u.get("completion_tokens", 0)
        return result["choices"][0]["message"]["content"]

    def parse_json_response(self, response: str, *, stage: str = "unknown") -> Dict[str, Any]:
        """Extract and parse a JSON object from an LLM response.

        Raises ValueError on parse failure. Callers catch and decide on a
        stage-appropriate fallback (design/vlm/typography/layout have different
        minimal shapes). Previously this swallowed failures and returned
        {"elements": []} which masked bugs and polluted design output.

        `stage` is included in the raised error and log message so upstream
        logs can attribute the failure to a specific pipeline stage.
        """
        import re
        content = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        last_brace = content.rfind("}")
        if last_brace != -1:
            content = content[:last_brace + 1]
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            sanitized = re.sub(r",\s*([}\]])", r"\1", content)
            try:
                return json.loads(sanitized)
            except json.JSONDecodeError as e:
                # Full content goes to the log; caller decides recovery.
                logger.error(
                    f"JSON parse failure (stage={stage}): {e}\n"
                    f"--- Full content ({len(content)} chars) ---\n{content}\n"
                    f"--- End content ---"
                )
                raise ValueError(
                    f"JSON parse failure (stage={stage}) at char "
                    f"{getattr(e, 'pos', '?')}: {e.msg}"
                ) from e
