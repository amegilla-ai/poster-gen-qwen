"""Inference backend abstraction for Amegilla.

Backends encapsulate backend-specific payload construction and service launch.
Select the active backend via LLM_BACKEND env var: "vllm" (default) or "llamacpp".

Usage:
    from utilities.backends import get_backend
    backend = get_backend()
    payload = backend.build_payload(model, messages, temperature, ...)
    backend.start()   # launch in a new terminal
    backend.stop()    # kill the process on the port
"""
import os
import subprocess
from abc import ABC, abstractmethod


class LLMBackend(ABC):
    """Base class for LLM inference backends."""

    # Filled in by subclasses — used by ui/config.py to build MODELS
    model_id: str = ""
    name: str = ""
    port: int = 0
    version: str = ""

    @abstractmethod
    def build_payload(self, model: str, messages: list, temperature: float,
                      top_p: float, top_k: int, max_tokens: int,
                      presence_penalty: float, repetition_penalty: float) -> dict:
        """Return the full JSON payload dict for a chat completion request."""

    @abstractmethod
    def build_vision_payload(self, model: str, messages: list, temperature: float,
                             top_p: float, top_k: int, max_tokens: int) -> dict:
        """Return the full JSON payload dict for a vision (image+text) request."""

    @abstractmethod
    def start(self):
        """Launch the backend service in a new terminal."""

    def stop(self):
        if self.port:
            subprocess.run(["fuser", "-k", f"{self.port}/tcp"], capture_output=True)

    def ui_model_entry(self) -> dict:
        """Return a dict suitable for inclusion in ui/config.py MODELS."""
        return {
            "name": self.name,
            "port": self.port,
            "status": "stopped",
            "uptime": "—",
            "version": self.version,
        }


class VLLMBackend(LLMBackend):
    model_id = "vllm"
    name = "vLLM (Qwen3.5 + LoRAs)"
    port = 8051
    version = "Qwen3.5-9B"

    def build_payload(self, model, messages, temperature, top_p, top_k,
                      max_tokens, presence_penalty, repetition_penalty) -> dict:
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
        # enable_thinking is Qwen3-specific; other families reject or warn on it
        if os.getenv("LLM_FAMILY", "qwen").lower() == "qwen":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    def build_vision_payload(self, model, messages, temperature, top_p, top_k,
                             max_tokens) -> dict:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "extra_body": {"top_k": top_k},
        }
        if os.getenv("LLM_FAMILY", "qwen").lower() == "qwen":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    def start(self):
        from utilities.start_models import _start_vllm_terminal
        _start_vllm_terminal()


class LlamaCppBackend(LLMBackend):
    """llama-server — OpenAI-compatible endpoint with per-request LoRA selection.

    All LoRAs are loaded at startup with --lora-init-without-apply, so they sit
    in VRAM but are inactive by default. Each request activates at most one adapter
    via the `lora` field: [{"id": <index>, "scale": 1.0}].

    LoRA index is determined by the order of --lora flags at launch:
        index 0 — image-prompt LoRA  (LORA_IMAGE_PROMPT_PATH)
        index 1 — layout LoRA        (LORA_LAYOUT_PATH)

    The pipeline passes the adapter *name* as the `model` argument (e.g. "layout").
    _lora_index() maps that name to the correct index. Base model calls pass
    LLM_BASE_MODEL as the model name, which resolves to no lora field.
    """
    model_id = "llamacpp"
    name = "llama.cpp (llama-server)"
    version = "llama.cpp"

    def __init__(self):
        from utilities.start_models import load_env
        load_env()
        self.port = int(os.getenv("LLAMACPP_PORT", "8052"))
        # Built once at init from current env — mirrors launch order in start_models.py
        self._lora_map: dict[str, int] = self._build_lora_map()

    def _build_lora_map(self) -> dict[str, int]:
        """Map adapter alias → launch index. Only includes adapters with a path set and enabled."""
        lora_image_prompt_name = os.getenv("LORA_IMAGE_PROMPT", "image-prompt")
        lora_layout_name = os.getenv("LORA_LAYOUT", "layout")
        image_prompt_path = os.getenv("LORA_IMAGE_PROMPT_PATH", "").strip()
        layout_path = os.getenv("LORA_LAYOUT_PATH", "").strip()
        image_prompt_enabled = os.getenv("LORA_IMAGE_PROMPT_ENABLED", "true").lower() == "true"
        layout_enabled = os.getenv("LORA_LAYOUT_ENABLED", "true").lower() == "true"
        mapping = {}
        idx = 0
        if image_prompt_path and image_prompt_enabled:
            mapping[lora_image_prompt_name] = idx
            idx += 1
        if layout_path and layout_enabled:
            mapping[lora_layout_name] = idx
        return mapping

    def _lora_field(self, model: str) -> list | None:
        """Return the lora list with all adapters explicitly set. Active adapter gets 1.0, rest get 0.0.
        Disabled adapters are forced to 0.0 regardless of whether they would be active."""
        if not self._lora_map:
            return None
        from utilities.config import LORA_IMAGE_PROMPT_ENABLED, LORA_LAYOUT_ENABLED
        lora_image_prompt_name = os.getenv("LORA_IMAGE_PROMPT", "image-prompt")
        lora_layout_name = os.getenv("LORA_LAYOUT", "layout")
        enabled = {
            lora_image_prompt_name: LORA_IMAGE_PROMPT_ENABLED,
            lora_layout_name: LORA_LAYOUT_ENABLED,
        }
        active_idx = self._lora_map.get(model)
        return [
            {"id": i, "scale": 1.0 if (i == active_idx and enabled.get(name, True)) else 0.0}
            for name, i in self._lora_map.items()
        ]

    def _base_payload(self, model, messages, temperature, top_p, max_tokens,
                      presence_penalty, repetition_penalty) -> dict:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        lora = self._lora_field(model)
        if lora is not None:
            payload["lora"] = lora
        if presence_penalty:
            payload["presence_penalty"] = presence_penalty
        if repetition_penalty and repetition_penalty != 1.0:
            payload["repetition_penalty"] = repetition_penalty
        return payload

    def build_payload(self, model, messages, temperature, top_p, top_k,  # noqa: ARG002
                      max_tokens, presence_penalty, repetition_penalty) -> dict:
        return self._base_payload(model, messages, temperature, top_p, max_tokens,
                                  presence_penalty, repetition_penalty)

    def build_vision_payload(self, model, messages, temperature, top_p, top_k,  # noqa: ARG002
                             max_tokens) -> dict:
        return self._base_payload(model, messages, temperature, top_p, max_tokens,
                                  presence_penalty=0.0, repetition_penalty=1.0)

    def start(self):
        from utilities.start_models import _start_llamacpp_terminal
        _start_llamacpp_terminal()


_BACKENDS = {
    "vllm": VLLMBackend,
    "llamacpp": LlamaCppBackend,
}


def get_backend() -> LLMBackend:
    name = os.getenv("LLM_BACKEND", "vllm").lower()
    cls = _BACKENDS.get(name)
    if cls is None:
        raise ValueError(f"Unknown LLM_BACKEND '{name}'. Choose from: {list(_BACKENDS)}")
    return cls()
