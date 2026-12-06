"""Thin Ollama wrapper so the harness can be tested with a fake client."""

import time
from dataclasses import dataclass
from typing import Any, Optional, Protocol


@dataclass
class LLMResponse:
    text: str
    latency_ms: float
    tokens_in: int
    tokens_out: int
    error: Optional[str] = None


class LLMClient(Protocol):
    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        params: dict[str, Any],
        json_mode: bool,
    ) -> LLMResponse: ...


class OllamaClient:
    def __init__(
        self, base_url: str = "http://localhost:11434", timeout: float = 900.0
    ):
        import ollama

        self._client = ollama.Client(host=base_url, timeout=timeout)

    def available_models(self) -> list[str]:
        return [m.model for m in self._client.list().models]

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        params: dict[str, Any],
        json_mode: bool,
    ) -> LLMResponse:
        options = {
            "temperature": params.get("temperature", 0.0),
            "seed": params.get("seed", 42),
            "num_predict": params.get("max_tokens", 400),
            "num_ctx": params.get("num_ctx", 4096),
        }
        start = time.perf_counter()
        try:
            resp = self._client.chat(
                model=model,
                messages=messages,
                options=options,
                format="json" if json_mode else None,
            )
        except Exception as exc:  # network, timeout, model crash
            return LLMResponse(
                "",
                (time.perf_counter() - start) * 1000,
                0,
                0,
                error=f"{type(exc).__name__}: {exc}"[:200],
            )
        latency = (time.perf_counter() - start) * 1000
        return LLMResponse(
            text=resp.message.content or "",
            latency_ms=latency,
            tokens_in=int(getattr(resp, "prompt_eval_count", 0) or 0),
            tokens_out=int(getattr(resp, "eval_count", 0) or 0),
        )
