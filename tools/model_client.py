from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Callable, Literal

from tools.run_logger import RunLogger

ProviderType = Literal["openai", "local", "mock"]
TransportFn = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class ModelResponse:
    """Standardized response returned by UnifiedModelClient."""

    text: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    duration_ms: float = 0.0


class UnifiedModelClient:
    """Unified interface for hosted API models, local endpoints, and test transports."""

    # Initialize the model client with provider settings, endpoint URL, and optional logger.
    def __init__(
        self,
        model: str = "gpt-5",
        provider: ProviderType = "openai",
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        logger: RunLogger | None = None,
        transport: TransportFn | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.model = model
        self.provider = provider
        self.base_url = (base_url or self._default_base_url(provider)).rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.timeout_seconds = timeout_seconds
        self.logger = logger
        self.transport = transport

    # Choose the default base URL for the selected provider.
    @staticmethod
    def _default_base_url(provider: str) -> str:
        if provider == "local":
            return os.getenv("LOCAL_MODEL_BASE_URL", "http://localhost:8000/v1")
        return os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    # Estimate rough call cost when explicit usage cost is not provided.
    @staticmethod
    def _estimate_cost_usd(
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        explicit_cost: float | None = None,
    ) -> float:
        if explicit_cost is not None:
            return round(float(explicit_cost), 8)
        if provider in {"local", "mock"}:
            return 0.0
        # Conservative placeholder rate for hosted API tracking when token counts are available.
        return round((prompt_tokens * 2.0 + completion_tokens * 8.0) / 1_000_000.0, 8)

    # Send a chat completion request over HTTP to an OpenAI-compatible endpoint.
    def _http_chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            url=url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw_body = resp.read().decode("utf-8")
                return json.loads(raw_body)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Model HTTP {exc.code} error: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Model connection error: {exc.reason}") from exc

    # Generate a text response from a prompt and log metrics when a logger is attached.
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        extra_params: dict[str, Any] | None = None,
    ) -> ModelResponse:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        request_payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **(extra_params or {}),
        }

        start = time.perf_counter()
        try:
            if self.provider == "mock" and self.transport is None:
                raw_response = {
                    "choices": [{"message": {"content": f"[mock:{self.model}] {prompt}"}}],
                    "usage": {
                        "prompt_tokens": len(prompt.split()),
                        "completion_tokens": len(prompt.split()) + 2,
                    },
                }
            elif self.transport is not None:
                raw_response = self.transport(request_payload)
            else:
                raw_response = self._http_chat_completion(request_payload)

            elapsed_ms = (time.perf_counter() - start) * 1000.0
            choices = raw_response.get("choices") or []
            first_choice = choices[0] if choices else {}
            message = first_choice.get("message") or {}
            content = str(message.get("content") or first_choice.get("text") or "")

            usage = raw_response.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            explicit_cost = raw_response.get("cost_usd")
            cost_usd = self._estimate_cost_usd(
                provider=self.provider,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                explicit_cost=explicit_cost,
            )

            response = ModelResponse(
                text=content,
                model=str(raw_response.get("model") or self.model),
                provider=self.provider,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_usd,
                duration_ms=round(elapsed_ms, 3),
            )
            if self.logger:
                self.logger.log_model_call(
                    model=response.model,
                    provider=response.provider,
                    duration_ms=response.duration_ms,
                    prompt_tokens=response.prompt_tokens,
                    completion_tokens=response.completion_tokens,
                    cost_usd=response.cost_usd,
                )
            return response
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if self.logger:
                self.logger.log_model_call(
                    model=self.model,
                    provider=self.provider,
                    duration_ms=elapsed_ms,
                    prompt_tokens=0,
                    completion_tokens=0,
                    cost_usd=0.0,
                    error=f"{type(exc).__name__}: {exc}",
                )
            raise

    # Convert a ModelResponse into a plain dictionary for JSON/UI serialization.
    @staticmethod
    def response_to_dict(response: ModelResponse) -> dict[str, Any]:
        return asdict(response)