"""Ollama through its native /api/chat endpoint."""

import json
import time

import httpx

from llm_bench.config import ModelConfig
from llm_bench.providers.base import SYSTEM_PROMPT, ProviderError, ProviderResult
from llm_bench.schemas import Schema

NUM_CTX = 8192
UNLOAD_TIMEOUT_SECONDS = 30


class OllamaProvider:
    def __init__(
        self,
        base_url: str,
        timeout: float,
        max_tokens: int,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)
        self._max_tokens = max_tokens

    def prepare(self, model: ModelConfig) -> None:
        """Check the model is installed, then unload it so the first call is really cold."""
        installed = self._names("/api/tags")
        if model.name not in installed:
            raise ProviderError(f"model not installed, run: ollama pull {model.name}")
        self._request("POST", "/api/generate", {"model": model.name, "keep_alive": 0})
        deadline = time.monotonic() + UNLOAD_TIMEOUT_SECONDS
        while model.name in self._names("/api/ps"):
            if time.monotonic() > deadline:
                raise ProviderError("model did not unload, so a cold start cannot be measured")
            time.sleep(0.25)

    def extract(self, model: ModelConfig, text: str, schema: type[Schema]) -> ProviderResult:
        json_schema = schema.model_json_schema()
        # `format` only constrains decoding, the model never sees it. Claude gets
        # a description of the format from the API, so put the schema in the prompt.
        system = f"{SYSTEM_PROMPT}\n\nJSON schema:\n{json.dumps(json_schema, ensure_ascii=False)}"
        data = self._request(
            "POST",
            "/api/chat",
            {
                "model": model.name,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": text},
                ],
                "format": json_schema,
                "think": False,
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_ctx": NUM_CTX,
                    "num_predict": self._max_tokens,
                },
            },
        )
        try:
            return ProviderResult(
                text=data["message"]["content"],
                tokens_in=data.get("prompt_eval_count", 0),
                tokens_out=data.get("eval_count", 0),
                stop_reason=data.get("done_reason"),
            )
        except (KeyError, TypeError) as exc:
            raise ProviderError("unexpected response from Ollama") from exc

    def _names(self, path: str) -> set[str]:
        return {m["name"] for m in self._request("GET", path).get("models") or []}

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        try:
            response = self._client.request(method, path, json=body)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:200]
            raise ProviderError(f"Ollama HTTP {exc.response.status_code}: {detail}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(f"Ollama request failed: {type(exc).__name__}") from exc
