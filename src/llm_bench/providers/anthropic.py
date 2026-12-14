"""Claude through the official SDK, with structured outputs."""

import anthropic

from llm_bench.config import ModelConfig
from llm_bench.providers.base import SYSTEM_PROMPT, ProviderError, ProviderResult
from llm_bench.schemas import Schema


class AnthropicProvider:
    def __init__(
        self, timeout: float, max_tokens: int, client: anthropic.Anthropic | None = None
    ) -> None:
        # The SDK reads ANTHROPIC_API_KEY itself. Retries are off because they
        # would be hidden inside the measured latency.
        self._client = client or anthropic.Anthropic(timeout=timeout, max_retries=0)
        self._max_tokens = max_tokens

    def prepare(self, model: ModelConfig) -> None:
        """Nothing to do: the API is stateless from our side."""

    def extract(self, model: ModelConfig, text: str, schema: type[Schema]) -> ProviderResult:
        output_config: anthropic.types.OutputConfigParam = {
            "format": {"type": "json_schema", "schema": anthropic.transform_schema(schema)}
        }
        if model.effort:
            output_config["effort"] = model.effort
        try:
            # create(), not parse(): parse() raises on invalid output, which would
            # lose the token usage of a call that was billed.
            message = self._client.messages.create(
                model=model.name,
                max_tokens=self._max_tokens,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": text}],
                output_config=output_config,
            )
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"Anthropic HTTP {exc.status_code}: {exc.message}") from exc
        except anthropic.APIError as exc:
            raise ProviderError(f"Anthropic request failed: {type(exc).__name__}") from exc
        return ProviderResult(
            text="".join(block.text for block in message.content if block.type == "text"),
            tokens_in=message.usage.input_tokens,
            tokens_out=message.usage.output_tokens,
            stop_reason=message.stop_reason,
        )
