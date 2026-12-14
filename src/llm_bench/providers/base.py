"""Interface shared by all providers."""

from dataclasses import dataclass
from typing import Protocol

from llm_bench.config import ModelConfig
from llm_bench.schemas import Schema

SYSTEM_PROMPT = """\
Extract the data described by the JSON schema from the text the user sends.
Use only information present in the text. Use null when a value is not stated, and an empty list when there are no items.
Copy names and descriptions exactly as written, in the original language.

Locale: infer it from the document's language and currency. Portuguese text or R$ means Brazilian format; otherwise assume US format.
- Numbers: Brazilian uses dot for thousands and comma for decimals; US is the opposite. Output plain JSON numbers with no thousands separator. Examples: "R$ 2.350,00" -> 2350.0, "R$ 0,50" -> 0.5, "$1,234.56" -> 1234.56.
- Dates: Brazilian is DD/MM/YYYY, US is MM/DD/YYYY. Output YYYY-MM-DD. Example: "03/04/2026" in Portuguese text -> 2026-04-03.

Keep list items in the order they appear. Answer with the JSON object only."""


class ProviderError(Exception):
    """The call failed, so there is no model output to score."""


@dataclass(frozen=True)
class ProviderResult:
    text: str
    tokens_in: int
    tokens_out: int
    stop_reason: str | None


class Provider(Protocol):
    def prepare(self, model: ModelConfig) -> None:
        """Run once before the first call to a model. Not timed."""

    def extract(
        self, model: ModelConfig, text: str, schema: type[Schema]
    ) -> ProviderResult:
        """Run one extraction. Raises ProviderError if the call fails."""
