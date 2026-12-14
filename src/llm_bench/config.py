"""Typed view of config.yaml."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    provider: Literal["ollama", "anthropic"]
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    input_price: float | None = Field(default=None, ge=0)
    output_price: float | None = Field(default=None, ge=0)

    def cost(self, tokens_in: int, tokens_out: int) -> float | None:
        """Cost in USD, or None when the prices have not been filled in."""
        if self.provider == "ollama":
            return 0.0
        if self.input_price is None or self.output_price is None:
            return None
        return (tokens_in * self.input_price + tokens_out * self.output_price) / 1_000_000


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timeout_seconds: float = Field(default=300, gt=0)
    max_tokens: int = Field(default=8192, gt=0)
    models: list[ModelConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_names(self) -> "Config":
        names = [m.name for m in self.models]
        if len(names) != len(set(names)):
            raise ValueError("duplicate model names")
        return self


def load_config(path: Path) -> Config:
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
