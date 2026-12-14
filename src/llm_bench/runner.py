"""Run tasks against models and record one row per call."""

import time
from collections.abc import Iterator
from dataclasses import dataclass

from llm_bench.config import ModelConfig
from llm_bench.providers import Provider, ProviderError
from llm_bench.scoring import score
from llm_bench.tasks import Task


@dataclass(frozen=True)
class Record:
    model: str
    provider: str
    task_id: str
    schema: str
    language: str
    cold_start: bool
    latency_s: float
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float | None = None
    valid: bool | None = None
    accuracy: float | None = None
    stop_reason: str | None = None
    error: str | None = None
    output: str | None = None


def run_model(model: ModelConfig, provider: Provider, tasks: list[Task]) -> Iterator[Record]:
    """Yield a record per task. Raises ProviderError if the model is unavailable."""
    provider.prepare(model)
    for index, task in enumerate(tasks):
        yield _run_task(model, provider, task, cold_start=index == 0)


def _run_task(model: ModelConfig, provider: Provider, task: Task, cold_start: bool) -> Record:
    base = {
        "model": model.name,
        "provider": model.provider,
        "task_id": task.id,
        "schema": task.schema_name,
        "language": task.language,
        "cold_start": cold_start,
    }
    start = time.perf_counter()
    try:
        result = provider.extract(model, task.input, task.schema_cls)
    except ProviderError as exc:
        return Record(**base, latency_s=time.perf_counter() - start, error=str(exc))
    latency = time.perf_counter() - start
    scored = score(result.text, task.expected, task.schema_cls)
    return Record(
        **base,
        latency_s=latency,
        tokens_in=result.tokens_in,
        tokens_out=result.tokens_out,
        cost_usd=model.cost(result.tokens_in, result.tokens_out),
        valid=scored.valid,
        accuracy=scored.accuracy,
        stop_reason=result.stop_reason,
        output=result.text,
    )
