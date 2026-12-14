"""Aggregate records and write the CSV and Markdown reports."""

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from statistics import fmean

from llm_bench.runner import Record


@dataclass(frozen=True)
class Summary:
    model: str
    calls: int
    errors: int
    latency_mean: float | None
    latency_p95: float | None
    latency_cold: float | None
    valid_pct: float | None
    accuracy_pct: float | None
    tokens_in: int
    tokens_out: int
    cost_usd: float | None


def percentile(values: list[float], pct: float) -> float:
    """Percentile with linear interpolation between closest ranks."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(records: list[Record]) -> list[Summary]:
    by_model: dict[str, list[Record]] = {}
    for record in records:
        by_model.setdefault(record.model, []).append(record)
    return [_summarize_model(model, rows) for model, rows in by_model.items()]


def _summarize_model(model: str, rows: list[Record]) -> Summary:
    ok = [r for r in rows if r.error is None]
    warm = [r.latency_s for r in ok if not r.cold_start]
    cold = [r.latency_s for r in ok if r.cold_start]
    costs = [r.cost_usd for r in ok]
    return Summary(
        model=model,
        calls=len(rows),
        errors=len(rows) - len(ok),
        latency_mean=fmean(warm) if warm else None,
        latency_p95=percentile(warm, 95) if warm else None,
        latency_cold=cold[0] if cold else None,
        valid_pct=100 * fmean(bool(r.valid) for r in ok) if ok else None,
        accuracy_pct=100 * fmean(r.accuracy or 0.0 for r in ok) if ok else None,
        tokens_in=sum(r.tokens_in for r in ok),
        tokens_out=sum(r.tokens_out for r in ok),
        cost_usd=None if not ok or None in costs else sum(costs),
    )


def summary_table(summaries: list[Summary]) -> str:
    def num(value: float | None, spec: str) -> str:
        return "n/a" if value is None else format(value, spec)

    lines = [
        "| Model | Calls | Errors | Mean latency (s) | p95 latency (s) | Cold start (s) "
        "| Valid % | Accuracy % | Tokens in | Tokens out | Total cost (USD) |",
        "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for s in summaries:
        cells = [
            s.model,
            str(s.calls),
            str(s.errors),
            num(s.latency_mean, ".2f"),
            num(s.latency_p95, ".2f"),
            num(s.latency_cold, ".2f"),
            num(s.valid_pct, ".1f"),
            num(s.accuracy_pct, ".1f"),
            str(s.tokens_in),
            str(s.tokens_out),
            num(s.cost_usd, ".4f"),
        ]
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)


def write_reports(records: list[Record], directory: Path, stamp: str) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / f"{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[f.name for f in fields(Record)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in records)

    md_path = directory / f"{stamp}.md"
    tasks = len({r.task_id for r in records})
    md_path.write_text(
        f"# Benchmark {stamp}\n\n"
        f"{tasks} tasks, {len(records)} calls.\n\n"
        f"{summary_table(summarize(records))}\n\n"
        "Mean and p95 latency exclude each model's first call, shown as cold start. "
        "Failed calls count only under Errors. "
        "`n/a` cost means prices are missing in `config.yaml`.\n",
        encoding="utf-8",
    )
    return csv_path, md_path
