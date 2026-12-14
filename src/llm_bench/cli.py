"""Command line entry point: `uv run bench`."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from llm_bench.config import Config, ModelConfig, load_config
from llm_bench.providers import ProviderError, build_provider, has_anthropic_key
from llm_bench.report import summarize, summary_table, write_reports
from llm_bench.runner import Record, run_model
from llm_bench.tasks import Task, load_tasks, select_tasks

CONFIG_PATH = Path("config.yaml")
TASKS_DIR = Path("tasks")
RESULTS_DIR = Path("results")


def _csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench", description="Compare models on structured extraction."
    )
    parser.add_argument("--models", type=_csv_list, help="comma-separated names from config.yaml")
    parser.add_argument("--tasks", type=_csv_list, help="comma-separated task ids or globs")
    parser.add_argument("--only-ollama", action="store_true", help="never call the Anthropic API")
    parser.add_argument(
        "--dry-run", action="store_true", help="validate and list the calls, without any network"
    )
    return parser


def select_models(
    config: Config, names: list[str] | None, only_ollama: bool
) -> list[ModelConfig]:
    models = config.models
    if names is not None:
        unknown = set(names) - {m.name for m in models}
        if unknown:
            raise ValueError(f"not in config.yaml: {', '.join(sorted(unknown))}")
        models = [m for m in models if m.name in names]
    if only_ollama:
        models = [m for m in models if m.provider == "ollama"]
    elif any(m.provider == "anthropic" for m in models) and not has_anthropic_key():
        _warn("ANTHROPIC_API_KEY is empty, skipping Claude models")
        models = [m for m in models if m.provider != "anthropic"]
    if not models:
        raise ValueError("no models left to run")
    return models


def run(config: Config, models: list[ModelConfig], tasks: list[Task]) -> list[Record]:
    records: list[Record] = []
    try:
        for model in models:
            print(f"\n{model.name}")
            try:
                provider = build_provider(model.provider, config)
                for record in run_model(model, provider, tasks):
                    records.append(record)
                    print(f"  {_progress(record)}", flush=True)
            except ProviderError as exc:
                _warn(f"skipping {model.name}: {exc}")
    except KeyboardInterrupt:
        _warn("interrupted, saving the calls made so far")
    return records


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv(Path(".env"))
    try:
        config = load_config(CONFIG_PATH)
        tasks = load_tasks(TASKS_DIR)
        if args.tasks is not None:
            tasks = select_tasks(tasks, args.tasks)
        models = select_models(config, args.models, args.only_ollama)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        for model in models:
            print(f"{model.name} ({model.provider}): {len(tasks)} calls")
        print("Tasks: " + ", ".join(t.id for t in tasks))
        print(f"Dry run: {len(models) * len(tasks)} calls planned, none made.")
        return 0

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    records = run(config, models, tasks)
    if not records:
        print("error: no calls were made", file=sys.stderr)
        return 1
    csv_path, md_path = write_reports(records, RESULTS_DIR, stamp)
    print(f"\n{summary_table(summarize(records))}\n\nSaved {csv_path} and {md_path}")
    return 1 if all(r.error for r in records) else 0


def _progress(record: Record) -> str:
    head = f"{record.task_id:<16} {record.latency_s:6.2f}s"
    if record.error:
        return f"{head}  ERROR {record.error}"
    valid = "valid" if record.valid else "INVALID"
    cold = "  (cold)" if record.cold_start else ""
    return f"{head}  {valid:<7} {100 * (record.accuracy or 0):5.1f}%{cold}"


def _warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)
