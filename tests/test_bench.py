"""Runner, report and CLI, with a fake provider."""

import csv
import json
from pathlib import Path

import pytest

from llm_bench import cli
from llm_bench.config import ModelConfig, load_config
from llm_bench.providers import ProviderError, ProviderResult
from llm_bench.report import percentile, summarize, summary_table, write_reports
from llm_bench.runner import Record, run_model
from llm_bench.tasks import load_tasks

ROOT = Path(__file__).parent.parent
TASKS = load_tasks(ROOT / "tasks")[:3]
PRICED = ModelConfig(name="m", provider="anthropic", input_price=2, output_price=10)


class FakeProvider:
    """Answers the first task perfectly, the second with garbage, then fails."""

    def __init__(self):
        self.calls = 0

    def prepare(self, model):
        pass

    def extract(self, model, text, schema):
        self.calls += 1
        if self.calls == 1:
            return ProviderResult(json.dumps(TASKS[0].expected), 1000, 100, "end_turn")
        if self.calls == 2:
            return ProviderResult("oops", 1000, 100, "max_tokens")
        raise ProviderError("down")


def record(latency, cold=False, cost=0.0):
    return Record("m", "ollama", "t", "Invoice", "en", cold, latency, 1, 1, cost, True, 1.0)


def test_run_model_records():
    first, second, third = run_model(PRICED, FakeProvider(), TASKS)
    assert [r.cold_start for r in (first, second, third)] == [True, False, False]
    assert (first.valid, first.accuracy) == (True, 1.0)
    assert first.cost_usd == pytest.approx(0.003)
    assert (second.valid, second.accuracy) == (False, 0.0)
    assert (third.error, third.valid) == ("down", None)


def test_summary_keeps_errors_out_of_the_averages():
    [summary] = summarize(list(run_model(PRICED, FakeProvider(), TASKS)))
    assert (summary.calls, summary.errors) == (3, 1)
    assert (summary.valid_pct, summary.accuracy_pct) == (50.0, 50.0)
    assert summary.cost_usd == pytest.approx(0.006)


def test_summary_latency_excludes_cold_start():
    [summary] = summarize([record(30.0, cold=True), record(1.0), record(3.0)])
    assert summary.latency_cold == 30.0
    assert summary.latency_mean == 2.0
    assert summary.latency_p95 == pytest.approx(2.9)


def test_percentile():
    assert percentile([5.0], 95) == 5.0
    assert percentile([float(n) for n in range(101)], 95) == 95.0


def test_cost_is_zero_for_ollama_and_unknown_without_prices():
    assert ModelConfig(name="m", provider="ollama").cost(10, 10) == 0.0
    assert ModelConfig(name="m", provider="anthropic").cost(10, 10) is None
    [summary] = summarize([record(1.0, cost=None), record(1.0, cost=0.5)])
    assert summary.cost_usd is None
    assert "n/a" in summary_table([summary])


def test_write_reports(tmp_path):
    records = [record(2.0, cold=True), record(1.0)]
    csv_path, md_path = write_reports(records, tmp_path / "results", "20260101-000000")
    with csv_path.open(encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 2
    assert "| m | 2 | 0 | 1.00 |" in md_path.read_text(encoding="utf-8")


def test_models_without_key_are_skipped(monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    models = cli.select_models(load_config(ROOT / "config.yaml"), None, only_ollama=False)
    assert {m.provider for m in models} == {"ollama"}
    assert "skipping Claude models" in capsys.readouterr().err


def test_only_ollama_wins_even_with_a_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    models = cli.select_models(load_config(ROOT / "config.yaml"), None, only_ollama=True)
    assert [m.name for m in models] == ["qwen3:8b", "qwen2.5:latest"]


def test_dry_run_never_builds_a_provider(monkeypatch, capsys):
    def fail(*_):
        raise AssertionError("dry run must not build providers")

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(cli, "load_dotenv", lambda _: None)
    monkeypatch.setattr(cli, "build_provider", fail)
    assert cli.main(["--dry-run", "--only-ollama", "--tasks", "log_*"]) == 0
    assert "8 calls planned, none made" in capsys.readouterr().out


@pytest.mark.parametrize("args", [["--models", "nope"], ["--tasks", "nope"]])
def test_unknown_names_are_usage_errors(monkeypatch, args):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(cli, "load_dotenv", lambda _: None)
    assert cli.main([*args, "--dry-run", "--only-ollama"]) == 2
