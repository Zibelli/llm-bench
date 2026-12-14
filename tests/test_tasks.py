import json
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_bench.schemas import SCHEMAS
from llm_bench.scoring import score
from llm_bench.tasks import Task, load_tasks, select_tasks

TASKS = load_tasks(Path(__file__).parent.parent / "tasks")


def test_task_set_is_balanced():
    assert len(TASKS) == 20
    counts = Counter((t.schema_name, t.language) for t in TASKS)
    assert counts == {(s, lang): 2 for s in SCHEMAS for lang in ("pt", "en")}


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_gold_answer_scores_100(task):
    result = score(json.dumps(task.expected), task.expected, task.schema_cls)
    assert result.valid
    assert result.accuracy == 1.0


def test_task_with_bad_gold_is_rejected():
    data = {"id": "x", "language": "en", "schema": "Invoice", "input": "x", "expected": {}}
    with pytest.raises(ValidationError):
        Task.model_validate(data)


def test_task_with_unknown_schema_is_rejected():
    data = {"id": "x", "language": "en", "schema": "Nope", "input": "x", "expected": {}}
    with pytest.raises(ValidationError, match="unknown schema"):
        Task.model_validate(data)


def test_select_tasks_by_id_and_glob():
    selected = select_tasks(TASKS, ["invoice_*", "log_en_01"])
    assert len(selected) == 5
    with pytest.raises(ValueError, match="nope"):
        select_tasks(TASKS, ["nope"])
