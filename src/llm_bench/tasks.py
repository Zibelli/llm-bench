"""Load benchmark tasks from tasks/*.json."""

import json
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_bench.schemas import SCHEMAS, Schema


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str
    language: Literal["pt", "en"]
    schema_name: str = Field(alias="schema")
    input: str = Field(min_length=1)
    expected: dict[str, Any]

    @property
    def schema_cls(self) -> type[Schema]:
        return SCHEMAS[self.schema_name]

    @model_validator(mode="after")
    def _expected_matches_schema(self) -> "Task":
        if self.schema_name not in SCHEMAS:
            raise ValueError(f"unknown schema {self.schema_name!r}")
        self.schema_cls.model_validate_json(json.dumps(self.expected), strict=True)
        return self


def load_tasks(directory: Path) -> list[Task]:
    tasks = []
    for path in sorted(directory.glob("*.json")):
        try:
            task = Task.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if task.id != path.stem:
            raise ValueError(f"{path}: id {task.id!r} does not match the file name")
        tasks.append(task)
    if not tasks:
        raise ValueError(f"no tasks found in {directory}")
    return tasks


def select_tasks(tasks: list[Task], patterns: list[str]) -> list[Task]:
    """Keep tasks whose id matches any pattern (exact id or glob)."""
    for pattern in patterns:
        if not any(fnmatchcase(t.id, pattern) for t in tasks):
            raise ValueError(f"no task matches {pattern!r}")
    return [t for t in tasks if any(fnmatchcase(t.id, p) for p in patterns)]
