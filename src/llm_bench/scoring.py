"""Schema validation and field-by-field accuracy."""

import json
import math
import unicodedata
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from llm_bench.schemas import Schema

NUMBER_TOLERANCE = 0.01
_MISSING = object()


@dataclass(frozen=True)
class Score:
    valid: bool
    correct: int
    total: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0


def score(raw_text: str, expected: dict[str, Any], schema: type[Schema]) -> Score:
    """Score a raw model answer.

    Accuracy is computed on any parseable JSON, even when it breaks the schema,
    so the two metrics stay independent. Unparseable output scores 0.
    """
    correct, total = compare(expected, _parse(raw_text))
    return Score(valid=is_valid(raw_text, schema), correct=correct, total=total)


def is_valid(raw_text: str, schema: type[Schema]) -> bool:
    try:
        schema.model_validate_json(raw_text, strict=True)
    except ValidationError:
        return False
    return True


def compare(expected: Any, actual: Any) -> tuple[int, int]:
    """Return (correct, total) over the union of leaf fields of both values."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        keys = expected.keys() | actual.keys()
        return _sum(compare(expected.get(k, _MISSING), actual.get(k, _MISSING)) for k in keys)
    if isinstance(expected, list) and isinstance(actual, list) and (expected or actual):
        return _compare_lists(expected, actual)
    if _is_container(expected) or _is_container(actual):
        return (1, 1) if expected == actual else (0, max(_leaves(expected), _leaves(actual)))
    return int(_same_scalar(expected, actual)), 1


def _compare_lists(expected: list[Any], actual: list[Any]) -> tuple[int, int]:
    """Pair items by best match, so one skipped item does not shift the rest."""
    candidates = []
    for i, exp in enumerate(expected):
        for j, act in enumerate(actual):
            correct, total = compare(exp, act)
            candidates.append((-correct / total, abs(i - j), i, j, correct, total))

    used_expected: set[int] = set()
    used_actual: set[int] = set()
    results = []
    for _, _, i, j, correct, total in sorted(candidates):
        if i not in used_expected and j not in used_actual:
            used_expected.add(i)
            used_actual.add(j)
            results.append((correct, total))

    results += [(0, _leaves(v)) for i, v in enumerate(expected) if i not in used_expected]
    results += [(0, _leaves(v)) for j, v in enumerate(actual) if j not in used_actual]
    return _sum(results)


def _same_scalar(expected: Any, actual: Any) -> bool:
    if isinstance(expected, str) and isinstance(actual, str):
        return _normalize(expected) == _normalize(actual)
    if _is_number(expected) and _is_number(actual):
        return math.isclose(expected, actual, rel_tol=0, abs_tol=NUMBER_TOLERANCE)
    return type(expected) is type(actual) and expected == actual


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_container(value: Any) -> bool:
    return isinstance(value, dict | list)


def _leaves(value: Any) -> int:
    if isinstance(value, dict):
        return sum(_leaves(v) for v in value.values()) or 1
    if isinstance(value, list):
        return sum(_leaves(v) for v in value) or 1
    return 1


def _sum(pairs: Any) -> tuple[int, int]:
    correct = total = 0
    for c, t in pairs:
        correct += c
        total += t
    return correct, total


def _parse(raw_text: str) -> Any:
    try:
        return json.loads(raw_text)
    except (ValueError, RecursionError):
        return _MISSING
