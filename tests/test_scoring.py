import json

import pytest

from llm_bench.schemas import SupportTicket
from llm_bench.scoring import compare, is_valid, score

TICKET = {
    "customer": {"name": "Ana Souza", "email": "ana@example.com", "phone": None},
    "category": "billing",
    "product": None,
    "order_id": "A-1",
    "is_urgent": False,
    "error_codes": ["E1", "E2"],
    "refund_amount": 59.9,
}
FIELDS = 10


def ticket(**changes):
    return json.dumps(TICKET | changes)


def test_perfect_answer():
    result = score(ticket(), TICKET, SupportTicket)
    assert (result.valid, result.correct, result.total) == (True, FIELDS, FIELDS)
    assert result.accuracy == 1.0


@pytest.mark.parametrize("raw", ["", "not json", '{"customer": ', "```json\n{}\n```"])
def test_unparseable_output_is_invalid_and_scores_zero(raw):
    result = score(raw, TICKET, SupportTicket)
    assert not result.valid
    assert (result.correct, result.total) == (0, FIELDS)


@pytest.mark.parametrize(
    "changes",
    [
        {"category": "sales"},
        {"category": "Billing"},
        {"is_urgent": "false"},
        {"refund_amount": "59.90"},
        {"error_codes": None},
        {"unexpected": 1},
    ],
)
def test_schema_violations(changes):
    assert not is_valid(ticket(**changes), SupportTicket)


def test_nullable_key_must_be_present():
    without_product = {k: v for k, v in TICKET.items() if k != "product"}
    assert not is_valid(json.dumps(without_product), SupportTicket)


def test_integer_is_valid_for_float_field():
    assert is_valid(ticket(refund_amount=60), SupportTicket)


def test_invalid_output_still_gets_partial_accuracy():
    result = score(ticket(category="sales"), TICKET, SupportTicket)
    assert not result.valid
    assert result.correct == FIELDS - 1


def test_valid_output_can_be_wrong():
    result = score(ticket(is_urgent=True, refund_amount=10.0), TICKET, SupportTicket)
    assert result.valid
    assert result.correct == FIELDS - 2


@pytest.mark.parametrize(
    ("expected", "actual", "same"),
    [
        ("Ana  Souza", " ana souza", True),
        ("São Paulo", "São Paulo", True),
        ("São Paulo", "Sao Paulo", False),
        (10, 10.0, True),
        (10.0, 10.005, True),
        (10.0, 10.02, False),
        (1, True, False),
        (0, False, False),
        (None, None, True),
        (None, "", False),
        ("10", 10, False),
    ],
)
def test_scalar_comparison(expected, actual, same):
    assert compare(expected, actual) == (int(same), 1)


def test_missing_key_is_not_the_same_as_null():
    assert compare({"a": None}, {}) == (0, 1)


def test_extra_key_is_penalized():
    assert compare({"a": 1}, {"a": 1, "b": 2}) == (1, 2)


def test_skipped_list_item_does_not_shift_the_others():
    items = [{"n": "a", "v": 1}, {"n": "b", "v": 2}, {"n": "c", "v": 3}]
    assert compare(items, items[1:]) == (4, 6)


def test_invented_list_item_is_penalized():
    assert compare(["a"], ["a", "b"]) == (1, 2)


def test_list_order_is_ignored():
    assert compare(["a", "b"], ["b", "a"]) == (2, 2)


def test_empty_lists():
    assert compare([], []) == (1, 1)
    assert compare([], ["x", "y"]) == (0, 2)
    assert compare(["x", "y"], []) == (0, 2)


def test_null_versus_object_counts_every_field():
    payment = {"amount": 1.0, "currency": "BRL"}
    assert compare(None, payment) == (0, 2)
    assert compare(payment, None) == (0, 2)
