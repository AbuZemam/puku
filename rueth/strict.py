"""Type-strict JSON comparison helpers.

The spec is explicit that Python's `1 == True` must never leak into
idempotency checks or operator evaluation:

    >>> strict_json_equal({"a": 1}, {"a": True})
    False
    >>> strict_json_equal(1, 1.0)
    False

Every comparison in the system that decides *whether two payloads are the
same* or *whether a fact satisfies an operator* goes through this module.
"""

from __future__ import annotations

import unicodedata
from typing import Any

from .spec import (
    OP_CONTAINS_ANY,
    OP_EQ,
    OP_GT,
    OP_GTE,
    OP_IN,
    OP_IS_MISSING,
    OP_LT,
    OP_LTE,
    OP_NEQ,
    OP_NOT_IN,
)


def strict_json_equal(a: Any, b: Any) -> bool:
    """Recursively compare two JSON values with strict type equality.

    Rules:
      * ``type(a) is type(b)`` must hold at every level.  ``1`` != ``True``,
        ``1`` != ``1.0``, ``0`` != ``False``.
      * ``dict`` compares by key set and then by value.
      * ``list`` compares element-wise, order significant.
      * ``str``/``int``/``float``/``bool``/``None`` compare by value once the
        types have been checked equal.
    """
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        for key, value in a.items():
            if key not in b:
                return False
            if not strict_json_equal(value, b[key]):
                return False
        return True
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(strict_json_equal(x, y) for x, y in zip(a, b))
    return a == b


def is_int(value: Any) -> bool:
    """True only for a genuine ``int`` - ``bool`` is excluded.

    ``type(x) is int`` is used deliberately rather than ``isinstance`` so
    that ``True`` (a subclass of ``int``) never counts as a number.
    """
    return type(value) is int


def is_number(value: Any) -> bool:
    """True for a genuine ``int`` or ``float`` (never ``bool``)."""
    return type(value) is int or type(value) is float


def distinct_key(value: Any) -> tuple[type, Any]:
    """A hashable key that keeps differing types apart.

    ``1`` and ``True`` must occupy different slots in a "distinct count"
    set, so the key is ``(type(value), value)``.
    """
    return (type(value), value)


def _type_matches(fact: Any, expected: Any) -> bool:
    """Type gate shared by the ordering operators.

    A fact only satisfies ``gt``/``gte``/``lt``/``lte``/``eq``/``neq`` when
    its runtime type matches the comparison value's type.  Comparing an
    ``int`` fact against a ``str`` operand is a mismatch, not an error.
    """
    if expected is None:
        return False
    if is_int(expected):
        return is_int(fact)
    if isinstance(expected, bool):
        return isinstance(fact, bool)
    if isinstance(expected, str):
        return isinstance(fact, str)
    if isinstance(expected, float):
        return type(fact) is float or is_int(fact)
    return type(fact) is type(expected)


def evaluate_operator(op: str, fact: Any, value: Any) -> bool:
    """Evaluate one leaf of a compiled rule against a resolved fact value.

    Contract (spec §1.5 / audit item 2):

      * If the fact is missing or ``None`` the leaf is ``False`` - for
        *every* operator except ``is_missing``.  This includes ``neq`` and
        ``not_in``; "the fact is not equal to X" must not be satisfied by
        the absence of the fact.
      * ``is_missing`` is ``True`` when the fact is missing or ``None``.
        An empty string ``""`` is **present**, so ``is_missing`` is ``False``
        for it.
      * A wrong-typed fact also evaluates to ``False`` for every operator
        except ``is_missing``.
    """
    if op == OP_IS_MISSING:
        return fact is None

    if fact is None:
        return False

    if op == OP_EQ:
        return _type_matches(fact, value) and strict_json_equal(fact, value)

    if op == OP_NEQ:
        # Not-equal also requires matching types.  A fact of the wrong type
        # is not evidence of inequality.
        if not _type_matches(fact, value):
            return False
        return not strict_json_equal(fact, value)

    if op == OP_GT:
        return _type_matches(fact, value) and is_number(fact) and is_number(value) and fact > value

    if op == OP_GTE:
        return _type_matches(fact, value) and is_number(fact) and is_number(value) and fact >= value

    if op == OP_LT:
        return _type_matches(fact, value) and is_number(fact) and is_number(value) and fact < value

    if op == OP_LTE:
        return _type_matches(fact, value) and is_number(fact) and is_number(value) and fact <= value

    if op == OP_IN:
        if not isinstance(value, list):
            return False
        return any(_type_matches(fact, candidate) and strict_json_equal(fact, candidate) for candidate in value)

    if op == OP_NOT_IN:
        if not isinstance(value, list):
            return False
        return not any(
            _type_matches(fact, candidate) and strict_json_equal(fact, candidate) for candidate in value
        )

    if op == OP_CONTAINS_ANY:
        if not isinstance(value, list):
            return False
        if not isinstance(fact, str):
            return False
        haystack = unicodedata.normalize("NFC", fact).lower()
        for candidate in value:
            if isinstance(candidate, str) and unicodedata.normalize("NFC", candidate).lower() in haystack:
                return True
        return False

    raise ValueError(f"unknown operator: {op!r}")
