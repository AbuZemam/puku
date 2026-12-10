"""Stage 3 of the compiler: the recursive boolean tree parser.

Handles every §1.7 grouping form recursively:

  * empty groups      - ``all of an empty list of conditions``
  * negation          - ``it is not the case that <X>``
  * explicit headers  - ``all of these:`` / ``any one of these:``
  * paired combinators- ``both <A> and <B>`` / ``either <A> or <B>``
  * spoken connectors  - ``on top of both of those``, ``and also``,
                        ``, and ``, ``, or ``, ``; ``

Nested ``both ... and ...`` / ``either ... or ...`` spans are respected so
that precedence is never mis-grouped.  (The spec guarantees the source text
never contains a bare ambiguous ``A and B or C``.)
"""

from __future__ import annotations

import re
from typing import Any

from .compiler_leaf import Leaf, parse_leaf
from .compiler_outcome import QuoteMasker, normalize_condition_text

# --------------------------------------------------------------------------
# Group headers
# --------------------------------------------------------------------------

_ALL_HEADERS: tuple[str, ...] = (
    "all of these",
    "all of the following",
    "all of these conditions",
    "all of the following conditions",
    "things come together",
    "all of these rules",
    "all of the following rules",
)

_ANY_HEADERS: tuple[str, ...] = (
    "any one of these",
    "any of these",
    "at least one of these",
    "any one of the following",
    "any of the following",
    "at least one of the following",
    "any of these conditions",
    "any of the following conditions",
)

#: ``N things come together:`` - a counted all-header.
_COUNT_ALL_RE = re.compile(r"^(?:\d+|two|three|four|five|six|seven|eight|nine|ten)\s+things(?:\s+come\s+together|\s+hold|\s+are\s+true|\s+match)?\s*:?\s*", re.IGNORECASE)

_EMPTY_ALL_RE = re.compile(r"\ball\s+of\s+an?\s+empty\s+list\s+of\s+conditions\b", re.IGNORECASE)
_EMPTY_ANY_RE = re.compile(r"\bany\s+of\s+an?\s+empty\s+list\s+of\s+conditions\b", re.IGNORECASE)

_NOT_RE = re.compile(r"^\s*it\s+is\s+not\s+the\s+case\s+that\s+(?P<body>.+)$", re.IGNORECASE | re.DOTALL)

_BOTH_RE = re.compile(r"^\s*both\s+(?P<body>.+)$", re.IGNORECASE | re.DOTALL)
_EITHER_RE = re.compile(r"^\s*either\s+(?P<body>.+)$", re.IGNORECASE | re.DOTALL)

#: Spoken connectors that chain sibling clauses at the same level.
_SENTENCE_CONNECTORS: tuple[str, ...] = (
    "on top of both of those",
    "on top of those",
    "in addition to both of those",
    "as well as both of those",
    "and also",
    "as well as",
    "in addition to",
    "along with",
    "and also that",
)

#: Separators that split a chain of clauses.
_CHAIN_SEPARATORS: tuple[str, ...] = (
    ", and ",
    ", or ",
    "; ",
    ", ",
)


class ParseError(Exception):
    """Raised when a condition clause cannot be compiled."""


def _strip_trailing_stop(text: str) -> str:
    """Remove a trailing connective such as ``and`` left by an outcome strip."""
    return re.sub(r"\s+\band\s*$", "", text, flags=re.IGNORECASE)


def _find_header(text: str) -> tuple[str | None, str]:
    """Detect an explicit group header.

    Returns ``(kind, remainder)`` where *kind* is ``"all"``, ``"any"`` or
    ``None``.  ``remainder`` is the text after the header (and its colon).

    The header must sit at the *start* of the clause.  Without that rule a
    clause such as "the last memo contains any of these: ..." would be
    mistaken for an ``any`` group.
    """
    lowered = text.lower()

    match = _COUNT_ALL_RE.match(text)
    if match is not None:
        return "all", text[match.end() :]

    for header in _ANY_HEADERS:
        if not lowered.startswith(header):
            continue
        remainder = text[len(header) :]
        remainder = remainder.lstrip()
        if remainder.startswith(":"):
            remainder = remainder[1:]
        return "any", remainder.lstrip()

    for header in _ALL_HEADERS:
        if not lowered.startswith(header):
            continue
        remainder = text[len(header) :]
        remainder = remainder.lstrip()
        if remainder.startswith(":"):
            remainder = remainder[1:]
        return "all", remainder.lstrip()

    return None, text


def _split_top_level(text: str, masker: QuoteMasker) -> list[str]:
    """Split a clause list into its parts at the top level.

    Nested ``both ... and ...`` and ``either ... or ...`` spans are kept
    intact, and a top-level ``and``/``or`` is only split when the clause
    list is unambiguous.
    """
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    paren = 0
    index = 0
    length = len(text)
    lowered = text.lower()

    # A clause that opens a list ("contains any of these: ..." / "is one of
    # these: ...") keeps everything after the colon as one unit - the commas
    # inside belong to the list, not to the boolean structure.
    list_body = _list_body_start(lowered)

    while index < length:
        char = text[index]

        # A parenthetical is a single unit: §1.7 says outgoing payments are
        # "always said with their four kinds", so "(transfers, MFS cash-outs,
        # card payments or bill payments)" names one metric, not four
        # conditions.
        if char == "(":
            paren += 1
            current.append(char)
            index += 1
            continue
        if char == ")":
            paren = max(0, paren - 1)
            current.append(char)
            index += 1
            continue

        # Everything from the list body onwards is one unit: the commas in
        # there belong to the list, not to the boolean structure.
        if list_body is not None and index >= list_body:
            current.append(text[index])
            index += 1
            continue

        # Track nested paired-combinator spans.
        if lowered.startswith("both ", index) and depth == 0:
            depth += 1
            current.append(text[index : index + 5])
            index += 5
            continue
        if lowered.startswith("either ", index) and depth == 0:
            depth += 1
            current.append(text[index : index + 7])
            index += 7
            continue
        if depth > 0:
            if lowered.startswith(" and ", index) or lowered.startswith(" or ", index):
                protected = _protected_span(lowered, index)
                if protected is not None:
                    current.append(text[index : protected])
                    index = protected
                    continue
                step = 5 if lowered.startswith(" and ", index) else 4
                depth -= 1
                current.append(text[index : index + step])
                index += step
                continue

        if char == ";" and depth == 0 and paren == 0:
            parts.append("".join(current).strip())
            current = []
            index += 1
            continue

        if char == "," and depth == 0 and paren == 0:
            following = text[index + 1 :]
            stripped = following.lstrip()
            if stripped.lower().startswith(("and ", "or ")):
                # ", and " / ", or " - split here and drop the connective.
                parts.append("".join(current).strip())
                current = []
                consumed_spaces = len(following) - len(stripped)
                index = index + 1 + consumed_spaces + 3  # skip ", " + "and"/"or"
                continue
            if stripped:
                # A plain ", " separates two clauses.
                parts.append("".join(current).strip())
                current = []
                index = index + 1
                continue

        current.append(char)
        index += 1

    parts.append("".join(current).strip())
    return [part for part in parts if part]


def _list_body_start(lowered: str) -> int | None:
    """Index at which a clause's list body begins, if the clause has one.

    The returned index covers the whole list *header phrase* so that the
    comma inside "contains any of these, ignoring case:" is not mistaken
    for a clause separator.
    """
    for marker in (
        "contains any of these, ignoring case:",
        "contains any of these ignoring case:",
        "contains any of these:",
        "is one of these:",
        "is none of these:",
        "is one of:",
        "is none of:",
    ):
        index = lowered.find(marker)
        if index != -1:
            return index
    # A colon-less variant: "is one of these __Q0__, __Q1__".
    for marker in (
        "contains any of these, ignoring case",
        "contains any of these ignoring case",
        "is one of these",
        "is none of these",
    ):
        index = lowered.find(marker)
        if index != -1:
            return index
    return None


def _split_on_connective(text: str) -> list[str]:
    """Split a clause list on top-level ``and``/``or`` words.

    Only used when the clause list is *not* already separated by
    punctuation.  A trailing connective is preserved as a marker so the
    caller can keep grouping correctly.

    Comparison phrases that contain a connective are protected: "50000 Taka
    or more", "60 minutes ago or less" and "is missing or null" are single
    clauses, not two.
    """
    parts: list[str] = []
    depth = 0
    paren = 0
    current: list[str] = []
    index = 0
    length = len(text)
    lowered = text.lower()

    while index < length:
        char = text[index]

        # A parenthetical is one unit: §1.7 says outgoing payments are
        # "always said with their four kinds", so "(transfers, MFS cash-outs,
        # card payments or bill payments)" names one metric.
        if char == "(":
            paren += 1
            current.append(char)
            index += 1
            continue
        if char == ")":
            paren = max(0, paren - 1)
            current.append(char)
            index += 1
            continue

        if paren > 0:
            current.append(char)
            index += 1
            continue

        if lowered.startswith("both ", index) and depth == 0:
            depth += 1
            current.append(text[index : index + 5])
            index += 5
            continue
        if lowered.startswith("either ", index) and depth == 0:
            depth += 1
            current.append(text[index : index + 7])
            index += 7
            continue
        if depth > 0:
            if lowered.startswith(" and ", index) or lowered.startswith(" or ", index):
                protected = _protected_span(lowered, index)
                if protected is not None:
                    current.append(text[index : protected])
                    index = protected
                    continue
                step = 5 if lowered.startswith(" and ", index) else 4
                depth -= 1
                current.append(text[index : index + step])
                index += step
                continue

        if depth == 0 and (lowered.startswith(" and ", index) or lowered.startswith(" or ", index)):
            protected = _protected_span(lowered, index)
            if protected is not None:
                current.append(text[index : protected])
                index = protected
                continue
            step = 5 if lowered.startswith(" and ", index) else 4
            parts.append("".join(current).strip())
            current = []
            index += step
            continue

        current.append(char)
        index += 1

    parts.append("".join(current).strip())
    return [part for part in parts if part]


#: Comparison phrases whose internal connective must never split a clause.
_PROTECTED_PHRASES: tuple[str, ...] = (
    "or more",
    "or less",
    "or fewer",
    "is missing or null",
    "are missing or null",
    "is none of",
    "is one of",
)

#: Protected phrases that *contain* the connective " or ".  Splitting at
#: their " or " would break them into two clauses, so the whole phrase is
#: kept together.  The tuple holds (head, tail): the phrase is
#: ``head + " or " + tail``.
_SPANNING_PHRASES: tuple[tuple[str, str], ...] = (
    ("is missing", "null"),
    ("are missing", "null"),
)


def _protected_span(lowered: str, index: int) -> int | None:
    """The end of a protected phrase starting at *index*, if any.

    *index* points at the space before the connective.  The returned value
    is the index just past the protected phrase.
    """
    for phrase in _PROTECTED_PHRASES:
        if lowered.startswith(phrase, index + 1):
            return index + 1 + len(phrase)
    # The connective may sit *inside* the phrase rather than after it:
    # "is missing or null" is protected at the " or null" split, where the
    # phrase starts before the connective and ends after it.
    for head, tail in _SPANNING_PHRASES:
        phrase = f"{head} or {tail}"
        start = lowered.rfind(head, 0, index + 1)
        if start < 0:
            continue
        if lowered.startswith(phrase, start):
            return start + len(phrase)
    return None


def _find_paired_split(text: str) -> tuple[str, str, str] | None:
    """Find the top-level ``and``/``or`` inside a ``both``/``either`` span.

    The text may or may not still carry the ``both``/``either`` keyword -
    the caller usually strips it first.  Returns ``(left, connective,
    right)`` or ``None``.
    """
    depth = 0
    index = 0
    length = len(text)
    lowered = text.lower()

    # A leading paired-combinator keyword opens the span.
    for keyword in ("either ", "both "):
        if lowered.startswith(keyword):
            depth = 1
            index = len(keyword)
            break
    else:
        # The caller already stripped the keyword - the span is open.
        depth = 1
        index = 0

    while index < length:
        # A parenthetical is one unit.
        if text[index] == "(":
            end = text.find(")", index)
            if end < 0:
                break
            index = end + 1
            continue

        if lowered.startswith("both ", index) and depth == 0:
            depth += 1
            index += 5
            continue
        if lowered.startswith("either ", index) and depth == 0:
            depth += 1
            index += 7
            continue
        if depth > 0:
            if lowered.startswith(" and ", index) or lowered.startswith(" or ", index):
                # A boundary phrase ("50000 Taka or more") is one clause,
                # not a split point.
                protected = _protected_span(lowered, index)
                if protected is not None:
                    index = protected
                    continue
                # The connective that closes the *outermost* paired span is
                # the split point.
                if depth == 1:
                    is_and = lowered.startswith(" and ", index)
                    connective = "and" if is_and else "or"
                    width = 5 if is_and else 4
                    left = text[:index].strip()
                    right = text[index + width :].strip()
                    # Strip the paired-combinator keyword from the left.
                    for keyword in ("either ", "both "):
                        if left.lower().startswith(keyword):
                            left = left[len(keyword) :].strip()
                            break
                    return left, connective, right
                step = 5 if lowered.startswith(" and ", index) else 4
                depth -= 1
                index += step
                continue

        index += 1

    return None


def parse_condition(text: str, masker: QuoteMasker, depth: int = 0) -> dict[str, Any]:
    """Recursively compile a condition clause into a boolean AST.

    The AST is a dict of one of:

      * ``{"all": [ ... ]}``
      * ``{"any": [ ... ]}``
      * ``{"not": {...}}``
      * ``{"fact": ..., "op": ..., "value": ...}``
    """
    if depth > 32:
        raise ParseError("condition nesting too deep")

    working = normalize_condition_text(text)
    if not working:
        raise ParseError("empty condition clause")

    lowered = working.lower()

    # --- empty groups -----------------------------------------------------
    if _EMPTY_ALL_RE.search(lowered):
        return {"all": []}
    if _EMPTY_ANY_RE.search(lowered):
        return {"any": []}

    # --- negation ---------------------------------------------------------
    match = _NOT_RE.match(working)
    if match is not None:
        return {"not": parse_condition(match.group("body"), masker, depth + 1)}

    # --- a spoken group prefix ---------------------------------------------
    # "on top of both of those either A or B" - the prefix and its reference
    # back to the earlier group name no condition, so they are removed and
    # the rest is compiled.  This runs before the connector search, which
    # would otherwise split at the prefix and leave an orphan clause.
    stripped = _strip_group_prefix(working)
    if stripped is not None and stripped != working:
        return parse_condition(stripped, masker, depth + 1)

    # --- explicit group header -------------------------------------------
    kind, remainder = _find_header(working)
    if kind is not None:
        if not remainder.strip():
            return {kind: []}
        children = _compile_clause_list(remainder, masker, depth)
        return {kind: children}

    # --- paired combinators ----------------------------------------------
    match = _BOTH_RE.match(working)
    if match is not None:
        body = match.group("body").strip()
        split = _find_paired_split(body)
        if split is not None:
            left, connective, right = split
            if connective == "and":
                return {
                    "all": [
                        parse_condition(left, masker, depth + 1),
                        parse_condition(right, masker, depth + 1),
                    ]
                }
            return {
                "any": [
                    parse_condition(left, masker, depth + 1),
                    parse_condition(right, masker, depth + 1),
                ]
            }
        return {"all": [parse_condition(body, masker, depth + 1)]}

    match = _EITHER_RE.match(working)
    if match is not None:
        body = match.group("body").strip()
        split = _find_paired_split(body)
        if split is not None:
            left, connective, right = split
            if connective == "or":
                return {
                    "any": [
                        parse_condition(left, masker, depth + 1),
                        parse_condition(right, masker, depth + 1),
                    ]
                }
            return {
                "all": [
                    parse_condition(left, masker, depth + 1),
                    parse_condition(right, masker, depth + 1),
                ]
            }
        return {"any": [parse_condition(body, masker, depth + 1)]}

    # --- spoken connectors ------------------------------------------------
    for connector in _SENTENCE_CONNECTORS:
        index = lowered.find(connector)
        if index == -1:
            continue
        left = working[:index].strip()
        right = working[index + len(connector) :].strip()
        if not left or not right:
            continue
        # "on top of both of those" refers back to the group that came
        # before; the reference names no condition and is removed with the
        # connector.
        left = _strip_group_reference(left)
        # The connective that introduced the group stays behind on the
        # left: "A, and B, and on top of both of those".  It is removed
        # with the reference.
        left = re.sub(r"(?:,)?\s*\b(?:and|or|but)\s*$", "", left, flags=re.IGNORECASE).strip()
        if not left or not right:
            continue
        # The left side may itself be a list of clauses ("A, and B"), so
        # it is compiled as a clause list rather than as a single clause.
        return {
            "all": [
                {"all": _compile_clause_list(left, masker, depth + 1)},
                parse_condition(right, masker, depth + 1),
            ]
        }

    # --- list of clauses --------------------------------------------------
    children = _compile_clause_list(working, masker, depth)
    if len(children) == 1:
        return children[0]
    return {"all": children}


def _compile_clause_list(text: str, masker: QuoteMasker, depth: int) -> list[dict[str, Any]]:
    """Compile a comma/semicolon separated list of clauses."""
    parts = _split_top_level(text, masker)
    if len(parts) == 1:
        # Not comma separated - try the word-level connective split.
        word_parts = _split_on_connective(text)
        # The guard is per *part*, not per whole clause: "the event type is
        # TRANSFER and the amount is more than 100" is two clauses, and the
        # operator phrase belongs to the second one only.  A whole-clause
        # guard would swallow the first clause into the second leaf.
        if len(word_parts) > 1 and not _is_single_leaf(text) and _parts_are_leaves(word_parts):
            parts = word_parts

    if len(parts) == 1:
        # A paired combinator may sit behind a spoken prefix: "on top of
        # both of those either A or B".  The prefix names no condition, so
        # it is dropped and the combinator is split at its own level.
        stripped = _strip_group_prefix(text)
        if stripped is not None and stripped != text:
            return _compile_clause_list(stripped, masker, depth)

    if len(parts) == 1 and (_is_single_leaf(parts[0]) or _has_operator_phrase(parts[0])):
        # The whole clause is one leaf - compile it directly so that we
        # never recurse forever on an unsplittable clause.
        return [parse_leaf_node(parts[0], masker)]

    children: list[dict[str, Any]] = []
    for part in parts:
        cleaned = _strip_trailing_stop(part).strip()
        if not cleaned:
            continue
        children.append(parse_condition(cleaned, masker, depth + 1))
    return children


#: Spoken prefixes that introduce a group without naming a condition.
#: §1.7: "on top of both of those", "and also".
_GROUP_PREFIXES: tuple[str, ...] = (
    "on top of both of those",
    "on top of those",
    "on top of that",
    "in addition to both of those",
    "in addition to those",
    "along with both of those",
    "as well as both of those",
    "besides both of those",
    "and also",
    "also",
    "plus",
)

#: References back to an already-stated group.  They name no condition, so
#: they are removed together with the prefix that introduces them.
_GROUP_REFERENCES: tuple[str, ...] = (
    "both of those",
    "either of those",
    "all of those",
    "any of those",
    "those",
)


def _strip_group_reference(text: str) -> str:
    """Remove a trailing reference back to an already-stated group.

    "on top of both of those" refers to the group that came before; the
    reference itself names no condition, so it must not become one.
    """
    working = text.strip()
    for reference in _GROUP_REFERENCES:
        if working.lower().endswith(reference):
            return working[: -len(reference)].strip()
    return working


def _strip_group_prefix(text: str) -> str | None:
    """Remove a spoken group prefix from *text*, if it has one.

    Returns the stripped text, or ``None`` when there is no prefix.
    """
    working = normalize_condition_text(text)
    lowered = working.lower()
    for prefix in _GROUP_PREFIXES:
        if not lowered.startswith(prefix):
            continue
        remainder = working[len(prefix) :].strip()
        # "on top of both of those either A or B" - the reference back to
        # the earlier group names no condition of its own.
        for reference in _GROUP_REFERENCES:
            if remainder.lower().startswith(reference):
                remainder = remainder[len(reference) :].strip()
                break
        if remainder:
            return remainder
    return None


def _is_single_leaf(text: str) -> bool:
    """True when *text* is a single leaf clause rather than a group.

    A clause is a leaf when it contains no group header, no paired
    combinator, no negation and no top-level connective.
    """
    working = normalize_condition_text(text)
    if not working:
        return False
    lowered = working.lower()

    if _EMPTY_ALL_RE.search(lowered) or _EMPTY_ANY_RE.search(lowered):
        return False
    if _NOT_RE.match(working):
        return False
    if _BOTH_RE.match(working) or _EITHER_RE.match(working):
        return False
    if _find_header(working)[0] is not None:
        return False
    for connector in _SENTENCE_CONNECTORS:
        if connector in lowered:
            return False
    if _find_paired_split(working) is not None:
        return False

    # A clause that names a comparison phrase is a leaf even when it also
    # contains the word "and" or "or" - "is missing or null",
    # "1000 or more" and "is none of these" must not be split apart.
    if _has_operator_phrase(working):
        return True

    return True


def _parts_are_leaves(parts: list[str]) -> bool:
    """True when every part of a connective split is a leaf on its own.

    A part is a leaf when it names no further connective - it may still
    contain a comparison phrase ("1000 or more"), which binds tighter than
    a boolean connective and is handled by the leaf parser.
    """
    return all(_is_single_leaf(part) for part in parts)


def _has_operator_phrase(text: str) -> bool:
    """True when *text* contains a comparison phrase that binds tighter
    than a boolean connective."""
    lowered = text.lower()
    for phrase in (
        "is missing or null",
        "are missing or null",
        "is missing",
        "is null",
        "is not equal to",
        "is something other than",
        "is equal to",
        "is one of",
        "is none of",
        "is not one of",
        "contains any of these",
        "or more",
        "or less",
        "no more than",
        "at least",
        "at most",
        "more than",
        "less than",
        "greater than",
    ):
        if phrase in lowered:
            return True
    return False


def parse_leaf_node(text: str, masker: QuoteMasker) -> dict[str, Any]:
    """Compile a clause that is known to be a leaf."""
    leaf: Leaf = parse_leaf(text, masker)
    return leaf.to_ast()
