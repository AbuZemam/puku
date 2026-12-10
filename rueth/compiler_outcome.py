"""Stage 1 & 2 of the deterministic compiler: quote masking and outcome extraction.

Quote masking runs FIRST, before any regex or boolean splitting, so that a
memo such as ``"transfer to Ali and Karim"`` cannot be mistaken for a
boolean connector.  Masked literals are restored to their exact original
text (case, spaces, escapes and Bangla/Unicode preserved) only when a leaf
value is finally constructed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .spec import (
    DECISION_APPROVE,
    DECISION_DECLINE,
    DECISION_HOLD,
    REASON_ACCOUNT_TAKEOVER,
    REASON_CARD_TESTING,
    REASON_DORMANT_REACTIVATION,
    REASON_MULE_ACTIVITY,
    REASON_NONE,
    REASON_SOCIAL_ENGINEERING_SCAM,
)

# --------------------------------------------------------------------------
# Quote masking
# --------------------------------------------------------------------------

#: Matches a double-quoted literal, honouring backslash escapes.
_QUOTE_RE = re.compile(r'"((?:[^"\\]|\\.)*)"', re.DOTALL)

_PLACEHOLDER_RE = re.compile(r"__Q(\d+)__")


@dataclass
class QuoteMasker:
    """Replaces quoted literals with ``__Q<n>__`` placeholders.

    The original (still escaped) text of every literal is retained so that
    it can be restored verbatim later.
    """

    literals: list[str] = field(default_factory=list)

    def mask(self, text: str) -> str:
        """Return *text* with every double-quoted literal replaced."""

        def _replace(match: re.Match[str]) -> str:
            self.literals.append(match.group(1))
            return f"__Q{len(self.literals) - 1}__"

        return _QUOTE_RE.sub(_replace, text)

    def restore(self, token: str) -> str:
        """Restore a single placeholder to its original *unescaped* text."""
        match = _PLACEHOLDER_RE.fullmatch(token.strip())
        if match is None:
            return token
        raw = self.literals[int(match.group(1))]
        return _unescape(raw)

    def restore_all(self, text: str) -> str:
        """Restore every placeholder occurring in *text*."""

        def _replace(match: re.Match[str]) -> str:
            return self.restore(match.group(0))

        return _PLACEHOLDER_RE.sub(_replace, text)


def _unescape(raw: str) -> str:
    """Decode backslash escapes inside a masked literal."""
    out: list[str] = []
    i = 0
    length = len(raw)
    while i < length:
        char = raw[i]
        if char == "\\" and i + 1 < length:
            nxt = raw[i + 1]
            if nxt == "n":
                out.append("\n")
            elif nxt == "t":
                out.append("\t")
            elif nxt == "r":
                out.append("\r")
            elif nxt == '"':
                out.append('"')
            elif nxt == "\\":
                out.append("\\")
            elif nxt == "/":
                out.append("/")
            elif nxt == "u" and i + 5 < length:
                try:
                    out.append(chr(int(raw[i + 2 : i + 6], 16)))
                    i += 6
                    continue
                except ValueError:
                    out.append(char)
            else:
                out.append(char)
                out.append(nxt)
                i += 2
                continue
            i += 2
            continue
        out.append(char)
        i += 1
    return "".join(out)


# --------------------------------------------------------------------------
# Stage 2: outcome & stop extraction
# --------------------------------------------------------------------------

_STOP_TRUE = (
    "don't check any further rules",
    "dont check any further rules",
    "do not check any further rules",
    "don't check any more rules",
    "do not check any more rules",
    "stop checking further rules",
    "stop checking any further rules",
)

_STOP_FALSE = (
    "keep checking the rest",
    "keep checking other rules",
    "keep checking the remaining rules",
    "continue checking the rest",
    "continue checking other rules",
)

_DECISION_PATTERNS: tuple[tuple[str, str], ...] = (
    ("decline it", DECISION_DECLINE),
    ("decline the transaction", DECISION_DECLINE),
    ("decline this transaction", DECISION_DECLINE),
    ("decline", DECISION_DECLINE),
    ("hold it", DECISION_HOLD),
    ("hold the transaction", DECISION_HOLD),
    ("hold this transaction", DECISION_HOLD),
    ("hold", DECISION_HOLD),
    ("approve it", DECISION_APPROVE),
    ("approve the transaction", DECISION_APPROVE),
    ("approve this transaction", DECISION_APPROVE),
    ("approve", DECISION_APPROVE),
)

#: Phrases that belong to the outcome clause and must be stripped with it.
#:
#: Rule Language §1.7 says HOLD is said as "hold it (for the analysts)", so
#: "for the analysts" is part of the outcome, not of the condition.  Left
#: in place it would become a spurious condition clause.
_OUTCOME_FILLER_PHRASES: tuple[str, ...] = (
    "for the analysts",
    "for analyst review",
    "for review by the analysts",
    "pending analyst review",
    "pending review",
    "for the review of the analysts",
)

#: Reason phrases, as the desk says them (§1.7):
#:
#:     "as an account takeover", "as mule activity", "as a social
#:     engineering scam", "as card testing", "as a dormant reactivation";
#:     NONE: "with no fraud reason".
#:
#: The leading "as a" / "as an" / "with" belongs to the phrase and is
#: stripped with it, so that it cannot survive as a stray condition clause.
_REASON_PATTERNS: tuple[tuple[str, str], ...] = (
    ("as a social engineering scam", REASON_SOCIAL_ENGINEERING_SCAM),
    ("as social engineering scam", REASON_SOCIAL_ENGINEERING_SCAM),
    ("social engineering scam", REASON_SOCIAL_ENGINEERING_SCAM),
    ("as a dormant reactivation", REASON_DORMANT_REACTIVATION),
    ("as dormant reactivation", REASON_DORMANT_REACTIVATION),
    ("dormant reactivation", REASON_DORMANT_REACTIVATION),
    ("as an account takeover", REASON_ACCOUNT_TAKEOVER),
    ("as account takeover", REASON_ACCOUNT_TAKEOVER),
    ("account takeover", REASON_ACCOUNT_TAKEOVER),
    ("as card testing", REASON_CARD_TESTING),
    ("as a card testing", REASON_CARD_TESTING),
    ("card testing", REASON_CARD_TESTING),
    ("as mule activity", REASON_MULE_ACTIVITY),
    ("as a mule activity", REASON_MULE_ACTIVITY),
    ("mule activity", REASON_MULE_ACTIVITY),
    ("with no fraud reason", REASON_NONE),
    ("no fraud reason", REASON_NONE),
    ("with no reason", REASON_NONE),
    ("no reason", REASON_NONE),
)

#: Trigger words removed after the outcome clause has been stripped.
_TRIGGER_WORDS: tuple[str, ...] = (
    "once that matches",
    "once this matches",
    "when that matches",
    "when this matches",
    "if and only if",
    "and then",
    "then",
    "and",
    "when",
    "if",
    "unless",
    "provided that",
    "in case",
    "after that",
    "after",
    "once",
    "that",
    "this",
    "there is",
    "there are",
    "it is",
    "it's",
)

_FREEZE_PATTERN = re.compile(r"\bfreeze\s+(?:the\s+)?account\b", re.IGNORECASE)


@dataclass
class Outcome:
    """The compiled outcome of a rule."""

    decision: str = DECISION_APPROVE
    reason: str = REASON_NONE
    freeze: bool = False
    stop: bool = False
    has_stop: bool = False


def _strip_clause(text: str, clause: str) -> str:
    """Remove *clause* from *text*, cleaning up leftover punctuation.

    A connector that immediately precedes the removed clause ("..., and keep
    checking the rest") is removed with it, so that no dangling "and"
    survives to be read as a condition.
    """
    pattern = re.compile(re.escape(clause), re.IGNORECASE)
    new_text = pattern.sub(" ", text)
    # Drop a connector that now dangles at the end of the text, together
    # with any trailing punctuation.
    new_text = re.sub(r"(?:\s+(?:and|or)\b|\s*,)?\s*[,.;:]?\s*$", "", new_text)
    new_text = re.sub(r"\s+", " ", new_text)
    new_text = re.sub(r"\s+([,.;:])", r"\1", new_text)
    new_text = re.sub(r"^[\s,.;:]+", "", new_text)
    return new_text.strip()


def _strip_outcome_fillers(text: str) -> str:
    """Remove the parenthetical phrases that belong to the outcome clause.

    Rule Language §1.7 says HOLD is said as "hold it (for the analysts)", so
    "for the analysts" is part of the outcome, not of the condition.  Left
    in place it would become a spurious condition clause.
    """
    working = text
    for phrase in _OUTCOME_FILLER_PHRASES:
        working = _strip_clause(working, phrase)
    return working


def extract_stop(text: str) -> tuple[str, bool, bool]:
    """Extract and strip the stop clause.

    Returns ``(remaining_text, stop_value, found)``.
    """
    lowered = text.lower()
    for phrase in _STOP_TRUE:
        if phrase in lowered:
            return _strip_clause(text, phrase), True, True
    for phrase in _STOP_FALSE:
        if phrase in lowered:
            return _strip_clause(text, phrase), False, True
    return text, False, False


def extract_outcome(text: str) -> tuple[str, Outcome]:
    """Extract and strip the decision / reason / freeze outcome clause.

    The outcome may appear at the start or the end of the rule text and may
    be split across sentences, so the search is performed repeatedly until
    no further clause can be removed.
    """
    outcome = Outcome()
    working = text

    # Freeze is only meaningful on DECLINE, but it can be matched before we
    # know the decision - so record it and reconcile afterwards.
    freeze_match = _FREEZE_PATTERN.search(working)
    if freeze_match is not None:
        outcome.freeze = True
        working = _strip_clause(working, freeze_match.group(0))

    # Decision: prefer the pattern that occurs latest in the string so that
    # "hold it" inside a condition cannot beat a trailing "decline it".
    decision_found = False
    for _ in range(4):
        best: tuple[int, str] | None = None
        for phrase, decision in _DECISION_PATTERNS:
            for match in re.finditer(re.escape(phrase), working, re.IGNORECASE):
                # Avoid matching a word that is part of a longer word
                # (e.g. "hold" inside "household").
                start, end = match.span()
                if start > 0 and working[start - 1].isalpha():
                    continue
                if end < len(working) and working[end].isalpha():
                    continue
                if best is None or start > best[0]:
                    best = (start, phrase)
                    best_decision = decision
        if best is None:
            break
        start, phrase = best
        outcome.decision = best_decision
        decision_found = True
        working = _strip_clause(working, phrase)
        # Do not look for another decision keyword.
        break

    if not decision_found:
        # Fall back to the earliest occurrence anywhere in the text.
        for phrase, decision in _DECISION_PATTERNS:
            if re.search(re.escape(phrase), working, re.IGNORECASE):
                outcome.decision = decision
                working = _strip_clause(working, phrase)
                break

    # Reason.
    lowered = working.lower()
    for phrase, reason in _REASON_PATTERNS:
        if phrase in lowered:
            outcome.reason = reason
            working = _strip_clause(working, phrase)
            break

    # "hold it (for the analysts) as an account takeover" - the
    # parenthetical belongs to the outcome, so it is stripped with it.
    working = _strip_outcome_fillers(working)

    if outcome.freeze and outcome.decision != DECISION_DECLINE:
        outcome.freeze = False

    return working.strip(), outcome


def strip_triggers(text: str) -> str:
    """Remove leading trigger words such as ``if``/``when``/``then``."""
    working = text.strip()

    # The negation phrase "it is not the case that" starts with "it is",
    # which is also a trigger word - it must be protected.  The check runs
    # on every iteration because a leading "if" is stripped first.
    negated = False
    prefix = "it is not the case that"

    changed = True
    while changed:
        changed = False
        lowered = working.lower()

        if not negated and lowered.startswith(prefix):
            negated = True
            working = working[len(prefix) :].strip()
            continue

        for trigger in _TRIGGER_WORDS:
            if lowered.startswith(trigger + " "):
                working = working[len(trigger) :].strip()
                changed = True
                break
            if lowered == trigger:
                working = ""
                break

    if negated:
        working = f"{prefix} {working}"

    return working.strip()


def normalize_condition_text(text: str) -> str:
    """Normalise whitespace and trailing punctuation in a condition span."""
    working = re.sub(r"\s+", " ", text).strip()
    working = re.sub(r"\s+([,.;:])", r"\1", working)
    working = re.sub(r"^[,.;:\s]+", "", working)
    working = re.sub(r"[,.;:\s]+$", "", working)
    return working
