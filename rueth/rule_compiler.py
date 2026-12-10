"""Deterministic English-to-AST rule compiler.

Public entry point::

    from rueth.rule_compiler import compile_rule
    result = compile_rule("decline it if the amount is more than 100000")

The compiler is fully deterministic and has **no external LLM dependency**.
It runs four stages in order:

  1. **Quote masking** - every ``"..."`` literal is replaced by a
     ``__Q<n>__`` placeholder before any regex or boolean splitting so that
     memos containing ``and``/``or``/commas cannot break parsing.
  2. **Outcome & stop extraction** - ``decision``, ``reason``, ``freeze``
     and ``stop`` are pulled out of the rule text, which may place them at
     the start or the end or split them across sentences.
  3. **Recursive boolean tree parsing** - the remaining condition text is
     compiled into a nested ``all``/``any``/``not``/leaf AST.
  4. **Strict leaf parsing** - each leaf becomes ``{fact, op, value}`` with
     an exactly-typed value and an exactly-resolved §2 fact.

When a clause names a metric that is not in §2 the compiler emits
``{"fact": "__unknown_fact__", ...}`` rather than raising, so that the
clause simply evaluates to ``False`` at runtime.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .compiler_leaf import Leaf
from .compiler_outcome import (
    Outcome,
    QuoteMasker,
    extract_outcome,
    extract_stop,
    normalize_condition_text,
    strip_triggers,
)
from .compiler_tree import ParseError, parse_condition
from .spec import (
    DECISION_APPROVE,
    REASON_NONE,
    UNKNOWN_FACT,
    is_known_fact,
)


class CompilationError(Exception):
    """Raised when a rule cannot be compiled at all.

    ``COMPILATION_FAILED`` is a *runtime* 422, so this exception is caught
    by the API layer and turned into that response.
    """


@dataclass
class CompiledRule:
    """A rule compiled from natural language into an executable AST."""

    id: str
    text: str
    condition: dict[str, Any]
    decision: str = DECISION_APPROVE
    reason: str = REASON_NONE
    freeze: bool = False
    stop: bool = False
    enabled: bool = True
    priority: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "condition": self.condition,
            "decision": self.decision,
            "reason": self.reason,
            "freeze": self.freeze,
            "stop": self.stop,
            "enabled": self.enabled,
        }

    def referenced_facts(self) -> set[str]:
        """Every fact name mentioned anywhere in the condition tree."""
        found: set[str] = set()
        _collect_facts(self.condition, found)
        return found

    def referenced_facts_in_order(self) -> list[str]:
        """Every fact name mentioned in the condition tree, in reading order.

        The tree is walked left to right, so the facts come out in the
        order the rule text names them.
        """
        found: list[str] = []
        seen: set[str] = set()
        _collect_facts_in_order(self.condition, found, seen)
        return found


def _collect_facts_in_order(node: Any, into: list[str], seen: set[str]) -> None:
    """Walk an AST collecting every ``fact`` name, in reading order."""
    if isinstance(node, dict):
        name = node.get("fact")
        if isinstance(name, str) and name not in seen:
            seen.add(name)
            into.append(name)
        for value in node.values():
            _collect_facts_in_order(value, into, seen)
    elif isinstance(node, list):
        for value in node:
            _collect_facts_in_order(value, into, seen)


def _collect_facts(node: Any, into: set[str]) -> None:
    """Walk an AST collecting every ``fact`` name."""
    if isinstance(node, dict):
        name = node.get("fact")
        if isinstance(name, str):
            into.add(name)
        for value in node.values():
            _collect_facts(value, into)
    elif isinstance(node, list):
        for value in node:
            _collect_facts(value, into)


def _leaf_fact(leaf: Leaf) -> str:
    """Resolve the fact name a leaf refers to.

    An empty fact name means the clause was an explicit typed literal
    (``"the number 7000"``) with no subject; such a clause is treated as
    referring to the event amount when the value is numeric and to the
    unknown-fact placeholder otherwise.
    """
    if leaf.fact:
        return leaf.fact
    if isinstance(leaf.value, (int, float)) and not isinstance(leaf.value, bool):
        return "event.amount"
    return UNKNOWN_FACT


def compile_condition(text: str, masker: QuoteMasker) -> dict[str, Any]:
    """Compile a condition clause (or list of clauses) into an AST."""
    working = normalize_condition_text(text)
    if not working:
        raise CompilationError("empty condition")
    ast = parse_condition(working, masker)
    return _normalize_ast(ast)


def _normalize_ast(node: Any) -> dict[str, Any]:
    """Normalise a parsed AST: resolve leaf fact names and recurse."""
    if not isinstance(node, dict):
        raise CompilationError("unexpected AST node")
    if "fact" in node:
        leaf = Leaf(fact=node.get("fact", ""), op=node.get("op", "eq"), value=node.get("value"))
        return leaf.to_ast() | {"fact": _leaf_fact(leaf)}
    if "not" in node:
        return {"not": _normalize_ast(node["not"])}
    if "all" in node:
        children: list[dict[str, Any]] = []
        for child in node["all"]:
            normalised = _normalize_ast(child)
            # A conjunction inside a conjunction is the same conjunction.
            # Rule Language §1.7 shows the Night 0 rule as a flat ``all``
            # whose last child is the nested ``any``, so the redundant
            # inner ``all`` is flattened away here.
            if "all" in normalised:
                children.extend(normalised["all"])
            else:
                children.append(normalised)
        return {"all": children}
    if "any" in node:
        children = []
        for child in node["any"]:
            normalised = _normalize_ast(child)
            if "any" in normalised:
                children.extend(normalised["any"])
            else:
                children.append(normalised)
        return {"any": children}
    raise CompilationError(f"unexpected AST node: {sorted(node)}")


def _clean_condition_text(text: str) -> str:
    """Remove the leftovers of the outcome clause from a condition.

    After the outcome has been stripped, two kinds of debris can remain:

      * a dangling connective at the end ("..., and" before "don't check
        any further rules"), and
      * a trigger word that sat in the middle of the sentence ("..., then
        decline it").

    Neither names a condition, so neither may become one.
    """
    working = text.strip()

    # A trailing connective with nothing after it.
    working = re.sub(r"[.,;:\s]*\b(?:once|when)\s+(?:that|this)\s+matches\s*$", "", working, flags=re.IGNORECASE)
    working = re.sub(r"(?:,)?\s*\b(?:and|or|but|then)\s*$", "", working, flags=re.IGNORECASE)

    # A mid-sentence "then" that introduced the outcome clause.
    working = re.sub(r",\s*\bthen\b\s*(?=.*\b(?:decline|hold|approve)\b)", "", working, flags=re.IGNORECASE)
    working = re.sub(r"\bthen\b\s*(?=.*\b(?:decline|hold|approve)\b)", "", working, flags=re.IGNORECASE)

    return re.sub(r"\s+", " ", working).strip()


def compile_rule_text(text: str, rule_id: str = "RULE") -> CompiledRule:
    """Compile a natural-language rule into a :class:`CompiledRule`.

    Raises :class:`CompilationError` when the text cannot be compiled.
    """
    if not isinstance(text, str) or not text.strip():
        raise CompilationError("rule text is empty")

    # --- Stage 1: quote masking ------------------------------------------
    masker = QuoteMasker()
    masked = masker.mask(text)

    # --- Stage 2a: stop extraction (first, per spec) ---------------------
    working, stop_value, stop_found = extract_stop(masked)
    stop = stop_value if stop_found else False

    # --- Stage 2b: outcome extraction ------------------------------------
    working, outcome = extract_outcome(working)
    outcome.stop = stop

    # --- Stage 2c: trigger stripping -------------------------------------
    working = strip_triggers(working)
    working = _clean_condition_text(working)
    working = normalize_condition_text(working)

    if not working:
        raise CompilationError("rule has no condition text")

    # --- Stage 3 & 4: boolean tree + leaves ------------------------------
    try:
        condition = compile_condition(working, masker)
    except ParseError as exc:
        raise CompilationError(str(exc)) from exc

    _validate_ast(condition)

    return CompiledRule(
        id=rule_id,
        text=text,
        condition=condition,
        decision=outcome.decision,
        reason=outcome.reason,
        freeze=outcome.freeze,
        stop=outcome.stop,
    )


def _validate_ast(node: dict[str, Any]) -> None:
    """Reject ASTs that reference facts outside the §2 vocabulary.

    ``__unknown_fact__`` is explicitly allowed - it is the "metric is not in
    the table" escape hatch.
    """
    facts: set[str] = set()
    _collect_facts(node, facts)
    for name in facts:
        if name == UNKNOWN_FACT:
            continue
        if not is_known_fact(name):
            raise CompilationError(f"unknown fact: {name}")


def compile_rule(text: str, rule_id: str = "RULE") -> CompiledRule:
    """Compile a natural-language rule.  Alias for :func:`compile_rule_text`."""
    return compile_rule_text(text, rule_id)


def compile_ruleset(ruleset: Any) -> list[CompiledRule]:
    """Compile a whole ruleset, raising on the first failure.

    Accepts either the spec's ruleset object::

        {"version": "R-1", "default": {...}, "rules": [{...}, ...]}

    or a bare list of rule objects.  Rules are evaluated in ``priority``
    order (lower first), with ties broken by ``id`` in ascending code-point
    order (§1.2).
    """
    if isinstance(ruleset, dict):
        raw_rules = ruleset.get("rules")
    else:
        raw_rules = ruleset

    if raw_rules is None:
        return []
    if not isinstance(raw_rules, list):
        raise CompilationError("ruleset 'rules' must be a list")

    compiled: list[CompiledRule] = []
    for index, rule in enumerate(raw_rules):
        if isinstance(rule, str):
            compiled.append(compile_rule(rule, f"R-{index + 1}"))
            continue
        if not isinstance(rule, dict):
            raise CompilationError("rule must be a string or an object")
        text = rule.get("text") or rule.get("rule") or rule.get("condition_text")
        if not isinstance(text, str):
            raise CompilationError("rule object is missing 'text'")
        rule_id = str(rule.get("id") or f"R-{index + 1}")
        result = compile_rule(text, rule_id)
        if "enabled" in rule:
            result.enabled = bool(rule["enabled"])
        priority = rule.get("priority")
        result.priority = priority if isinstance(priority, int) else index
        compiled.append(result)

    # Lower priority first; ties broken by id in ascending code-point order.
    compiled.sort(key=lambda r: (r.priority, r.id))
    return compiled


# --------------------------------------------------------------------------
# Reverse direction: AST -> natural language (used by tooling and tests)
# --------------------------------------------------------------------------

_OP_TEXT = {
    "eq": "is",
    "neq": "is not equal to",
    "gt": "is more than",
    "gte": "is at least",
    "lt": "is less than",
    "lte": "is at most",
    "in": "is one of",
    "not_in": "is none of",
    "contains_any": "contains any of these, ignoring case:",
    "is_missing": "is missing or null",
}


def _value_text(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return ", ".join(_value_text(item) for item in value)
    return f'"{value}"'


def ast_to_text(node: dict[str, Any]) -> str:
    """Render a compiled AST back into readable English."""
    if "not" in node:
        return f"it is not the case that {ast_to_text(node['not'])}"
    if "all" in node:
        children = node["all"]
        if not children:
            return "all of an empty list of conditions"
        return "all of these: " + " and ".join(ast_to_text(child) for child in children)
    if "any" in node:
        children = node["any"]
        if not children:
            return "any of an empty list of conditions"
        return "any one of these: " + " or ".join(ast_to_text(child) for child in children)
    op = node.get("op", "eq")
    phrase = _OP_TEXT.get(op, op)
    return f"{node.get('fact', UNKNOWN_FACT)} {phrase} {_value_text(node.get('value'))}"
