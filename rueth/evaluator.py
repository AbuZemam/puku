"""The rule evaluation engine.

Evaluates a compiled ruleset against a resolved fact set, honouring:

  * ``all`` / ``any`` / ``not`` nesting (§1.3),
  * ``stop: true`` - once a rule matches, later rules are not evaluated
    (but their facts are still computed and echoed),
  * type-strict operator semantics (see :mod:`rueth.strict`).

A leaf is **false** whenever its fact is missing, null, or of a type the
operator does not accept - for every operator except ``is_missing``.  This
includes ``neq`` and ``not_in``: "the fact is not equal to X" is not
satisfied by the absence of the fact (§1.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from .strict import evaluate_operator
from .spec import (
    BUILTIN_FACT_SET,
    DECISION_ACK,
    EVENT_FIELD_SET,
    REASON_NONE,
    UNKNOWN_FACT,
    event_get,
)


@dataclass
class RuleMatch:
    """A rule that matched, and what it decided."""

    rule_id: str
    decision: str
    reason: str
    freeze: bool = False
    stop: bool = False
    text: str = ""


@dataclass
class EvaluationResult:
    """The outcome of evaluating a ruleset."""

    matched_rules: list[RuleMatch] = field(default_factory=list)
    decision: str = DECISION_ACK
    reason_codes: list[str] = field(default_factory=list)
    actions: list[dict[str, Any]] = field(default_factory=list)
    frozen: bool = False
    stopped: bool = False


def _is_money_out(event: dict[str, Any]) -> bool:
    """Whether *event* is a money-out event (§10.1)."""
    from .spec import MONEY_OUT_TYPES

    return event.get("type") in MONEY_OUT_TYPES


def resolve_builtin_fact(
    name: str,
    ctx: Any,
    session: Any = None,
    event: dict[str, Any] | None = None,
) -> Any:
    """Resolve one of the 8 built-in facts against the current event (§2).

    * ``account.balance`` - what the customer could still spend from
      ``account_id`` *just before* this event.  Money-out events only.
    * ``txn.hour`` - the hour a Dhaka clock showed when the event happened,
      0-23.  Money-out events only.
    * ``txn.geo_is_home`` - ``geo`` is exactly ``customer.home_geo``.
      Money-out events that carry a ``geo``; missing on the others.
    * ``txn.amount_pct_of_monthly_avg`` -
      ``floor(amount * 100 / max(1, avg_monthly_out))``.  Money-out only.
    * ``counterparty.is_new`` - ``first_seen`` is null.  Transfers only.
    * ``counterparty.first_seen_days`` - days since the customer first paid
      this payee, counted on a Dhaka calendar.  Missing if ``first_seen`` is
      null.  Transfers only.
    * ``counterparty.confirmed_fraud`` - the analysts have confirmed this
      payee as a fraudster.  Transfers only.
    * ``counterparty.mins_since_beneficiary_add`` - whole minutes since the
      customer last added this payee as a beneficiary.  Missing if never.
      Transfers only.
    """
    current = event if event is not None else ctx.current
    money_out = _is_money_out(current)

    if name == "account.balance":
        if not money_out:
            return None
        if session is None:
            return None
        return session.ledger.balance_of(current.get("account_id"))

    if name == "txn.hour":
        if not money_out:
            return None
        stamp = ctx.current.get("ts")
        parsed = None
        if stamp is not None:
            from .features import parse_ts

            parsed = parse_ts(stamp)
        if parsed is None:
            return None
        from .features import dhaka

        return dhaka(parsed).hour

    if name == "txn.geo_is_home":
        if not money_out:
            return None
        geo = current.get("geo")
        if geo is None:
            return None
        home_geo = event_get(current, "customer.home_geo")
        if home_geo is None:
            return None
        return geo == home_geo

    if name == "txn.amount_pct_of_monthly_avg":
        if not money_out:
            return None
        amount = current.get("amount")
        if not isinstance(amount, (int, float)) or isinstance(amount, bool):
            return None
        avg = event_get(current, "customer.avg_monthly_out")
        if not isinstance(avg, (int, float)) or isinstance(avg, bool):
            return None
        return (amount * 100) // max(1, avg)

    if name == "counterparty.is_new":
        if current.get("type") != "TRANSFER":
            return None
        counterparty = current.get("counterparty")
        if not isinstance(counterparty, dict):
            return None
        return counterparty.get("first_seen") is None

    if name == "counterparty.confirmed_fraud":
        if current.get("type") != "TRANSFER":
            return None
        counterparty = current.get("counterparty")
        if not isinstance(counterparty, dict):
            return None
        target = counterparty.get("account_id")
        if target is None:
            return None
        if session is None:
            return False
        return target in session.confirmed_fraud_payees

    if name == "counterparty.first_seen_days":
        if current.get("type") != "TRANSFER":
            return None
        counterparty = current.get("counterparty")
        if not isinstance(counterparty, dict):
            return None
        first_seen = counterparty.get("first_seen")
        if first_seen is None:
            return None
        return _days_since(first_seen, current)

    if name == "counterparty.mins_since_beneficiary_add":
        if current.get("type") != "TRANSFER":
            return None
        counterparty = current.get("counterparty")
        if not isinstance(counterparty, dict):
            return None
        target = counterparty.get("account_id")
        if target is None:
            return None
        if session is None:
            return None
        latest = session.latest_beneficiary_add(current, target)
        if latest is None:
            return None
        from .features import event_ts

        stamp = event_ts(latest)
        now = event_ts(current)
        if stamp is None or now is None:
            return None
        return int((now - stamp).total_seconds() // 60)

    if name.startswith("event."):
        return event_get(current, name[len("event.") :])

    return None


def _days_since(first_seen: Any, current: dict[str, Any]) -> int | None:
    """Days between *first_seen* and the current event, on a Dhaka calendar."""
    from .features import dhaka, event_ts, parse_ts

    start = parse_ts(first_seen) if isinstance(first_seen, str) else first_seen
    if start is None:
        return None
    now = event_ts(current)
    if now is None:
        return None
    if isinstance(start, date) and not isinstance(start, datetime):
        start_date = start
    else:
        start_date = dhaka(start).date()
    return (dhaka(now).date() - start_date).days


def evaluate_node(node: dict[str, Any], facts: dict[str, Any]) -> bool:
    """Evaluate one AST node against the resolved facts."""
    if "not" in node:
        return not evaluate_node(node["not"], facts)

    if "all" in node:
        # An empty "all" is vacuously True; an empty "any" is False.
        return all(evaluate_node(child, facts) for child in node["all"])

    if "any" in node:
        return any(evaluate_node(child, facts) for child in node["any"])

    fact_name = node.get("fact")
    if fact_name == UNKNOWN_FACT:
        # A metric that is not in §2 resolves to "missing", so every
        # operator other than is_missing is False.
        return evaluate_operator(node.get("op", "eq"), None, node.get("value"))

    value = facts.get(fact_name)
    return evaluate_operator(node.get("op", "eq"), value, node.get("value"))


def evaluate_ruleset(
    rules: list[Any],
    facts: dict[str, Any],
) -> EvaluationResult:
    """Evaluate *rules* against *facts* and return the decision.

    Rules are evaluated in order.  The first rule whose condition matches
    determines the decision.  A matching rule with ``stop: True`` halts
    evaluation of the remaining rules; otherwise evaluation continues and
    later matches may override the earlier decision.
    """
    result = EvaluationResult()

    precedence = {"APPROVE": 1, "HOLD": 2, "DECLINE": 3}
    best_rank = 0
    seen_reasons: list[str] = []

    for rule in rules:
        if not getattr(rule, "enabled", True):
            continue

        if not evaluate_node(rule.condition, facts):
            continue

        match = RuleMatch(
            rule_id=rule.id,
            decision=rule.decision,
            reason=rule.reason,
            freeze=rule.freeze,
            stop=rule.stop,
            text=rule.text,
        )
        result.matched_rules.append(match)

        rank = precedence.get(rule.decision, 0)
        if rank > best_rank:
            best_rank = rank
            result.decision = rule.decision

        if rule.reason and rule.reason != REASON_NONE and rule.reason not in seen_reasons:
            seen_reasons.append(rule.reason)

        if rule.decision == "DECLINE" and rule.freeze:
            result.frozen = True

        if rule.stop:
            result.stopped = True
            break

    if not result.matched_rules:
        result.decision = DECISION_ACK
        result.reason_codes = [REASON_NONE]
    else:
        result.reason_codes = seen_reasons if seen_reasons else [REASON_NONE]
        if result.decision != "DECLINE":
            result.frozen = False

    return result


def referenced_fact_order(rules: list[Any]) -> list[str]:
    """Every fact the enabled rules read, in the order they read it.

    Rule Language §1.2 says a rule's text names its condition, its outcome
    and its stop flag - in that order.  Reading the facts in the same order
    makes the echoed ``facts`` object read like the rule text.
    """
    names: list[str] = []
    seen: set[str] = set()

    for rule in rules:
        if not getattr(rule, "enabled", True):
            continue
        for fact in rule.referenced_facts_in_order():
            if fact in seen:
                continue
            seen.add(fact)
            names.append(fact)

    return names


def referenced_features(rules: list[Any]) -> set[str]:
    """Every feature name referenced by the enabled rules in *rules*."""
    names: set[str] = set()
    for rule in rules:
        if not getattr(rule, "enabled", True):
            continue
        for fact in rule.referenced_facts():
            if fact.startswith("f."):
                names.add(fact)
    return names


def referenced_builtin_facts(rules: list[Any]) -> set[str]:
    """Every built-in fact referenced by the enabled rules in *rules*.

    A built-in fact is one of the §2 keyword-table entries - either one of
    the eight named facts or one of the ``event.*`` fields a rule may read
    directly.
    """
    names: set[str] = set()
    for rule in rules:
        if not getattr(rule, "enabled", True):
            continue
        for fact in rule.referenced_facts():
            if fact in BUILTIN_FACT_SET or fact in EVENT_FIELD_SET:
                names.add(fact)
    return names
