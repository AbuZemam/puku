"""Session state: history, idempotency records, config, accounts and holds.

A session holds:

  * ``history`` - every valid, non-duplicate event, in ``seq`` order.
    Events that were *declined* are still appended; only invalid (400)
    events, stale/dropped events and duplicates are left out.
  * ``idempotency`` - ``seq`` -> the stored response, so that a duplicate
    returns exactly the same response.
  * ``config`` / ``accounts`` - initialised by ``SESSION_START``.
  * ``confirmed_fraud_payees`` - session-wide, across all customers.
  * ``counterparty_first_seen`` - the first Dhaka date a payee was seen.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from .features import DHAKA, dhaka, event_ts
from .ledger import Ledger
from .rule_compiler import CompiledRule
from .spec import DECISION_APPROVE, REASON_NONE


@dataclass
class Ruleset:
    """A compiled ruleset with its metadata.

    ``default_decision`` / ``default_reason`` are the ruleset's fallback
    (§1.2): "``default`` object ``{decision, reason}`` used when no rule
    matches."
    """

    rules: list[CompiledRule] = field(default_factory=list)
    version: int = 0
    name: str = "default"
    default_decision: str = DECISION_APPROVE
    default_reason: str = REASON_NONE

    def enabled_rules(self) -> list[CompiledRule]:
        return [rule for rule in self.rules if rule.enabled]


@dataclass
class Session:
    """One session's full state."""

    session_id: str
    created_at: datetime = field(default_factory=lambda: datetime.now(tz=DHAKA))
    history: list[dict[str, Any]] = field(default_factory=list)
    idempotency: dict[int, dict[str, Any]] = field(default_factory=dict)
    idempotency_payloads: dict[int, dict[str, Any]] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    accounts: set[str] = field(default_factory=set)
    ruleset: Ruleset = field(default_factory=Ruleset)
    confirmed_fraud_payees: set[Any] = field(default_factory=set)
    counterparty_first_seen: dict[Any, date] = field(default_factory=dict)
    ledger: Ledger = field(default_factory=Ledger)
    next_expected_seq: int = 1
    frozen_accounts: set[Any] = field(default_factory=set)
    ruleset_by_name: dict[str, Ruleset] = field(default_factory=dict)

    # -- history ----------------------------------------------------------

    def append_history(self, event: dict[str, Any]) -> None:
        """Append *event* to the history, keeping ``seq`` order."""
        self.history.append(event)
        self.history.sort(key=lambda e: _seq_of(e))

    def remember_first_seen(self, event: dict[str, Any]) -> None:
        """Record the first Dhaka date a counterparty was seen."""
        counterparty = event.get("counterparty")
        if not isinstance(counterparty, dict):
            return
        target = counterparty.get("account_id")
        if target is None:
            return
        if target in self.counterparty_first_seen:
            return
        stamp = event_ts(event)
        if stamp is None:
            return
        self.counterparty_first_seen[target] = dhaka(stamp).date()

    # -- rule-set defaults -------------------------------------------------

    def ruleset_default_decision(self) -> str:
        """The decision to use when no rule matched (§1.2)."""
        return self.ruleset.default_decision

    def ruleset_default_reason(self) -> str:
        """The reason to use when no rule matched (§1.2)."""
        return self.ruleset.default_reason

    # -- beneficiary tracking ----------------------------------------------

    def latest_beneficiary_add(
        self,
        event: dict[str, Any],
        target: Any,
    ) -> dict[str, Any] | None:
        """The latest earlier BENEFICIARY_ADD that added *target* as a payee.

        Only the same customer counts (§2,
        ``counterparty.mins_since_beneficiary_add``).
        """
        customer_id = _customer_id(event)
        latest: dict[str, Any] | None = None
        latest_stamp: datetime | None = None

        for candidate in self.history:
            if candidate.get("type") != "BENEFICIARY_ADD":
                continue
            if candidate.get("seq") == event.get("seq"):
                continue
            if _customer_id(candidate) != customer_id:
                continue
            beneficiary = candidate.get("beneficiary")
            if not isinstance(beneficiary, dict):
                continue
            if beneficiary.get("account_id") != target:
                continue
            stamp = event_ts(candidate)
            if stamp is None:
                continue
            if latest_stamp is None or stamp > latest_stamp:
                latest_stamp = stamp
                latest = candidate

        return latest


def _customer_id(event: dict[str, Any]) -> Any:
    customer = event.get("customer")
    if isinstance(customer, dict):
        return customer.get("id")
    return None


def _seq_of(event: dict[str, Any]) -> int:
    seq = event.get("seq")
    return seq if type(seq) is int else 0


class SessionStore:
    """A thread-safe-ish store of sessions keyed by session id."""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def get_or_create(self, session_id: str) -> Session:
        session = self._sessions.get(session_id)
        if session is None:
            session = Session(session_id=session_id)
            self._sessions[session_id] = session
        return session

    def lock_for(self, session_id: str) -> asyncio.Lock:
        """The per-session lock used by the gap coordinator."""
        lock = self._locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[session_id] = lock
        return lock

    def clear(self) -> None:
        self._sessions.clear()
        self._locks.clear()
