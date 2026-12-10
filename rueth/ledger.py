"""The ledger: balances, holds and analyst verdicts.

Implements Problem Statement §10.1 - §10.5:

  * **Money in** - ``SALARY_CREDIT`` and ``REMITTANCE_IN`` are always
    credited, even into a frozen account.
  * **Money out** - ``APPROVE`` debits the amount, ``HOLD`` *reserves* it
    (which lowers the available balance until an analyst decides) and
    ``DECLINE`` changes nothing.
  * **INTERNAL transfers** - an approved INTERNAL transfer credits the
    receiving A- account immediately.  A held one credits it only if an
    analyst later says ``LEGIT`` (§10.1, §10.4).
  * **Analyst verdicts** - ``FRAUD`` returns the reserved amount to the
    sender; ``LEGIT`` turns the reservation into a final debit and, for an
    INTERNAL transfer, credits the receiving account.  A ``FRAUD`` verdict on
    a ``TRANSFER`` also marks its payee as a confirmed fraudster, whatever
    the original decision was (§10.4).
  * **Hold capacity** - the hour bucket is the Dhaka clock hour of the
    *held event's* ``ts``.  Capacity never comes back during that hour,
    not even when an analyst resolves the hold (§10.3).

There is no ``INTERNAL`` account: ``INTERNAL`` is a *rail*, not an account
(§7.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from .features import DHAKA, dhaka, event_ts, parse_ts
from .spec import DECISION_APPROVE, DECISION_DECLINE, DECISION_HOLD

#: Default per-hour hold capacity when the session config does not say.
HOLD_CAPACITY_PER_HOUR = 3


@dataclass
class Hold:
    """A single reserved transaction."""

    event_id: str
    seq: int
    account_id: Any
    amount: int | float
    ts: datetime
    hour_bucket: tuple[int, int, int, int]
    counterparty_account_id: Any = None
    is_internal: bool = False
    resolved: bool = False
    verdict: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "seq": self.seq,
            "account_id": self.account_id,
            "amount": self.amount,
            "ts": self.ts.isoformat(),
            "hour_bucket": list(self.hour_bucket),
            "counterparty_account_id": self.counterparty_account_id,
            "is_internal": self.is_internal,
            "resolved": self.resolved,
            "verdict": self.verdict,
        }


def hour_bucket(ts: datetime) -> tuple[int, int, int, int]:
    """The Dhaka clock-hour bucket of *ts*."""
    local = dhaka(ts)
    return (local.year, local.month, local.day, local.hour)


class Ledger:
    """Balances, holds and hold capacity for one session."""

    def __init__(self, hold_capacity_limit: int = HOLD_CAPACITY_PER_HOUR) -> None:
        self.balances: dict[Any, int | float] = {}
        self.holds: dict[str, Hold] = {}
        self.hold_capacity: dict[tuple[int, int, int, int], int] = {}
        self.hold_capacity_limit = hold_capacity_limit

    # -- balances ---------------------------------------------------------

    def balance_of(self, account_id: Any) -> int | float:
        """The available balance of *account_id* (0 when unknown)."""
        return self.balances.get(account_id, 0)

    def credit(self, account_id: Any, amount: int | float) -> int | float:
        """Add *amount* to *account_id*'s balance."""
        self.balances[account_id] = self.balance_of(account_id) + amount
        return self.balances[account_id]

    def debit(self, account_id: Any, amount: int | float) -> int | float:
        """Subtract *amount* from *account_id*'s balance."""
        self.balances[account_id] = self.balance_of(account_id) - amount
        return self.balances[account_id]

    def set_balance(self, account_id: Any, amount: int | float) -> None:
        """Set *account_id*'s balance outright (opening balances)."""
        self.balances[account_id] = amount

    # -- holds ------------------------------------------------------------

    def capacity_used(self, bucket: tuple[int, int, int, int]) -> int:
        return self.hold_capacity.get(bucket, 0)

    def capacity_remaining(self, bucket: tuple[int, int, int, int]) -> int:
        return max(0, self.hold_capacity_limit - self.capacity_used(bucket))

    def capacity_bucket_for(self, event: dict[str, Any]) -> tuple[int, int, int, int]:
        """The Dhaka clock-hour bucket of *event*'s own ``ts`` (§10.3).

        "the hour, by the Dhaka clock, in which the held events happened" -
        the event's timestamp, never the wall clock.
        """
        ts = event_ts(event) or datetime.now(tz=DHAKA)
        return hour_bucket(ts)

    def can_hold(self, bucket: tuple[int, int, int, int]) -> bool:
        return self.capacity_remaining(bucket) > 0

    def consume_capacity(self, bucket: tuple[int, int, int, int]) -> None:
        """Consume one unit of hold capacity in *bucket*.

        Capacity never comes back during that hour - not even when an
        analyst later resolves the hold (§10.3).
        """
        self.hold_capacity[bucket] = self.capacity_used(bucket) + 1

    def create_hold(
        self,
        event: dict[str, Any],
        amount: int | float,
        counterparty_account_id: Any = None,
        is_internal: bool = False,
    ) -> Hold:
        """Reserve *amount* for *event* and consume capacity for its bucket.

        Reserving means debiting the sender straight away: §10.1 says the
        available balance is "what is left after every approved debit, every
        reserved hold and every credit so far", so a reserved hold lowers
        the available balance until an analyst decides.
        """
        ts = event_ts(event) or datetime.now(tz=DHAKA)
        bucket = hour_bucket(ts)
        hold = Hold(
            event_id=str(event.get("seq")),
            seq=int(event.get("seq") or 0),
            account_id=event.get("account_id"),
            amount=amount,
            ts=ts,
            hour_bucket=bucket,
            counterparty_account_id=counterparty_account_id,
            is_internal=is_internal,
        )
        self.holds[hold.event_id] = hold
        self.debit(hold.account_id, amount)
        self.consume_capacity(bucket)
        return hold

    def get_hold(self, event_id: str) -> Hold | None:
        return self.holds.get(event_id)

    def resolve_hold(self, event_id: str, verdict: str) -> Hold | None:
        """Mark the hold *event_id* resolved with *verdict*.

        The money effect is applied by the caller, because a ``LEGIT`` verdict
        on an INTERNAL transfer credits the receiving account while a
        ``FRAUD`` verdict refunds the sender.
        """
        hold = self.holds.get(event_id)
        if hold is None:
            return None
        hold.resolved = True
        hold.verdict = verdict
        return hold


@dataclass
class TransferOutcome:
    """What the ledger did with one money event."""

    decision: str
    reason_codes: list[str]
    balance_after: int | float
    explanation: str
    hold_capacity_exceeded: bool = False
    hold_id: str | None = None
    credited: bool = False
    debited: bool = False


def _format_facts(facts: dict[str, Any] | None) -> str:
    """Render the fact values for the explanation string.

    The format follows the Night 0 reference answer:
    ``facts: f.mins_since_sim_swap=15, counterparty.is_new=true, ...``
    """
    if not facts:
        return ""
    parts = []
    for name, value in facts.items():
        if isinstance(value, bool):
            rendered = "true" if value else "false"
        elif value is None:
            rendered = "null"
        else:
            rendered = str(value)
        parts.append(f"{name}={rendered}")
    return ", ".join(parts)


def _explain(
    decision: str,
    matched_rules: list[str],
    reason_codes: list[str],
    facts: dict[str, Any] | None,
    detail: str,
) -> str:
    """Build the explanation string for a money event.

    The shape follows the Night 0 reference answer:
    ``HOLD by R-ATO-03 (ACCOUNT_TAKEOVER); facts: a=1, b=2.``
    """
    head = decision
    if matched_rules:
        head += f" by {matched_rules[0]}"
    if reason_codes:
        head += f" ({', '.join(reason_codes)})"
    rendered = _format_facts(facts)
    if rendered:
        head += f"; facts: {rendered}"
    if detail:
        head += f". {detail}"
    else:
        head += "."
    return head


def apply_transfer(
    ledger: Ledger,
    event: dict[str, Any],
    amount: int | float,
    decision: str,
    reason_codes: list[str],
    receiver_account_id: Any = None,
    is_internal: bool = False,
    facts: dict[str, Any] | None = None,
    matched_rules: list[str] | None = None,
) -> TransferOutcome:
    """Move money for *event* according to *decision*.

    * ``APPROVE`` - the sender is debited and the receiver credited
      immediately.  For a non-INTERNAL transfer the receiver is the payee's
      account when it is one of the night's own A- accounts, and otherwise
      the money leaves the bank (nothing is credited anywhere).
    * ``HOLD``   - the amount is *reserved* (debited from the sender, not
      credited to anybody yet) and hold capacity is consumed.  When the
      capacity is exhausted the hold degrades to an ``APPROVE``.
    * ``DECLINE`` - nothing moves.
    """
    sender = event.get("account_id")
    receiver = receiver_account_id
    explanation: str
    capacity_exceeded = False
    hold_id: str | None = None
    rules = list(matched_rules or [])

    if decision == DECISION_HOLD:
        ts = event_ts(event) or datetime.now(tz=DHAKA)
        bucket = hour_bucket(ts)
        if ledger.can_hold(bucket):
            hold = ledger.create_hold(event, amount, receiver, is_internal)
            hold_id = hold.event_id
            detail = ""
            return TransferOutcome(
                decision=DECISION_HOLD,
                reason_codes=list(reason_codes),
                balance_after=ledger.balance_of(sender),
                explanation=_explain(DECISION_HOLD, rules, reason_codes, facts, detail),
                hold_id=hold_id,
                debited=True,
            )

        # Capacity exceeded (§10.2 step 5): the HOLD becomes an APPROVE.
        capacity_exceeded = True
        decision = DECISION_APPROVE

    if decision == DECISION_APPROVE:
        ledger.debit(sender, amount)
        if receiver is not None:
            ledger.credit(receiver, amount)
        if capacity_exceeded:
            detail = (
                f"The hold capacity for the hour was already used up, so the hold became an approval "
                f"and the amount of {amount} settled immediately."
            )
        elif receiver is not None:
            detail = (
                f"The amount of {amount} was sent to {receiver} and the account now holds "
                f"{ledger.balance_of(sender)}."
            )
        else:
            detail = (
                f"The amount of {amount} left the account, which now holds {ledger.balance_of(sender)}."
            )
        return TransferOutcome(
            decision=DECISION_APPROVE,
            reason_codes=list(reason_codes),
            balance_after=ledger.balance_of(sender),
            explanation=_explain(DECISION_APPROVE, rules, reason_codes, facts, detail),
            hold_capacity_exceeded=capacity_exceeded,
            credited=receiver is not None,
            debited=True,
        )

    # DECLINE - nothing moves.
    detail = f"Nothing was moved; the account still holds {ledger.balance_of(sender)}."
    return TransferOutcome(
        decision=DECISION_DECLINE,
        reason_codes=list(reason_codes),
        balance_after=ledger.balance_of(sender),
        explanation=_explain(DECISION_DECLINE, rules, reason_codes, facts, detail),
    )


def release_hold(ledger: Ledger, hold: Hold) -> None:
    """Refund a reserved hold to its sender (a ``FRAUD`` verdict, §10.4)."""
    ledger.credit(hold.account_id, hold.amount)


def capture_hold(ledger: Ledger, hold: Hold) -> None:
    """Finalise a reserved hold as a debit (a ``LEGIT`` verdict, §10.4).

    For an INTERNAL transfer the receiving account is credited now; the
    reservation has already debited the sender.
    """
    if hold.is_internal and hold.counterparty_account_id is not None:
        ledger.credit(hold.counterparty_account_id, hold.amount)


def first_seen_date(session: Any, target: Any) -> date | None:
    """The Dhaka date on which *target* was first seen in *session*."""
    first_seen = getattr(session, "counterparty_first_seen", None)
    if first_seen is None:
        return None
    value = first_seen.get(target)
    if value is None:
        return None
    if isinstance(value, datetime):
        return dhaka(value).date()
    if isinstance(value, date):
        return value
    parsed = parse_ts(value)
    if parsed is None:
        return None
    return dhaka(parsed).date()
