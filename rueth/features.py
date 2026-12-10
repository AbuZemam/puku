"""The §2 feature engine.

Computes the 49 feature values for an event, honouring the rules of Rule
Language §1.6:

  1. **History** - every valid, non-duplicate event already processed in
     this night, in ``seq`` order, whatever decision it got.
  2. **Grouping key (§1.6 #3)** - a past event counts only if it has the
     same value as the current event at the feature's key.  If the current
     event has no value there, the feature is *missing* (``None``), never
     ``0``.
  3. **Window (§1.6 #4)** - "in the W minutes before this event (both ends
     of the window included)" means ``ts`` lies in ``[t-W, t]``.  "Minutes
     since" are whole minutes, rounded down.
  4. **Latest-event rule** - ``f.last_memo``, ``f.last_out_memo``,
     ``f.last_reset_method`` and ``f.new_device`` inspect *only* the single
     latest matching earlier event.  If that event's field is missing or
     null the feature is ``None``; we never look further back.
  5. **Type-strict distinct counts** - the distinct-count features use
     ``(type(v), v)`` set keys so ``1`` and ``True`` are counted separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable

from .spec import (
    FEATURE_GROUPING_KEY,
    OUTGOING_PAYMENT_TYPES,
    UNKNOWN_FACT,
    event_get,
)
from .strict import distinct_key, is_number

# --------------------------------------------------------------------------
# Dhaka timezone (UTC+6, no DST)
# --------------------------------------------------------------------------

DHAKA = timezone(timedelta(hours=6), name="Dhaka")

#: Event types used by the §2 feature table.
TRANSFER_TYPES = frozenset({"TRANSFER"})
CASH_OUT_TYPES = frozenset({"MFS_CASHOUT"})
CARD_TYPES = frozenset({"CARD_TXN"})
BILL_TYPES = frozenset({"BILL_PAY"})
LOGIN_TYPES = frozenset({"LOGIN"})
DEVICE_CHANGE_TYPES = frozenset({"DEVICE_CHANGE"})
RESET_TYPES = frozenset({"PASSWORD_RESET"})
SIM_SWAP_TYPES = frozenset({"SIM_SWAP"})
BENEFICIARY_ADD_TYPES = frozenset({"BENEFICIARY_ADD"})

#: A "big" movement on a device is at least this much (§2, f.dev_big_60m).
BIG_AMOUNT = 10_000
#: A "small" card payment is at most this much (§2, f.small_card_10m).
SMALL_CARD_MAX = 100


# --------------------------------------------------------------------------
# Event helpers
# --------------------------------------------------------------------------


def event_type(event: dict[str, Any]) -> str:
    """The event's type, upper-cased."""
    value = event.get("type")
    return value.upper() if isinstance(value, str) else ""


def parse_ts(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp into an aware datetime.

    Naive timestamps are interpreted as Dhaka wall-clock time, because the
    spec's windows are all expressed in Dhaka clock terms.
    """
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=DHAKA)
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=DHAKA)
    return parsed


def event_ts(event: dict[str, Any]) -> datetime | None:
    """Parse the event's ``ts`` into an aware datetime."""
    return parse_ts(event.get("ts"))


def dhaka(dt: datetime) -> datetime:
    """Convert *dt* into Dhaka wall-clock time."""
    return dt.astimezone(DHAKA)


def amount_of(event: dict[str, Any]) -> int | float | None:
    """The event's amount, when it is a real number (never a bool)."""
    value = event.get("amount")
    if is_number(value):
        return value
    return None


def strict_same(a: Any, b: Any) -> bool:
    """Type-strict equality helper for id comparisons."""
    return type(a) is type(b) and a == b


def _counterparty_account(event: dict[str, Any]) -> Any:
    return event_get(event, "counterparty.account_id")


def _customer_id(event: dict[str, Any]) -> Any:
    return event_get(event, "customer.id")


# --------------------------------------------------------------------------
# The feature context
# --------------------------------------------------------------------------


@dataclass
class FeatureContext:
    """Everything the feature engine needs to compute a feature.

    * ``current``  - the event being evaluated.
    * ``history``  - every earlier *valid, non-duplicate* event of the
      session, in ``seq`` order.
    * ``session``  - the session object (for ``confirmed_fraud_payees``).
    """

    current: dict[str, Any]
    history: list[dict[str, Any]]
    session: Any = None

    # -- grouping keys --------------------------------------------------

    def grouping_key(self, key: str) -> Any:
        """Read a grouping key off the current event.

        Returns ``None`` when the key is absent or null.
        """
        if key == "account_id":
            return self.current.get("account_id")
        if key == "customer.id":
            return event_get(self.current, "customer.id")
        if key == "card_id":
            return self.current.get("card_id")
        if key == "device_id":
            return self.current.get("device_id")
        if key == "counterparty.account_id":
            return _counterparty_account(self.current)
        return None

    # -- history helpers ------------------------------------------------

    def earlier_events(self) -> list[dict[str, Any]]:
        """The earlier events, in ``seq`` order, excluding the current one.

        The current event is identified by its ``seq``: every event with the
        current event's ``seq`` *is* the current event (a night never has two
        events with the same seq).
        """
        current_seq = self.current.get("seq")
        earlier: list[dict[str, Any]] = []
        for event in self.history:
            if current_seq is not None and event.get("seq") == current_seq:
                continue
            earlier.append(event)
        return earlier

    def earlier_in_window(self, minutes: int, include_current: bool = False) -> list[dict[str, Any]]:
        """Earlier events whose ``ts`` lies within *minutes* of the current one.

        Both ends of the window are included: ``[t-W, t]``.  The current
        event itself is part of the result set only when *include_current* is
        True.
        """
        now = event_ts(self.current)
        if now is None:
            return []
        horizon = now - timedelta(minutes=minutes)
        result: list[dict[str, Any]] = []
        for event in self.earlier_events():
            stamp = event_ts(event)
            if stamp is None:
                continue
            if horizon <= stamp <= now:
                result.append(event)
        if include_current:
            result.append(self.current)
        return result

    # -- session lookups -------------------------------------------------

    def session_first_seen(self, target: Any) -> Any:
        """The Dhaka ``date`` on which *target* was first seen."""
        if self.session is None:
            return None
        first_seen = getattr(self.session, "counterparty_first_seen", None)
        if first_seen is None:
            return None
        return first_seen.get(target)


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------


def _sum_amounts(events: Iterable[dict[str, Any]]) -> int | float:
    """Sum the amounts of *events*, ignoring non-numeric ones."""
    total: int | float = 0
    for event in events:
        amount = amount_of(event)
        if amount is not None:
            total += amount
    return total


def _count(events: Iterable[dict[str, Any]]) -> int:
    return sum(1 for _ in events)


def _distinct_count(events: Iterable[dict[str, Any]], getter) -> int:
    """Count distinct values using type-strict ``(type, value)`` set keys."""
    seen: set[tuple[type, Any]] = set()
    for event in events:
        value = getter(event)
        if value is None:
            continue
        seen.add(distinct_key(value))
    return len(seen)


def _matches(event: dict[str, Any], types: frozenset[str]) -> bool:
    return event_type(event) in types


def _same_key(event: dict[str, Any], key: str, value: Any) -> bool:
    """Whether *event* has the same value at grouping *key* as *value*."""
    if key == "account_id":
        return strict_same(event.get("account_id"), value)
    if key == "customer.id":
        return strict_same(_customer_id(event), value)
    if key == "card_id":
        return strict_same(event.get("card_id"), value)
    if key == "device_id":
        return strict_same(event.get("device_id"), value)
    if key == "counterparty.account_id":
        return strict_same(_counterparty_account(event), value)
    return False


def _latest(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The latest event by ``ts`` (ties broken by ``seq``)."""
    if not events:
        return None
    return max(
        events,
        key=lambda e: (
            event_ts(e) or datetime.min.replace(tzinfo=DHAKA),
            e.get("seq") or 0,
        ),
    )


def _minutes_since(ctx: FeatureContext, latest: dict[str, Any] | None) -> int | None:
    """Whole minutes from *latest* to the current event, rounded down."""
    if latest is None:
        return None
    stamp = event_ts(latest)
    now = event_ts(ctx.current)
    if stamp is None or now is None:
        return None
    return int((now - stamp).total_seconds() // 60)


# --------------------------------------------------------------------------
# Feature families
# --------------------------------------------------------------------------


def _outgoing_events(ctx: FeatureContext, minutes: int, include_current: bool) -> list[dict[str, Any]]:
    """The four outgoing payment kinds of the same account in the window."""
    account = ctx.grouping_key("account_id")
    events = ctx.earlier_in_window(minutes, include_current)
    return [
        e
        for e in events
        if _matches(e, OUTGOING_PAYMENT_TYPES) and _same_key(e, "account_id", account)
    ]


def _outgoing_sum(ctx: FeatureContext, minutes: int, include_current: bool) -> int | float:
    return _sum_amounts(_outgoing_events(ctx, minutes, include_current))


def _outgoing_count(ctx: FeatureContext, minutes: int) -> int:
    return _count(_outgoing_events(ctx, minutes, False))


def _bills_20m(ctx: FeatureContext) -> int:
    """Bill payments of the same account in the 20 minutes before this event."""
    account = ctx.grouping_key("account_id")
    events = ctx.earlier_in_window(20, False)
    return _count(
        e
        for e in events
        if _matches(e, BILL_TYPES) and _same_key(e, "account_id", account)
    )


def _out_new_sum_90m(ctx: FeatureContext) -> int | float:
    """Sum of transfers to payees whose ``first_seen`` is missing or null."""
    account = ctx.grouping_key("account_id")
    events = ctx.earlier_in_window(90, False)
    matching = []
    for event in events:
        if not _matches(event, TRANSFER_TYPES):
            continue
        if not _same_key(event, "account_id", account):
            continue
        first_seen = event_get(event, "counterparty.first_seen")
        if first_seen is None:
            matching.append(event)
    return _sum_amounts(matching)


def _card_events(ctx: FeatureContext, minutes: int, include_current: bool) -> list[dict[str, Any]]:
    """Card payments of the same card in the window."""
    card = ctx.grouping_key("card_id")
    events = ctx.earlier_in_window(minutes, include_current)
    return [
        e
        for e in events
        if _matches(e, CARD_TYPES) and _same_key(e, "card_id", card)
    ]


def _card_count(ctx: FeatureContext, minutes: int) -> int:
    return _count(_card_events(ctx, minutes, False))


def _card_max(ctx: FeatureContext, minutes: int, include_current: bool) -> int | float | None:
    """Largest card amount in the window; missing when there is none."""
    amounts = [a for a in (amount_of(e) for e in _card_events(ctx, minutes, include_current)) if a is not None]
    if not amounts:
        return None
    return max(amounts)


def _small_card_10m(ctx: FeatureContext) -> int:
    """Card payments of at most 100 Taka on the same card in 10 minutes."""
    return _count(
        e
        for e in _card_events(ctx, 10, False)
        if amount_of(e) is not None and amount_of(e) <= SMALL_CARD_MAX
    )


def _cashout_events(ctx: FeatureContext, minutes: int, key: str) -> list[dict[str, Any]]:
    """MFS cash-outs of the same *key* in the window."""
    value = ctx.grouping_key(key)
    events = ctx.earlier_in_window(minutes, False)
    return [
        e
        for e in events
        if _matches(e, CASH_OUT_TYPES) and _same_key(e, key, value)
    ]


def _cash_count_60m(ctx: FeatureContext) -> int:
    """MFS cash-outs of the same *customer* in the 60 minutes before this event."""
    return _count(_cashout_events(ctx, 60, "customer.id"))


def _cashouts_10m(ctx: FeatureContext) -> int:
    """MFS cash-outs of the same *account* in the 10 minutes before this event."""
    return _count(_cashout_events(ctx, 10, "account_id"))


def _cash_max_45m(ctx: FeatureContext) -> int | float | None:
    """Largest MFS cash-out of the same account in 45 minutes; missing if none."""
    amounts = [a for a in (amount_of(e) for e in _cashout_events(ctx, 45, "account_id")) if a is not None]
    if not amounts:
        return None
    return max(amounts)


def _login_events(ctx: FeatureContext, minutes: int, key: str) -> list[dict[str, Any]]:
    """Logins of the same *key* in the window."""
    value = ctx.grouping_key(key)
    events = ctx.earlier_in_window(minutes, False)
    return [e for e in events if _matches(e, LOGIN_TYPES) and _same_key(e, key, value)]


def _failed_logins(ctx: FeatureContext, minutes: int, key: str) -> int:
    """Failed logins of the same *key* in the window."""
    return _count(
        e
        for e in _login_events(ctx, minutes, key)
        if e.get("success") is False
    )


def _devices_60m(ctx: FeatureContext) -> int:
    """Distinct devices used by the same customer across earlier logins."""
    events = ctx.earlier_in_window(60, False)
    customer = ctx.grouping_key("customer.id")
    return _distinct_count(
        (e for e in events if _matches(e, LOGIN_TYPES) and _same_key(e, "customer.id", customer)),
        lambda e: e.get("device_id"),
    )


def _dev_people_60m(ctx: FeatureContext) -> int:
    """Distinct customers seen on the same device across earlier logins/transfers."""
    events = ctx.earlier_in_window(60, False)
    device = ctx.grouping_key("device_id")
    return _distinct_count(
        (
            e
            for e in events
            if _matches(e, LOGIN_TYPES | TRANSFER_TYPES) and _same_key(e, "device_id", device)
        ),
        _customer_id,
    )


def _dev_fail_30m(ctx: FeatureContext) -> int:
    """Failed logins on the same device in the 30 minutes before this event."""
    events = ctx.earlier_in_window(30, False)
    device = ctx.grouping_key("device_id")
    return _count(
        e
        for e in events
        if _matches(e, LOGIN_TYPES)
        and _same_key(e, "device_id", device)
        and e.get("success") is False
    )


def _dev_big_60m(ctx: FeatureContext) -> int:
    """Transfers / cash-outs of at least 10000 on the same device in 60 minutes."""
    events = ctx.earlier_in_window(60, False)
    device = ctx.grouping_key("device_id")
    return _count(
        e
        for e in events
        if _matches(e, TRANSFER_TYPES | CASH_OUT_TYPES)
        and _same_key(e, "device_id", device)
        and amount_of(e) is not None
        and amount_of(e) >= BIG_AMOUNT
    )


def _customer_events(
    ctx: FeatureContext,
    types: frozenset[str],
    minutes: int | None = None,
) -> list[dict[str, Any]]:
    """Earlier events of the same customer."""
    customer = ctx.grouping_key("customer.id")
    events = ctx.earlier_events() if minutes is None else ctx.earlier_in_window(minutes, False)
    return [e for e in events if _matches(e, types) and _same_key(e, "customer.id", customer)]


def _cust_amt_60m(ctx: FeatureContext) -> int | float:
    """Sum of amounts over earlier transfers and logins of the same customer."""
    events = ctx.earlier_in_window(60, False)
    customer = ctx.grouping_key("customer.id")
    return _sum_amounts(
        e
        for e in events
        if _matches(e, TRANSFER_TYPES | LOGIN_TYPES) and _same_key(e, "customer.id", customer)
    )


def _tr_max_60m(ctx: FeatureContext) -> int | float | None:
    """Largest transfer of the same account in 60 minutes; missing if none."""
    account = ctx.grouping_key("account_id")
    events = ctx.earlier_in_window(60, False)
    amounts = [
        a
        for a in (
            amount_of(e)
            for e in events
            if _matches(e, TRANSFER_TYPES) and _same_key(e, "account_id", account)
        )
        if a is not None
    ]
    if not amounts:
        return None
    return max(amounts)


# -- "minutes since" family ------------------------------------------------


def _mins_since_login(ctx: FeatureContext) -> int | None:
    """Minutes since the latest *successful* login of the same customer."""
    latest = _latest([e for e in _customer_events(ctx, LOGIN_TYPES) if e.get("success") is True])
    return _minutes_since(ctx, latest)


def _mins_since_fail(ctx: FeatureContext) -> int | None:
    """Minutes since the latest *failed* login of the same customer."""
    latest = _latest([e for e in _customer_events(ctx, LOGIN_TYPES) if e.get("success") is False])
    return _minutes_since(ctx, latest)


def _mins_since_sim_swap(ctx: FeatureContext) -> int | None:
    """Minutes since the latest SIM swap of the same customer."""
    return _minutes_since(ctx, _latest(_customer_events(ctx, SIM_SWAP_TYPES)))


def _mins_since_reset(ctx: FeatureContext) -> int | None:
    """Minutes since the latest password reset of the same customer."""
    return _minutes_since(ctx, _latest(_customer_events(ctx, RESET_TYPES)))


def _mins_since_device_change(ctx: FeatureContext) -> int | None:
    """Minutes since the latest device change of the same customer."""
    return _minutes_since(ctx, _latest(_customer_events(ctx, DEVICE_CHANGE_TYPES)))


def _mins_since_out(ctx: FeatureContext) -> int | None:
    """Minutes since the latest outgoing payment of the same account."""
    account = ctx.grouping_key("account_id")
    events = ctx.earlier_events()
    matching = [
        e
        for e in events
        if _matches(e, OUTGOING_PAYMENT_TYPES) and _same_key(e, "account_id", account)
    ]
    return _minutes_since(ctx, _latest(matching))


# -- latest-event features -------------------------------------------------


def _last_memo(ctx: FeatureContext, types: frozenset[str]) -> str | None:
    """The memo of the single latest matching earlier event.

    Only the latest event is inspected.  If its ``memo`` is missing or null
    the result is ``None`` - we do not look further back.
    """
    account = ctx.grouping_key("account_id")
    events = ctx.earlier_events()
    matching = [
        e
        for e in events
        if _matches(e, types) and _same_key(e, "account_id", account)
    ]
    latest = _latest(matching)
    if latest is None:
        return None
    memo = latest.get("memo")
    return memo if isinstance(memo, str) else None


def _last_reset_method(ctx: FeatureContext) -> str | None:
    """The method of the latest earlier password reset of the same customer."""
    latest = _latest(_customer_events(ctx, RESET_TYPES))
    if latest is None:
        return None
    method = latest.get("method")
    return method if isinstance(method, str) else None


def _new_device(ctx: FeatureContext) -> str | None:
    """The ``new_device_id`` of the latest earlier device change.

    Missing when there is no device change, or when that event has no
    ``new_device_id``.
    """
    latest = _latest(_customer_events(ctx, DEVICE_CHANGE_TYPES))
    if latest is None:
        return None
    new_device = latest.get("new_device_id")
    return new_device if isinstance(new_device, str) else None


# -- distinct people / senders ---------------------------------------------


def _agents_90m(ctx: FeatureContext) -> int:
    """Distinct agents across earlier MFS cash-outs of the same account."""
    account = ctx.grouping_key("account_id")
    events = ctx.earlier_in_window(90, True)
    return _distinct_count(
        (
            e
            for e in events
            if _matches(e, CASH_OUT_TYPES) and _same_key(e, "account_id", account)
        ),
        lambda e: e.get("agent_id"),
    )


def _payer_events(ctx: FeatureContext, minutes: int) -> list[dict[str, Any]]:
    """Earlier transfers to the same payee account."""
    target = ctx.grouping_key("counterparty.account_id")
    events = ctx.earlier_in_window(minutes, False)
    return [
        e
        for e in events
        if _matches(e, TRANSFER_TYPES) and _same_key(e, "counterparty.account_id", target)
    ]


def _payers_60m(ctx: FeatureContext) -> int:
    """Distinct senders to the same payee account in 60 minutes.

    The current event does *not* count.
    """
    return _distinct_count(_payer_events(ctx, 60), lambda e: e.get("account_id"))


def _senders_to_cp(ctx: FeatureContext, minutes: int, include_current: bool) -> int:
    """Distinct senders to the same payee account in the window."""
    target = ctx.grouping_key("counterparty.account_id")
    events = ctx.earlier_in_window(minutes, include_current)
    return _distinct_count(
        (
            e
            for e in events
            if _matches(e, TRANSFER_TYPES) and _same_key(e, "counterparty.account_id", target)
        ),
        lambda e: e.get("account_id"),
    )


# --------------------------------------------------------------------------
# The registry
# --------------------------------------------------------------------------

#: feature name -> callable(ctx) -> value
FEATURE_IMPLS: dict[str, Callable[[FeatureContext], Any]] = {
    # --- outgoing sums ----------------------------------------------------
    "f.out_sum_15m": lambda ctx: _outgoing_sum(ctx, 15, False),
    "f.out_sum_30m": lambda ctx: _outgoing_sum(ctx, 30, False),
    "f.out_sum_60m": lambda ctx: _outgoing_sum(ctx, 60, False),
    "f.out_sum_90m": lambda ctx: _outgoing_sum(ctx, 90, False),
    "f.out_sum_30m_inc": lambda ctx: _outgoing_sum(ctx, 30, True),
    # --- outgoing counts --------------------------------------------------
    "f.out_count_10m": lambda ctx: _outgoing_count(ctx, 10),
    "f.out_count_15m": lambda ctx: _outgoing_count(ctx, 15),
    "f.out_count_20m": lambda ctx: _outgoing_count(ctx, 20),
    "f.out_count_25m": lambda ctx: _outgoing_count(ctx, 25),
    "f.out_count_30m": lambda ctx: _outgoing_count(ctx, 30),
    "f.out_cnt_60m": lambda ctx: _outgoing_count(ctx, 60),
    # --- bills ------------------------------------------------------------
    "f.bills_20m": lambda ctx: _bills_20m(ctx),
    # --- card -------------------------------------------------------------
    "f.card_30m": lambda ctx: _card_count(ctx, 30),
    "f.card_cnt_5m": lambda ctx: _card_count(ctx, 5),
    "f.card_count_10m": lambda ctx: _card_count(ctx, 10),
    "f.card_txn_15m": lambda ctx: _card_count(ctx, 15),
    "f.card_max_30m": lambda ctx: _card_max(ctx, 30, False),
    "f.card_max_120m": lambda ctx: _card_max(ctx, 120, True),
    "f.small_card_10m": lambda ctx: _small_card_10m(ctx),
    # --- MFS cash-out -----------------------------------------------------
    "f.cash_count_60m": lambda ctx: _cash_count_60m(ctx),
    "f.cashouts_10m": lambda ctx: _cashouts_10m(ctx),
    "f.cash_max_45m": lambda ctx: _cash_max_45m(ctx),
    # --- device -----------------------------------------------------------
    "f.devices_60m": lambda ctx: _devices_60m(ctx),
    "f.dev_people_60m": lambda ctx: _dev_people_60m(ctx),
    "f.dev_fail_30m": lambda ctx: _dev_fail_30m(ctx),
    "f.dev_big_60m": lambda ctx: _dev_big_60m(ctx),
    "f.new_device": lambda ctx: _new_device(ctx),
    # --- logins -----------------------------------------------------------
    "f.failed_25m": lambda ctx: _failed_logins(ctx, 25, "customer.id"),
    "f.failed_logins_20m": lambda ctx: _failed_logins(ctx, 20, "customer.id"),
    "f.failed_logins_30m": lambda ctx: _failed_logins(ctx, 30, "customer.id"),
    "f.failed_logins_45m": lambda ctx: _failed_logins(ctx, 45, "customer.id"),
    "f.failed_logins_60m": lambda ctx: _failed_logins(ctx, 60, "customer.id"),
    "f.mins_since_login": lambda ctx: _mins_since_login(ctx),
    "f.mins_since_fail": lambda ctx: _mins_since_fail(ctx),
    # --- "minutes since" family -------------------------------------------
    "f.mins_since_device_change": lambda ctx: _mins_since_device_change(ctx),
    "f.mins_since_out": lambda ctx: _mins_since_out(ctx),
    "f.mins_since_reset": lambda ctx: _mins_since_reset(ctx),
    "f.mins_since_sim_swap": lambda ctx: _mins_since_sim_swap(ctx),
    # --- latest-event features --------------------------------------------
    "f.last_memo": lambda ctx: _last_memo(ctx, TRANSFER_TYPES),
    "f.last_out_memo": lambda ctx: _last_memo(ctx, TRANSFER_TYPES | CASH_OUT_TYPES),
    "f.last_reset_method": lambda ctx: _last_reset_method(ctx),
    # --- people / senders --------------------------------------------------
    "f.agents_90m": lambda ctx: _agents_90m(ctx),
    "f.payers_60m": lambda ctx: _payers_60m(ctx),
    "f.senders_15m": lambda ctx: _senders_to_cp(ctx, 15, True),
    "f.cp_senders_30m": lambda ctx: _senders_to_cp(ctx, 30, True),
    "f.senders_to_cp_60m": lambda ctx: _senders_to_cp(ctx, 60, True),
    # --- customer aggregate ------------------------------------------------
    "f.cust_amt_60m": lambda ctx: _cust_amt_60m(ctx),
    # --- transfer maximum --------------------------------------------------
    "f.tr_max_60m": lambda ctx: _tr_max_60m(ctx),
    # --- transfers to new payees -------------------------------------------
    "f.out_new_sum_90m": lambda ctx: _out_new_sum_90m(ctx),
}


def compute_feature(name: str, ctx: FeatureContext) -> Any:
    """Compute a single feature value.

    Returns ``None`` when:

      * the feature's grouping key is absent from the current event
        (§1.6 #3), or
      * the feature has no value to report (for example no matching
        earlier event exists).
    """
    impl = FEATURE_IMPLS.get(name)
    if impl is None:
        return None

    key = FEATURE_GROUPING_KEY.get(name)
    if key is not None and ctx.grouping_key(key) is None:
        # The current event has no value at the grouping key, so the
        # feature has no value either - NOT zero.
        return None

    return impl(ctx)


def compute_features(names: Iterable[str], ctx: FeatureContext) -> dict[str, Any]:
    """Compute every named feature, in the order given."""
    result: dict[str, Any] = {}
    for name in names:
        if name == UNKNOWN_FACT:
            continue
        result[name] = compute_feature(name, ctx)
    return result
