"""Stage 4 of the compiler: the strict leaf parser and §2 disambiguation.

The leaf parser extracts the *operator* and *typed value* first, and only
then works out which fact the clause refers to.  That ordering matters:
``"the number 7000"`` must not be mistaken for a feature window, and
``"failed logins in the 15 minutes"`` must not be snapped onto the 20
minute feature.

Rule Language §1.7 fixes the conventions the desk follows, and this module
implements them exactly:

  * **Numbers** - "In digits, exactly as in the rule: 50000, 60, -5.  Never
    spelled out, rounded, abbreviated (50k, "an hour") or with
    separators."  So a numeric comparison value is always matched as a
    digit run, never as a greedy "rest of the clause".
  * **Boundaries** - ``gte``: "X or more", "at least X".  ``lte``: "X or
    less", "no more than X".  ``gt``: "more than X".  ``lt``: "less than X".
  * **Types** - "the number 1", 'the string "7000"'.
  * **Published enum values** - rails, segments, age bands, entry modes and
    verdicts may be said in plain words that fit exactly one value.

Disambiguation follows four axes:

  1. **metric** - what is being counted or summed,
  2. **event types** - which event kinds participate,
  3. **grouping key** - account / customer / card / device / payee account,
  4. **window and inclusivity** - exact minutes, and whether the current
     event is included.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .compiler_outcome import QuoteMasker
from .spec import (
    BUILTIN_FACT_SET,
    EVENT_FIELD_SET,
    FEATURE_SET,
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
    UNKNOWN_FACT,
)

# --------------------------------------------------------------------------
# Leaf node
# --------------------------------------------------------------------------


@dataclass
class Leaf:
    """A compiled comparison of one fact against one typed value."""

    fact: str
    op: str
    value: Any = None

    def to_ast(self) -> dict[str, Any]:
        return {"fact": self.fact, "op": self.op, "value": self.value}


# --------------------------------------------------------------------------
# Operator phrase table
#
# Order matters: longer / more specific phrases are tried first so that
# "is not equal to" is never consumed by "is".
# --------------------------------------------------------------------------

_OP_PHRASES: tuple[tuple[str, str], ...] = (
    ("is missing or null", OP_IS_MISSING),
    ("is missing", OP_IS_MISSING),
    ("are missing or null", OP_IS_MISSING),
    ("is null", OP_IS_MISSING),
    ("is not equal to", OP_NEQ),
    ("is something other than", OP_NEQ),
    ("is not the same as", OP_NEQ),
    ("differs from", OP_NEQ),
    ("is equal to", OP_EQ),
    ("is the same as", OP_EQ),
    ("equals", OP_EQ),
    ("is one of", OP_IN),
    ("is none of", OP_NOT_IN),
    ("is not one of", OP_NOT_IN),
)

#: Boundary phrases where the number comes *before* the phrase.
#: §1.7: gte: "X or more", "at least X".  lte: "X or less", "no more
#: than X".
_PREFIX_BOUNDARIES: tuple[tuple[str, str], ...] = (
    ("or more", OP_GTE),
    ("or less", OP_LTE),
    ("or fewer", OP_LTE),
)

#: Boundary phrases where the number comes *after* the phrase.
#: §1.7: gt: "more than X".  lt: "less than X".
_SUFFIX_BOUNDARIES: tuple[tuple[str, str], ...] = (
    ("more than", OP_GT),
    ("greater than", OP_GT),
    ("less than", OP_LT),
    ("smaller than", OP_LT),
)

#: "at least X" / "no more than X" - number after the phrase.
_AT_LEAST: tuple[tuple[str, str], ...] = (
    ("at least", OP_GTE),
    ("no less than", OP_GTE),
)
_NO_MORE_THAN: tuple[tuple[str, str], ...] = (
    ("no more than", OP_LTE),
    ("at most", OP_LTE),
)

#: A digit run, optionally signed - §1.7 "Numbers".
_NUMBER_RE = r"-?\d+"

#: The placeholder shape the quote masker uses.
_PLACEHOLDER_RE = re.compile(r"__Q\d+__")


def _number_pattern() -> re.Pattern[str]:
    return re.compile(_NUMBER_RE)


# --------------------------------------------------------------------------
# Feature specifications
#
# One entry per §2 keyword, describing the four disambiguation axes.
# ``metric`` is the family, ``types`` the event kinds, ``key`` the grouping
# key, ``window`` the minutes and ``incl`` whether the current event counts.
# --------------------------------------------------------------------------

_FEATURE_SPECS: dict[str, dict[str, Any]] = {
    # --- outgoing sums ----------------------------------------------------
    "f.out_sum_15m": {"metric": "outgoing_sum", "types": "outgoing", "key": "account_id", "window": 15, "incl": False},
    "f.out_sum_30m": {"metric": "outgoing_sum", "types": "outgoing", "key": "account_id", "window": 30, "incl": False},
    "f.out_sum_60m": {"metric": "outgoing_sum", "types": "outgoing", "key": "account_id", "window": 60, "incl": False},
    "f.out_sum_90m": {"metric": "outgoing_sum", "types": "outgoing", "key": "account_id", "window": 90, "incl": False},
    "f.out_sum_30m_inc": {"metric": "outgoing_sum", "types": "outgoing", "key": "account_id", "window": 30, "incl": True},
    # --- outgoing counts --------------------------------------------------
    "f.out_count_10m": {"metric": "outgoing_count", "types": "outgoing", "key": "account_id", "window": 10, "incl": False},
    "f.out_count_15m": {"metric": "outgoing_count", "types": "outgoing", "key": "account_id", "window": 15, "incl": False},
    "f.out_count_20m": {"metric": "outgoing_count", "types": "outgoing", "key": "account_id", "window": 20, "incl": False},
    "f.out_count_25m": {"metric": "outgoing_count", "types": "outgoing", "key": "account_id", "window": 25, "incl": False},
    "f.out_count_30m": {"metric": "outgoing_count", "types": "outgoing", "key": "account_id", "window": 30, "incl": False},
    "f.out_cnt_60m": {"metric": "outgoing_count", "types": "outgoing", "key": "account_id", "window": 60, "incl": False},
    # --- bills ------------------------------------------------------------
    "f.bills_20m": {"metric": "bill_count", "types": "bill", "key": "account_id", "window": 20, "incl": False},
    # --- card -------------------------------------------------------------
    "f.card_30m": {"metric": "card_count", "types": "card", "key": "card_id", "window": 30, "incl": False},
    "f.card_cnt_5m": {"metric": "card_count", "types": "card", "key": "card_id", "window": 5, "incl": False},
    "f.card_count_10m": {"metric": "card_count", "types": "card", "key": "card_id", "window": 10, "incl": False},
    "f.card_txn_15m": {"metric": "card_count", "types": "card", "key": "card_id", "window": 15, "incl": False},
    "f.card_max_30m": {"metric": "card_max", "types": "card", "key": "card_id", "window": 30, "incl": False},
    "f.card_max_120m": {"metric": "card_max", "types": "card", "key": "card_id", "window": 120, "incl": True},
    "f.small_card_10m": {"metric": "small_card_count", "types": "card", "key": "card_id", "window": 10, "incl": False},
    # --- MFS cash-out -----------------------------------------------------
    "f.cash_count_60m": {"metric": "cashout_count", "types": "cashout", "key": "customer.id", "window": 60, "incl": False},
    "f.cashouts_10m": {"metric": "cashout_count", "types": "cashout", "key": "account_id", "window": 10, "incl": False},
    "f.cash_max_45m": {"metric": "cash_max", "types": "cashout", "key": "account_id", "window": 45, "incl": False},
    # --- device -----------------------------------------------------------
    "f.devices_60m": {"metric": "distinct_devices", "types": "login", "key": "customer.id", "window": 60, "incl": False},
    "f.dev_people_60m": {"metric": "distinct_people", "types": "login_or_transfer", "key": "device_id", "window": 60, "incl": False},
    "f.dev_fail_30m": {"metric": "failed_count", "types": "failed_login", "key": "device_id", "window": 30, "incl": False},
    "f.dev_big_60m": {"metric": "big_amount_count", "types": "transfer_or_cashout", "key": "device_id", "window": 60, "incl": False},
    "f.new_device": {"metric": "new_device", "types": "device_change", "key": "customer.id", "window": None, "incl": False},
    # --- logins -----------------------------------------------------------
    "f.failed_25m": {"metric": "failed_count", "types": "failed_login", "key": "customer.id", "window": 25, "incl": False},
    "f.failed_logins_20m": {"metric": "failed_count", "types": "failed_login", "key": "customer.id", "window": 20, "incl": False},
    "f.failed_logins_30m": {"metric": "failed_count", "types": "failed_login", "key": "customer.id", "window": 30, "incl": False},
    "f.failed_logins_45m": {"metric": "failed_count", "types": "failed_login", "key": "customer.id", "window": 45, "incl": False},
    "f.failed_logins_60m": {"metric": "failed_count", "types": "failed_login", "key": "customer.id", "window": 60, "incl": False},
    "f.mins_since_login": {"metric": "mins_since_login", "types": "login", "key": "customer.id", "window": None, "incl": False},
    "f.mins_since_fail": {"metric": "mins_since_fail", "types": "failed_login", "key": "customer.id", "window": None, "incl": False},
    # --- "minutes since" family -------------------------------------------
    "f.mins_since_device_change": {"metric": "mins_since_device_change", "types": "device_change", "key": "customer.id", "window": None, "incl": False},
    "f.mins_since_out": {"metric": "mins_since_out", "types": "outgoing", "key": "account_id", "window": None, "incl": False},
    "f.mins_since_reset": {"metric": "mins_since_reset", "types": "reset", "key": "customer.id", "window": None, "incl": False},
    "f.mins_since_sim_swap": {"metric": "mins_since_sim_swap", "types": "sim_swap", "key": "customer.id", "window": None, "incl": False},
    # --- latest-event features --------------------------------------------
    "f.last_memo": {"metric": "last_memo", "types": "transfer", "key": "account_id", "window": None, "incl": False},
    "f.last_out_memo": {"metric": "last_out_memo", "types": "outgoing", "key": "account_id", "window": None, "incl": False},
    "f.last_reset_method": {"metric": "last_reset_method", "types": "reset", "key": "customer.id", "window": None, "incl": False},
    # --- people / senders --------------------------------------------------
    "f.agents_90m": {"metric": "distinct_agents", "types": "agent", "key": "account_id", "window": 90, "incl": True},
    "f.payers_60m": {"metric": "distinct_senders", "types": "sender", "key": "counterparty.account_id", "window": 60, "incl": False},
    "f.senders_15m": {"metric": "distinct_senders", "types": "sender", "key": "counterparty.account_id", "window": 15, "incl": True},
    "f.cp_senders_30m": {"metric": "distinct_senders", "types": "sender", "key": "counterparty.account_id", "window": 30, "incl": True},
    "f.senders_to_cp_60m": {"metric": "distinct_senders", "types": "sender", "key": "counterparty.account_id", "window": 60, "incl": True},
    # --- customer aggregate ------------------------------------------------
    "f.cust_amt_60m": {"metric": "customer_amount", "types": "transfer_or_login", "key": "customer.id", "window": 60, "incl": False},
    # --- transfer maximum --------------------------------------------------
    "f.tr_max_60m": {"metric": "tr_max", "types": "transfer", "key": "account_id", "window": 60, "incl": False},
    # --- transfers to new payees -------------------------------------------
    "f.out_new_sum_90m": {"metric": "outgoing_new_sum", "types": "transfer", "key": "account_id", "window": 90, "incl": False},
}

#: Windows that are legal for each metric family.  A clause naming a window
#: outside its family must NOT be snapped to a neighbour (§1.6 #5).
_LEGAL_WINDOWS: dict[str, frozenset[int]] = {
    "outgoing_sum": frozenset({15, 30, 60, 90}),
    "outgoing_new_sum": frozenset({90}),
    "outgoing_count": frozenset({10, 15, 20, 25, 30, 60}),
    "bill_count": frozenset({20}),
    "card_count": frozenset({5, 10, 15, 30}),
    "card_max": frozenset({30, 120}),
    "small_card_count": frozenset({10}),
    "cashout_count": frozenset({10, 60}),
    "cash_max": frozenset({45}),
    "distinct_devices": frozenset({60}),
    "distinct_people": frozenset({60}),
    "failed_count": frozenset({20, 25, 30, 45, 60}),
    "big_amount_count": frozenset({60}),
    "distinct_agents": frozenset({90}),
    "distinct_senders": frozenset({15, 30, 60}),
    "customer_amount": frozenset({60}),
    "tr_max": frozenset({60}),
}

# --------------------------------------------------------------------------
# Metric synonyms
#
# Each entry is (phrase, metric).  The FIRST synonym found at the EARLIEST
# position in the clause wins, and longer synonyms are preferred at the
# same position.  §1.7 says outgoing payments are always named with their
# four kinds, so "outgoing payment" unambiguously means the f.out_* family.
# --------------------------------------------------------------------------

_METRIC_SYNONYMS: tuple[tuple[str, str], ...] = (
    # --- failed logins ----------------------------------------------------
    ("failed to log in", "failed_count"),
    ("failed login", "failed_count"),
    ("failed logins", "failed_count"),
    ("failed attempt", "failed_count"),
    ("failed attempts", "failed_count"),
    ("failed sign-in", "failed_count"),
    ("failed sign in", "failed_count"),
    ("login failure", "failed_count"),
    ("unsuccessful login", "failed_count"),
    ("unsuccessful logins", "failed_count"),
    # --- SIM swap / device change / reset ---------------------------------
    ("sim swap", "mins_since_sim_swap"),
    ("sim was swapped", "mins_since_sim_swap"),
    ("sim card was replaced", "mins_since_sim_swap"),
    ("sim card swapped", "mins_since_sim_swap"),
    ("sim was replaced", "mins_since_sim_swap"),
    ("their sim", "mins_since_sim_swap"),
    # --- "minutes since" of a login ------------------------------------------
    ("minutes since the last successful login", "mins_since_login"),
    ("minutes since the latest successful login", "mins_since_login"),
    ("minutes since their last successful login", "mins_since_login"),
    ("minutes since the last login", "mins_since_login"),
    ("minutes since the last failed login", "mins_since_fail"),
    ("minutes since the latest failed login", "mins_since_fail"),
    ("minutes since their last failed login", "mins_since_fail"),
    ("device change", "mins_since_device_change"),
    ("device was changed", "mins_since_device_change"),
    ("changed the device", "mins_since_device_change"),
    ("moved to a new device", "mins_since_device_change"),
    ("password reset", "mins_since_reset"),
    ("reset the password", "mins_since_reset"),
    ("password was reset", "mins_since_reset"),
    ("last outgoing payment", "mins_since_out"),
    ("minutes since the last outgoing payment", "mins_since_out"),
    ("last outgoing transfer", "mins_since_out"),
    # --- latest event features --------------------------------------------
    ("last memo", "last_memo"),
    ("memo of the last", "last_memo"),
    ("memo on the last", "last_memo"),
    ("memo of the most recent", "last_memo"),
    ("latest memo", "last_memo"),
    ("last outgoing memo", "last_out_memo"),
    ("memo of the last outgoing", "last_out_memo"),
    ("latest outgoing memo", "last_out_memo"),
    ("last reset method", "last_reset_method"),
    ("reset method", "last_reset_method"),
    ("method of the last reset", "last_reset_method"),
    ("new device", "new_device"),
    ("new_device_id", "new_device"),
    # --- card ---------------------------------------------------------------
    ("largest card payment", "card_max"),
    ("biggest card payment", "card_max"),
    ("highest card payment", "card_max"),
    ("maximum card payment", "card_max"),
    ("largest card transaction", "card_max"),
    ("biggest card transaction", "card_max"),
    ("highest card transaction", "card_max"),
    ("maximum card transaction", "card_max"),
    ("small card payment", "small_card_count"),
    ("small card payments", "small_card_count"),
    ("small card transaction", "small_card_count"),
    ("small card transactions", "small_card_count"),
    ("card payment", "card_count"),
    ("card payments", "card_count"),
    ("card transaction", "card_count"),
    ("card transactions", "card_count"),
    # --- MFS cash-out --------------------------------------------------------
    ("largest cash-out", "cash_max"),
    ("biggest cash-out", "cash_max"),
    ("highest cash-out", "cash_max"),
    ("maximum cash-out", "cash_max"),
    ("largest cashout", "cash_max"),
    ("biggest cashout", "cash_max"),
    ("highest cashout", "cash_max"),
    ("maximum cashout", "cash_max"),
    ("mfs cash-out", "cashout_count"),
    ("mfs cash-out", "cashout_count"),
    ("mfs cashout", "cashout_count"),
    ("cash-out", "cashout_count"),
    ("cash out", "cashout_count"),
    ("cashout", "cashout_count"),
    ("cash withdrawal", "cashout_count"),
    ("cash withdrawals", "cashout_count"),
    # --- bills ---------------------------------------------------------------
    ("bill payment", "bill_count"),
    ("bill payments", "bill_count"),
    # --- transfers -----------------------------------------------------------
    ("largest transfer", "tr_max"),
    ("biggest transfer", "tr_max"),
    ("highest transfer", "tr_max"),
    ("maximum transfer", "tr_max"),
    ("amount to new payees", "outgoing_new_sum"),
    ("amount to a new payee", "outgoing_new_sum"),
    ("sum to new payees", "outgoing_new_sum"),
    ("total to new payees", "outgoing_new_sum"),
    ("transfers to new payees", "outgoing_new_sum"),
    ("total amount to new payees", "outgoing_new_sum"),
    ("total amount to a new payee", "outgoing_new_sum"),
    # --- people / senders / agents ------------------------------------------
    ("distinct agents", "distinct_agents"),
    ("different agents", "distinct_agents"),
    ("unique agents", "distinct_agents"),
    ("number of agents", "distinct_agents"),
    ("distinct payers", "distinct_senders"),
    ("different payers", "distinct_senders"),
    ("unique payers", "distinct_senders"),
    ("number of payers", "distinct_senders"),
    ("distinct senders", "distinct_senders"),
    ("different senders", "distinct_senders"),
    ("unique senders", "distinct_senders"),
    ("number of senders", "distinct_senders"),
    ("different accounts", "distinct_senders"),
    ("distinct accounts", "distinct_senders"),
    ("different values of event.account_id", "distinct_senders"),
    ("distinct devices", "distinct_devices"),
    ("different devices", "distinct_devices"),
    ("unique devices", "distinct_devices"),
    ("number of devices", "distinct_devices"),
    ("distinct people", "distinct_people"),
    ("distinct person", "distinct_people"),
    ("different people", "distinct_people"),
    ("unique people", "distinct_people"),
    ("distinct customers", "distinct_people"),
    # --- customer amount ------------------------------------------------------
    ("total amount for the customer", "customer_amount"),
    ("total amount of the customer", "customer_amount"),
    ("amount for the customer", "customer_amount"),
    ("total for the customer", "customer_amount"),
    ("amount by the customer", "customer_amount"),
    ("customer amount", "customer_amount"),
    # --- big movements on a device --------------------------------------------
    ("big transfers", "big_amount_count"),
    ("large transfers", "big_amount_count"),
    ("big transaction", "big_amount_count"),
    ("big transactions", "big_amount_count"),
    ("big cash-out", "big_amount_count"),
    ("big cash out", "big_amount_count"),
    # --- outgoing payments -----------------------------------------------------
    ("outgoing payments", "outgoing_count"),
    ("outgoing payment", "outgoing_count"),
    ("number of outgoing payments", "outgoing_count"),
    ("total outgoing payments", "outgoing_count"),
    ("outgoing transfers", "outgoing_count"),
    ("sent 1 or more outgoing payments", "outgoing_count"),
    # --- outgoing sums over the night -----------------------------------------
    ("total amount sent", "outgoing_sum"),
    ("total amount paid", "outgoing_sum"),
    ("total amount of outgoing", "outgoing_sum"),
    ("sum of outgoing", "outgoing_sum"),
    ("total of outgoing", "outgoing_sum"),
    ("outgoing amount", "outgoing_sum"),
    ("outgoing total", "outgoing_sum"),
    ("total sent", "outgoing_sum"),
    ("sum sent", "outgoing_sum"),
    ("total amount", "outgoing_sum"),
    ("sum of the amounts", "outgoing_sum"),
    ("total of the amounts", "outgoing_sum"),
    # A bare "amount", "sum" or "payment" names the *event's* amount, not
    # an aggregate over the night, so it is deliberately absent here.
)

#: Event-kind words that name the *metric* rather than the grouping key.
#:
#: "the minutes since the last device change" is grouped by the customer,
#: not by the device: "device" there names the kind of event the feature
#: looks back for.  The same holds for the other event kinds.
_METRIC_EVENT_KIND_WORDS: tuple[str, ...] = (
    "device change",
    "distinct devices",
    "different devices",
    "unique devices",
    "number of devices",
    "brand new device",
    "new device",
    "card payment",
    "card transaction",
    "distinct cards",
    "number of cards",
    "sim swap",
    "password reset",
    "bill payment",
    "outgoing payment",
    "new payee",
    "new payees",
)

#: Phrases that mark an inclusive window (§2: "The current event also
#: counts if it qualifies").
_INCLUSIVE_MARKERS = (
    "including this",
    "including this one",
    "including this event",
    "including the current",
    "including the current event",
    "including this transaction",
    "including this payment",
    "including this one as well",
    "counting this",
    "counting this one",
    "counting this event",
    "counting this transaction",
    "counting this payment",
    "this one included",
    "with this one",
    "plus this one",
    "current event also counts",
    "this event also counts",
    "also counts",
    "including",
)

#: Phrases that explicitly exclude the current event from the window.
_EXCLUSIVE_MARKERS = (
    "excluding this",
    "excluding this one",
    "excluding this event",
    "excluding the current",
    "excluding the current event",
    "not counting this",
    "not counting this one",
    "not including this",
    "not including this one",
    "before this one",
    "prior to this",
    "earlier only",
)

# --------------------------------------------------------------------------
# Event-type descriptors
# --------------------------------------------------------------------------

_TRANSFER_TYPES = frozenset({"TRANSFER"})
_CARD_TYPES = frozenset({"CARD_TXN"})
_CASH_TYPES = frozenset({"MFS_CASHOUT"})
_LOGIN_TYPES = frozenset({"LOGIN"})
_OUTGOING_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})


# --------------------------------------------------------------------------
# Spoken enum values
# --------------------------------------------------------------------------

#: Rule Language §1.7: "Rails, segments, age bands, entry modes, verdicts
#: may be said in plain words that fit exactly one value: 'sent by RTGS',
#: 'elderly customers', 'aged 60 or more' for '60+'."
#:
#: Each entry maps a spoken phrase to the fact it belongs to and the
#: canonical value of that fact's published enumeration.  The phrases are
#: matched in order, so the longer / more specific ones come first.
_SPOKEN_ENUMS: tuple[tuple[str, str, str], ...] = (
    # --- rails -------------------------------------------------------------
    ("sent by rtgs", "event.rail", "RTGS"),
    ("sent by beftn", "event.rail", "BEFTN"),
    ("sent by npsb", "event.rail", "NPSB"),
    ("sent over rtgs", "event.rail", "RTGS"),
    ("over rtgs", "event.rail", "RTGS"),
    ("over beftn", "event.rail", "BEFTN"),
    ("over npsb", "event.rail", "NPSB"),
    ("by rtgs", "event.rail", "RTGS"),
    ("by beftn", "event.rail", "BEFTN"),
    ("by npsb", "event.rail", "NPSB"),
    ("internal rail", "event.rail", "INTERNAL"),
    # --- customer segment ---------------------------------------------------
    ("elderly customers", "event.customer.segment", "ELDERLY"),
    ("elderly customer", "event.customer.segment", "ELDERLY"),
    ("elderly people", "event.customer.segment", "ELDERLY"),
    ("senior citizens", "event.customer.segment", "ELDERLY"),
    ("senior citizen", "event.customer.segment", "ELDERLY"),
    ("old people", "event.customer.segment", "ELDERLY"),
    ("elderly", "event.customer.segment", "ELDERLY"),
    ("student customers", "event.customer.segment", "STUDENT"),
    ("student customer", "event.customer.segment", "STUDENT"),
    ("students", "event.customer.segment", "STUDENT"),
    ("student", "event.customer.segment", "STUDENT"),
    ("salaried customers", "event.customer.segment", "SALARIED"),
    ("salaried customer", "event.customer.segment", "SALARIED"),
    ("salaried people", "event.customer.segment", "SALARIED"),
    ("salaried", "event.customer.segment", "SALARIED"),
    ("business customers", "event.customer.segment", "BUSINESS"),
    ("business customer", "event.customer.segment", "BUSINESS"),
    ("business owners", "event.customer.segment", "BUSINESS"),
    ("business people", "event.customer.segment", "BUSINESS"),
    ("business", "event.customer.segment", "BUSINESS"),
    ("expat families", "event.customer.segment", "EXPAT_FAMILY"),
    ("expat family", "event.customer.segment", "EXPAT_FAMILY"),
    ("expatriate families", "event.customer.segment", "EXPAT_FAMILY"),
    ("expat", "event.customer.segment", "EXPAT_FAMILY"),
    ("general customers", "event.customer.segment", "GENERAL"),
    ("general customer", "event.customer.segment", "GENERAL"),
    ("general", "event.customer.segment", "GENERAL"),
    # --- age bands -----------------------------------------------------------
    ("aged 60 or more", "event.customer.age_band", "60+"),
    ("aged 60 plus", "event.customer.age_band", "60+"),
    ("aged 60 or older", "event.customer.age_band", "60+"),
    ("60 or older", "event.customer.age_band", "60+"),
    ("60 or more", "event.customer.age_band", "60+"),
    ("60 plus", "event.customer.age_band", "60+"),
    ("aged 46 to 59", "event.customer.age_band", "46-59"),
    ("aged 46-59", "event.customer.age_band", "46-59"),
    ("aged 36 to 45", "event.customer.age_band", "36-45"),
    ("aged 36-45", "event.customer.age_band", "36-45"),
    ("aged 26 to 35", "event.customer.age_band", "26-35"),
    ("aged 26-35", "event.customer.age_band", "26-35"),
    ("aged 18 to 25", "event.customer.age_band", "18-25"),
    ("aged 18-25", "event.customer.age_band", "18-25"),
    # --- entry modes ----------------------------------------------------------
    ("sent online", "event.entry_mode", "ONLINE"),
    ("made online", "event.entry_mode", "ONLINE"),
    ("at a point of sale", "event.entry_mode", "POS"),
    ("point of sale", "event.entry_mode", "POS"),
    # --- verdicts --------------------------------------------------------------
    ("confirmed as fraud", "event.verdict", "FRAUD"),
    ("confirmed fraud", "event.verdict", "FRAUD"),
    ("judged legit", "event.verdict", "LEGIT"),
    ("judged legitimate", "event.verdict", "LEGIT"),
    ("found legitimate", "event.verdict", "LEGIT"),
    ("confirmed legit", "event.verdict", "LEGIT"),
    ("confirmed legitimate", "event.verdict", "LEGIT"),
    # --- event types ------------------------------------------------------------
    ("an analyst verdict", "event.type", "ANALYST_VERDICT"),
    ("a beneficiary add", "event.type", "BENEFICIARY_ADD"),
    ("a beneficiary addition", "event.type", "BENEFICIARY_ADD"),
    ("a bill payment", "event.type", "BILL_PAY"),
    ("a bill pay", "event.type", "BILL_PAY"),
    ("a card payment", "event.type", "CARD_TXN"),
    ("a card transaction", "event.type", "CARD_TXN"),
    ("a device change", "event.type", "DEVICE_CHANGE"),
    ("a login", "event.type", "LOGIN"),
    ("an mfs cash out", "event.type", "MFS_CASHOUT"),
    ("a password reset", "event.type", "PASSWORD_RESET"),
    ("a remittance in", "event.type", "REMITTANCE_IN"),
    ("a rules update", "event.type", "RULES_UPDATE"),
    ("a salary credit", "event.type", "SALARY_CREDIT"),
    ("a session end", "event.type", "SESSION_END"),
    ("a session start", "event.type", "SESSION_START"),
    ("a sim swap", "event.type", "SIM_SWAP"),
    ("a transfer", "event.type", "TRANSFER"),
)


def _resolve_spoken_enum(text: str) -> tuple[str, str] | None:
    """Resolve a spoken enum phrase to its fact and canonical value.

    Returns ``(fact, value)`` when *text* contains a phrase that fits
    exactly one published enumeration value, and ``None`` otherwise.
    """
    lowered = text.lower()
    for phrase, fact, value in _SPOKEN_ENUMS:
        if phrase in lowered:
            return fact, value
    return None


#: The published enumerations of §2, used to fill in the value of a clause
#: whose subject names the enumeration ("the segment is ELDERLY").
RAIL_VALUES: tuple[str, ...] = ("NPSB", "BEFTN", "RTGS", "INTERNAL")
SEGMENT_VALUES: tuple[str, ...] = (
    "STUDENT",
    "SALARIED",
    "BUSINESS",
    "ELDERLY",
    "EXPAT_FAMILY",
    "GENERAL",
)
AGE_BAND_VALUES: tuple[str, ...] = ("18-25", "26-35", "36-45", "46-59", "60+")
ENTRY_MODE_VALUES: tuple[str, ...] = ("ONLINE", "POS")
VERDICT_VALUES: tuple[str, ...] = ("FRAUD", "LEGIT")
EVENT_TYPE_VALUES: tuple[str, ...] = (
    "ANALYST_VERDICT",
    "BENEFICIARY_ADD",
    "BILL_PAY",
    "CARD_TXN",
    "DEVICE_CHANGE",
    "LOGIN",
    "MFS_CASHOUT",
    "PASSWORD_RESET",
    "REMITTANCE_IN",
    "RULES_UPDATE",
    "SALARY_CREDIT",
    "SESSION_END",
    "SESSION_START",
    "SIM_SWAP",
    "TRANSFER",
)


def _enum_value(text: str, values: tuple[str, ...]) -> str | None:
    """The canonical value of *text* from the enumeration *values*.

    The value is matched exactly (case-sensitively for the published
    spellings) so that a rule naming an enumeration resolves to it.  A
    phrase that fits exactly one value is resolved through
    :func:`_resolve_spoken_enum` first.
    """
    for value in values:
        if value in text:
            return value
    spoken = _resolve_spoken_enum(text)
    if spoken is not None and spoken[1] in values:
        return spoken[1]
    return None


@dataclass
class _Candidate:
    """A candidate feature together with the axes it matched."""

    feature: str
    spec: dict[str, Any]
    score: int = 0
    mismatch: str | None = None


# --------------------------------------------------------------------------
# Window detection
# --------------------------------------------------------------------------


def _find_window(text: str) -> tuple[int | None, bool]:
    """Extract the window (in minutes) and inclusivity from a clause.

    Returns ``(minutes, inclusive)``.  ``minutes`` is ``None`` when the
    clause names no window.  ``inclusive`` is ``None`` when the clause
    says nothing about whether the current event counts.

    §1.7: numbers appear in digits.  The window is therefore read as a
    digit run that follows the word "minute" (or "minutes"), optionally
    with a "Taka"-style unit word in between.
    """
    lowered = text.lower()

    inclusive: bool | None = None
    for marker in _INCLUSIVE_MARKERS:
        if marker in lowered:
            inclusive = True
            break
    if inclusive is None:
        for marker in _EXCLUSIVE_MARKERS:
            if marker in lowered:
                inclusive = False
                break

    match = re.search(r"(\d+)\s*minute", lowered)
    if match is None:
        return None, inclusive
    return int(match.group(1)), inclusive


def _has_window(text: str) -> bool:
    """True when the clause names a window in minutes."""
    return re.search(r"\d+\s*minute", text.lower()) is not None


def _reads_minutes_ago(text: str) -> bool:
    """True when the clause reads "N minutes ago".

    For a "minutes since" feature the number is the comparison threshold
    ("their SIM was swapped 60 minutes ago or less"), not a window.
    """
    return re.search(r"\d+\s*minutes?\s+ago", text.lower()) is not None


# --------------------------------------------------------------------------
# Metric detection
# --------------------------------------------------------------------------


def _detect_metric(text: str) -> str | None:
    """The metric family the clause names, if any.

    Parentheses are removed first: the event kinds listed inside them
    ("transfers, MFS cash-outs, card payments or bill payments") name the
    metric, and must not be read as a *different* metric such as "card
    payment".
    """
    lowered = _strip_parentheticals(text).lower()
    if "10000" in lowered and "device" in lowered and ("transfer" in lowered or "cash-out" in lowered or "cashout" in lowered):
        return "big_amount_count"
    if "100" in lowered and "card" in lowered and "10" in lowered and any(p in lowered for p in ("at most 100", "no more than 100", "100 taka or less", "100 or less")):
        return "small_card_count" 
    matches: list[tuple[int, int, str]] = []
    for phrase, metric in _METRIC_SYNONYMS:
        index = lowered.find(phrase)
        if index < 0:
            continue
        matches.append((index, len(phrase), metric))
    if not matches:
        return None

    # A match that *contains* another match is the more specific one and
    # wins: "the total amount to new payees" contains "total amount", but
    # it names the new-payee total, not the plain outgoing total.
    for index, length, metric in matches:
        end = index + length
        contained = any(
            other_index >= index
            and other_index + other_length <= end
            and (other_index, other_length) != (index, length)
            for other_index, other_length, _ in matches
        )
        if contained:
            return metric

    # Earlier position wins; longer phrase wins at the same position.
    best = min((index, -length, metric) for index, length, metric in matches)
    return best[2]


def _strip_parentheticals(text: str) -> str:
    """Remove parenthetical parts from *text*.

    §1.7 says outgoing payments are "always said with their four kinds", so
    "(transfers, MFS cash-outs, card payments or bill payments)" names the
    *metric*, not the grouping key.  The words inside it must not be read
    as the subject of the clause.
    """
    return re.sub(r"\([^()]*\)", " ", text)


def _detect_grouping_key(text: str) -> str | None:
    """The grouping key the clause names, if any.

    Parentheses are removed first, so that the event kinds listed inside
    them are not mistaken for the grouping key.
    """
    lowered = _strip_parentheticals(text).lower()
    # The metric's own event-kind words name the *metric*, not the key:
    # "the minutes since the last device change" is grouped by the
    # customer, not by the device.  The same holds for "card payment",
    # "sim swap", "password reset" and "bill payment".
    for event_kind in _METRIC_EVENT_KIND_WORDS:
        lowered = lowered.replace(event_kind, " ")
    if "payee" in lowered or "counterparty" in lowered:
        return "counterparty.account_id"
    if "card" in lowered:
        return "card_id"
    if "device" in lowered:
        return "device_id"
    if "customer" in lowered:
        return "customer.id"
    if "account" in lowered:
        return "account_id"
    return None


def _key_implied(text: str, key: str) -> bool:
    """Whether the clause implies that it is grouped by *key*.

    §1.6 #3: a past event counts only if it has the same value as the
    current event at the feature's key.  The clause usually names the key
    ("the same account", "the same card"), but the metric family often
    implies it on its own.
    """
    lowered = text.lower()
    if "same" in lowered:
        if key == "account_id" and re.search(r"\bsame\s+account\b", lowered):
            return True
        if key == "customer.id" and re.search(r"\bsame\s+customer\b", lowered):
            return True
        if key == "card_id" and re.search(r"\bsame\s+card\b", lowered):
            return True
        if key == "device_id" and re.search(r"\bsame\s+device\b", lowered):
            return True
        if key == "counterparty.account_id" and re.search(r"\bsame\s+payee\b", lowered):
            return True
    if key == "counterparty.account_id" and "payee" in lowered:
        return True
    if key == "card_id" and "card" in lowered:
        return True
    if key == "device_id" and "device" in lowered:
        return True
    return False


def _metric_is_key_ambiguous(metric: str) -> bool:
    """Whether *metric* is used by features with different grouping keys."""
    keys = {spec["key"] for spec in _FEATURE_SPECS.values() if spec["metric"] == metric}
    return len(keys) > 1


# --------------------------------------------------------------------------
# Candidate features
# --------------------------------------------------------------------------


def _candidate_features(text: str) -> list[_Candidate]:
    """The features the clause could refer to, best first.

    A feature is only a candidate when *every* axis it fixes agrees with
    the clause: metric, window and (where the clause says so) grouping
    key.  A feature whose window the clause contradicts is dropped, never
    snapped to a neighbour.
    """
    lowered = text.lower()
    metric = _detect_metric(text)
    window, inclusive = _find_window(text)
    key = _detect_grouping_key(text)

    candidates: list[_Candidate] = []
    for feature, spec in _FEATURE_SPECS.items():
        if metric is None:
            # The clause names no §2 metric, so it cannot name a feature.
            # Matching every feature here would let an event-field clause
            # ("the amount is 50000 or more") be read as an arbitrary
            # feature.
            continue
        if spec["metric"] != metric:
            continue

        if window is not None:
            if spec["window"] is None:
                # A "minutes since" feature has no window: the number in
                # the clause is the comparison threshold, not a window.
                # It only matches when the clause reads "N minutes ago".
                if not _reads_minutes_ago(text):
                    continue
            else:
                legal = _LEGAL_WINDOWS.get(spec["metric"], frozenset())
                if window not in legal:
                    continue
                if spec["window"] != window:
                    continue

        if key is not None and spec["key"] != key:
            # The clause named a key the feature does not use.
            if _key_implied(text, key):
                continue

        candidates.append(_Candidate(feature=feature, spec=spec, score=0))

    # Inclusivity separates two features of the same metric and window
    # (f.out_sum_30m from f.out_sum_30m_inc).  A clause that says nothing
    # about it must not exclude the inclusive one - "the distinct agents in
    # the 90 minutes" names f.agents_90m, whose current event counts -
    # and a clause that does say something keeps only the matching one.
    if inclusive is not None:
        matching = [c for c in candidates if c.spec["incl"] == inclusive]
        if matching:
            candidates = matching

    # Prefer the feature whose grouping key the clause mentions.
    if key is not None:
        for candidate in candidates:
            if candidate.spec["key"] == key:
                candidate.score += 2
        if _metric_is_key_ambiguous(metric or ""):
            candidates = [c for c in candidates if c.spec["key"] == key] or candidates

    candidates.sort(key=lambda c: (-c.score, c.feature))
    return candidates


# --------------------------------------------------------------------------
# Typed literals
# --------------------------------------------------------------------------


def _parse_typed_literal(text: str, masker: QuoteMasker) -> tuple[Any, bool]:
    """Parse an explicitly typed literal.

    §1.7: "When a value's type differs from what the fact holds, the type
    is named: 'the number 1', 'the string \"7000\"'."

    Returns ``(value, was_explicit)``.
    """
    working = text.strip().rstrip(".")
    lowered = working.lower()

    number = re.fullmatch(r"the\s+number\s+(-?\d+)", lowered)
    if number is not None:
        return int(number.group(1)), True

    # The pattern is matched against the *original* text: the masked
    # placeholder "__Q0__" keeps its capital Q, and lower-casing it first
    # would make it unrestorable.
    string = re.fullmatch(r"the\s+string\s+(.+)", working, re.IGNORECASE)
    if string is not None:
        return masker.restore(string.group(1).strip()), True

    if lowered in ("null", "none"):
        return None, True
    if lowered == "true":
        return True, True
    if lowered == "false":
        return False, True

    return None, False


def _parse_quoted_or_number(text: str, masker: QuoteMasker) -> Any:
    """Parse a quoted string, a digit run or a bare word."""
    working = text.strip().rstrip(".").strip()
    if not working:
        return working

    explicit, ok = _parse_typed_literal(working, masker)
    if ok:
        return explicit

    if _PLACEHOLDER_RE.fullmatch(working):
        return masker.restore(working)

    if re.fullmatch(r"-?\d+", working):
        return int(working)

    # A bare quoted value with surrounding text: take the quoted part.
    if '"' in working or "__Q" in working:
        return masker.restore_all(working)

    return working


def _split_list(text: str) -> list[str]:
    """Split a list body on commas and "or"/"and" separators."""
    parts: list[str] = []
    buffer: list[str] = []
    in_quotes = False
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == '"':
            in_quotes = not in_quotes
            buffer.append(char)
            index += 1
            continue
        if not in_quotes:
            if char == ",":
                parts.append("".join(buffer).strip())
                buffer = []
                index += 1
                continue
            if text[index : index + 4].lower() == " or ":
                parts.append("".join(buffer).strip())
                buffer = []
                index += 4
                continue
            if text[index : index + 5].lower() == " and ":
                parts.append("".join(buffer).strip())
                buffer = []
                index += 5
                continue
        buffer.append(char)
        index += 1
    tail = "".join(buffer).strip()
    if tail:
        parts.append(tail)
    return [part for part in parts if part]


def _parse_collection_body(body: str, masker: QuoteMasker) -> list[Any]:
    """Parse the body of an ``is one of`` / ``is none of`` clause."""
    body = body.strip()
    if not body or re.fullmatch(r"(?i)an?\s+empty\s+list", body):
        return []
    return [_parse_quoted_or_number(part, masker) for part in _split_list(body)]


# --------------------------------------------------------------------------
# Implicit clauses (event fields, enums, built-in facts)
# --------------------------------------------------------------------------


def _find_implicit_leaf(text: str) -> Leaf | None:
    """Match a clause against the implicit (non-feature) fact table."""
    lowered = text.lower()

    # --- event type -------------------------------------------------------
    if re.search(r"\bevent\s+type\b", lowered) or re.search(r"\btype\s+of\s+the\s+event\b", lowered):
        return Leaf(fact="event.type", op=OP_EQ, value=_enum_value(text, EVENT_TYPE_VALUES))
    if re.search(r"\bis\s+a\s+transfer\b", lowered) or re.search(r"\bis\s+a\s+payment\b", lowered):
        return Leaf(fact="event.type", op=OP_EQ, value="TRANSFER")
    if re.search(r"\bis\s+a\s+login\b", lowered):
        return Leaf(fact="event.type", op=OP_EQ, value="LOGIN")
    if re.search(r"\bis\s+a\s+card\s+payment\b", lowered):
        return Leaf(fact="event.type", op=OP_EQ, value="CARD_TXN")

    # --- rail -------------------------------------------------------------
    if re.search(r"\brail\b", lowered):
        return Leaf(fact="event.rail", op=OP_EQ, value=_enum_value(text, RAIL_VALUES))

    # --- customer segment --------------------------------------------------
    if re.search(r"\bsegment\b", lowered):
        return Leaf(
            fact="event.customer.segment", op=OP_EQ, value=_enum_value(text, SEGMENT_VALUES)
        )

    # --- age band -----------------------------------------------------------
    if re.search(r"\bage\s*band\b", lowered) or re.search(r"\baged\b", lowered):
        return Leaf(
            fact="event.customer.age_band", op=OP_EQ, value=_enum_value(text, AGE_BAND_VALUES)
        )

    # --- geo ----------------------------------------------------------------
    if re.search(r"\bhome\s+city\b", lowered) or re.search(r"\busual\s+city\b", lowered):
        return Leaf(fact="txn.geo_is_home", op=OP_EQ, value=True)
    if re.search(r"\bfrom\s+the\s+customer'?s?\s+home\b", lowered):
        return Leaf(fact="txn.geo_is_home", op=OP_EQ, value=True)
    if re.search(r"\bgeo\b", lowered):
        return Leaf(fact="event.geo", op=OP_EQ, value=None)

    # --- counterparty --------------------------------------------------------
    if re.search(r"\bconfirmed\s+as\s+a\s+fraudster\b", lowered) or re.search(
        r"\bconfirmed\s+fraudster\b", lowered
    ):
        return Leaf(fact="counterparty.confirmed_fraud", op=OP_EQ, value=True)
    if re.search(r"\bnever\s+paid\s+before\b", lowered) or re.search(
        r"\bhas\s+never\s+paid\b", lowered
    ):
        return Leaf(fact="counterparty.is_new", op=OP_EQ, value=True)
    if re.search(r"\bbrand\s+new\s+payee\b", lowered) or re.search(
        r"\bnew\s+payee\b", lowered
    ):
        return Leaf(fact="counterparty.is_new", op=OP_EQ, value=True)
    if re.search(r"\bfraudster\b", lowered) or re.search(r"\bconfirmed\s+as\s+fraud\b", lowered):
        return Leaf(fact="counterparty.confirmed_fraud", op=OP_EQ, value=True)

    return None


def _infer_fact(text: str, value: Any) -> str:
    """Infer which fact a comparison clause refers to.

    The order matters.  An implicit boolean or enum clause - "it's a
    transfer to a payee they have never paid before", "the customer is
    elderly" - names no metric and no window, so it is matched first.  A
    clause that names a §2 metric *with* a window is matched against the
    feature table next.  Only then do the plain event fields apply.
    """
    lowered = text.lower()

    # An implicit boolean / enum clause, when the clause names no window.
    if not _has_window(text):
        implicit = _find_implicit_leaf(text)
        if implicit is not None:
            return implicit.fact

    # A §2 feature.
    candidates = _candidate_features(text)
    if candidates:
        return candidates[0].feature

    # A clause naming a metric that is not in §2 at all reads a missing
    # fact (§1.6 #5) - never a nearby feature and never a 422.
    if _detect_metric(text) is not None and _has_window(text):
        return UNKNOWN_FACT

    # --- published enum values ---------------------------------------------
    if isinstance(value, str):
        if value in ("NPSB", "BEFTN", "RTGS", "INTERNAL"):
            return "event.rail"
        if value in ("STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"):
            return "event.customer.segment"
        if value in ("18-25", "26-35", "36-45", "46-59", "60+"):
            return "event.customer.age_band"
        if value in ("ONLINE", "POS"):
            return "event.entry_mode"
        if value in ("FRAUD", "LEGIT"):
            return "event.verdict"

    # --- built-in facts (§2) --------------------------------------------------
    if re.search(r"\bbeneficiary\b", lowered) and (
        re.search(r"\bminute", lowered) or re.search(r"\badded\b", lowered)
    ):
        return "counterparty.mins_since_beneficiary_add"
    if re.search(r"\bfirst\s+paid\b|\bfirst\s+seen\b", lowered) and re.search(r"\bday", lowered):
        return "counterparty.first_seen_days"
    if re.search(r"\bpercent(?:age)?\b|%\s*of|monthly\s+avg|average\s+monthly\s+outgoing", lowered):
        return "txn.amount_pct_of_monthly_avg"
    if re.search(r"\b(?:available\s+|account\s+)?balance\b|could\s+still\s+spend", lowered):
        return "account.balance"
    if re.search(r"\bhour\b|clock\s+in\s+dhaka", lowered):
        return "txn.hour"

    # --- event fields ---------------------------------------------------------
    if re.search(r"\bamount\b", lowered):
        return "event.amount"
    if re.search(r"\bmemo\b", lowered):
        return "event.memo"
    if re.search(r"\bpayee\b|\bcounterparty\b", lowered):
        if re.search(r"\bfraud", lowered):
            return "counterparty.confirmed_fraud"
        return "counterparty.is_new"
    if re.search(r"\bmerchant\b", lowered):
        if re.search(r"\bcategory\b", lowered):
            return "event.merchant.category"
        if re.search(r"\bcountry\b", lowered):
            return "event.merchant.country"
        return "event.merchant.id"
    if re.search(r"\bbiller\b|\bbill\s+category\b", lowered):
        return "event.biller_category"
    if re.search(r"\bmethod\b", lowered):
        return "event.method"
    if re.search(r"\bsource\s+country\b", lowered):
        return "event.source_country"
    if re.search(r"\bsource\b", lowered):
        return "event.source"
    if re.search(r"\bdevice\b", lowered):
        if re.search(r"\bold\b", lowered):
            return "event.old_device_id"
        if re.search(r"\bnew\b", lowered):
            return "event.new_device_id"
        return "event.device_id"
    if re.search(r"\bsuccess\b|\bsucceeded\b|\bworked\b", lowered):
        return "event.success"
    if re.search(r"\bagent\b", lowered):
        return "event.agent_id"
    if re.search(r"\bcard\b", lowered):
        return "event.card_id"
    if re.search(r"\bentry\s+mode\b", lowered):
        return "event.entry_mode"
    if re.search(r"\bsegment\b", lowered):
        return "event.customer.segment"
    if re.search(r"\bage\s*band\b", lowered):
        return "event.customer.age_band"
    if re.search(r"\brail\b", lowered):
        return "event.rail"
    if re.search(r"\bgeo\b", lowered):
        return "txn.geo_is_home"
    if re.search(r"\bverdict\b", lowered):
        return "event.verdict"
    if re.search(r"\bref_seq\b", lowered):
        return "event.ref_seq"
    if re.search(r"\baccount\b", lowered):
        return "event.account_id"

    # A clause about the customer's own profile.
    if re.search(r"\bcustomer\b", lowered):
        for name in (
            "account_age_days",
            "last_active_days",
            "avg_monthly_out",
            "home_geo",
            "id",
            "segment",
            "age_band",
        ):
            if name.replace("_", " ") in lowered:
                return f"event.customer.{name}"

    # An event field named by its own identifier - "the card_id is
    # something" - names event.card_id.
    for name in ("card_id", "device_id", "old_device_id", "new_device_id", "agent_id"):
        if re.search(rf"\b{name}\b", lowered):
            return f"event.{name}"

    return UNKNOWN_FACT


def _infer_fact_for_collection(text: str, default: str) -> str:
    """Infer the fact for a collection-valued clause."""
    candidates = _candidate_features(text)
    if candidates:
        return candidates[0].feature
    lowered = text.lower()
    if "memo" in lowered:
        if any(w in lowered for w in ("last", "latest", "earlier", "previous", "most recent")):
            if "outgoing" in lowered or "cash-out" in lowered or "cashout" in lowered:
                return "f.last_out_memo"
            return "f.last_memo"
        return "event.memo"
    if "method" in lowered:
        if any(w in lowered for w in ("last", "latest", "earlier", "previous", "most recent")):
            return "f.last_reset_method"
        return "event.method"
    inferred = _infer_fact(text, None)
    if inferred != UNKNOWN_FACT:
        return inferred
    if "bank" in lowered:
        return "event.counterparty.bank"
    return default


# --------------------------------------------------------------------------
# The leaf parser
# --------------------------------------------------------------------------


def _find_numeric_value(text: str) -> int | None:
    """The first digit run in *text*, if any."""
    match = re.search(_NUMBER_RE, text)
    if match is None:
        return None
    return int(match.group(0))


def _boundary_after_phrase(text: str, phrase: str) -> tuple[str, int | None] | None:
    """Split *text* on *phrase* and read the number that follows it.

    Returns ``(subject, number)`` where *subject* is everything before the
    phrase.  The number must be a digit run immediately after the phrase
    (allowing "Taka", "minutes" etc. in between), so that a greedy body
    never swallows the rest of the clause.
    """
    index = text.lower().find(phrase)
    if index < 0:
        return None
    subject = text[:index]
    rest = text[index + len(phrase) :]
    # Skip an optional "the"/"a" and any unit words between the phrase and
    # the number.
    match = re.search(r"^[\s:]*[\w]*\s*(?:-?\d+)", rest)
    if match is None:
        return None
    number = _find_numeric_value(match.group(0))
    return subject, number


def _boundary_before_phrase(text: str, phrase: str) -> tuple[str, int | None] | None:
    """Split *text* on *phrase* and read the number that precedes it.

    Used by "X or more" / "X or less", where the value comes first.  A unit
    word may sit between the number and the phrase - "50000 Taka or more" -
    so the number is the last digit run before the phrase.
    """
    index = text.lower().rfind(phrase)
    if index < 0:
        return None
    subject = text[:index]
    rest = text[index + len(phrase) :]
    # The number is the last digit run in the subject.
    matches = list(re.finditer(r"-?\d+", subject))
    if not matches:
        return None
    match = matches[-1]
    number = int(match.group(0))
    subject = subject[: match.start()].rstrip()
    return subject, number


def parse_leaf(text: str, masker: QuoteMasker) -> Leaf:
    """Parse a single condition clause into a :class:`Leaf`.

    The clause may be:

    * ``"the amount is more than 50000"`` - an event-field clause,
    * ``"the customer has failed to log in 2 or more times in the 45
      minutes before this event"`` - a feature clause,
    * ``"the number 7000"`` - an explicit typed literal.
    """
    working = text.strip().rstrip(".")

    if not working:
        return Leaf(fact=UNKNOWN_FACT, op=OP_EQ, value=None)

    # --- explicit typed literal form -------------------------------------
    explicit = _parse_typed_literal(working, masker)
    if explicit[1]:
        return Leaf(fact="", op=OP_EQ, value=explicit[0])

    # --- spoken enum values --------------------------------------------------
    # Rule Language §1.7 lets a rule name a published enum value in plain
    # words: "elderly customers", "aged 60 or more", "sent by RTGS".  The
    # phrase decides both the fact and the canonical value, so it is
    # resolved before the comparison forms - "aged 60 or more" names the
    # age band "60+", it is not a numeric comparison.
    if re.search(r"\baged\b|\bage\s*band\b|\b60\s+or\s+(?:more|older)|\b60\s+plus\b", working, re.IGNORECASE):
        if not re.search(r"\bis\s+(?:not\s+equal\s+to|one\s+of|none\s+of|missing)\b", working, re.IGNORECASE):
            spoken_age = _resolve_spoken_enum(working)
            if spoken_age is not None and spoken_age[0] == "event.customer.age_band":
                return Leaf(fact=spoken_age[0], op=OP_EQ, value=spoken_age[1])

    # --- is missing or null -------------------------------------------------
    if re.search(r"\bis\s+missing\s+or\s+null\b", working, re.IGNORECASE):
        fact = _infer_fact_for_collection(working, "f.last_memo")
        return Leaf(fact=fact, op=OP_IS_MISSING, value=None)

    # --- contains_any ---------------------------------------------------------
    contains_match = re.search(
        r"contains\s+any\s+of\s+these\s*,?\s*ignoring\s+case\s*:?\s*(?P<body>.*)$",
        working,
        re.IGNORECASE | re.DOTALL,
    )
    if contains_match is not None:
        body = contains_match.group("body").strip()
        items: list[Any] = []
        if body and not re.fullmatch(r"(?i)an?\s+empty\s+list", body):
            items = [_parse_quoted_or_number(part, masker) for part in _split_list(body)]
        fact = _infer_fact_for_collection(working, "f.last_memo")
        return Leaf(fact=fact, op=OP_CONTAINS_ANY, value=items)

    # --- is none of / is one of ------------------------------------------------
    for phrase, op in (("is none of", OP_NOT_IN), ("is one of", OP_IN)):
        match = re.search(
            re.escape(phrase) + r"\s+(?:these\s*:?\s*)?(?P<body>.*)$",
            working,
            re.IGNORECASE | re.DOTALL,
        )
        if match is not None:
            body = match.group("body").strip()
            items = _parse_collection_body(body, masker)
            fact = _infer_fact_for_collection(working, "event.type")
            return Leaf(fact=fact, op=op, value=items)

    # --- "N minutes ago or less" -------------------------------------------
    # "their SIM was swapped 60 minutes ago or less" means
    # f.mins_since_sim_swap lte 60.  The number sits between the metric
    # phrase and "ago", and the boundary word follows "ago".  This is
    # checked before the plain "or less" handling, which would otherwise
    # read the number as a plain boundary value.
    ago_match = re.search(
        r"(?P<count>-?\d+)\s*minutes?\s+ago\s+(?P<bound>or\s+less|or\s+more|or\s+fewer)",
        working,
        re.IGNORECASE,
    )
    if ago_match is not None:
        count = int(ago_match.group("count"))
        bound = ago_match.group("bound").lower()
        op = OP_LTE if bound in ("or less", "or fewer") else OP_GTE
        fact = _infer_fact(working, count)
        return Leaf(fact=fact, op=op, value=count)

    # --- "X or more" / "X or less" (value before the phrase) -------------------
    for phrase, op in _PREFIX_BOUNDARIES:
        split = _boundary_before_phrase(working, phrase)
        if split is not None:
            subject, number = split
            if number is not None:
                fact = _infer_fact(working, number)
                return Leaf(fact=fact, op=op, value=number)

    # --- "at least X" / "no more than X" (value after the phrase) --------------
    for phrase, op in _AT_LEAST:
        split = _boundary_after_phrase(working, phrase)
        if split is not None:
            subject, number = split
            if number is not None:
                fact = _infer_fact(working, number)
                return Leaf(fact=fact, op=op, value=number)
    for phrase, op in _NO_MORE_THAN:
        split = _boundary_after_phrase(working, phrase)
        if split is not None:
            subject, number = split
            if number is not None:
                fact = _infer_fact(working, number)
                return Leaf(fact=fact, op=op, value=number)

    # --- "more than X" / "less than X" (value after the phrase) -----------------
    for phrase, op in _SUFFIX_BOUNDARIES:
        split = _boundary_after_phrase(working, phrase)
        if split is not None:
            subject, number = split
            if number is not None:
                fact = _infer_fact(working, number)
                return Leaf(fact=fact, op=op, value=number)

    # --- is not equal to / is something other than --------------------------------
    for phrase, op in (("is not equal to", OP_NEQ), ("is something other than", OP_NEQ)):
        match = re.search(re.escape(phrase) + r"\s+(?P<body>.*)$", working, re.IGNORECASE | re.DOTALL)
        if match is not None:
            value = _parse_comparison_value(match.group("body"), masker)
            fact = _infer_fact(working, value)
            return Leaf(fact=fact, op=op, value=value)

    # --- is equal to ----------------------------------------------------------------
    for phrase in ("is equal to", "is the same as", "equals"):
        match = re.search(re.escape(phrase) + r"\s+(?P<body>.*)$", working, re.IGNORECASE | re.DOTALL)
        if match is not None:
            value = _parse_comparison_value(match.group("body"), masker)
            fact = _infer_fact(working, value)
            return Leaf(fact=fact, op=OP_EQ, value=value)

    # --- explicit boolean / null suffix ---------------------------------------------
    literal_match = re.search(
        r"^(?P<subject>.+?)\s+is\s+(?P<value>true|false|null|none)\s*$",
        working,
        re.IGNORECASE | re.DOTALL,
    )
    if literal_match is not None:
        raw_value = literal_match.group("value").lower()
        literal: Any = raw_value == "true" if raw_value in ("true", "false") else None
        fact = _infer_fact(working, literal)
        return Leaf(fact=fact, op=OP_EQ, value=literal)

    # --- implicit boolean / enum clauses ---------------------------------------------
    # Checked before the generic "is" handling, because a clause like "it's
    # a transfer to a payee they have never paid before" contains "is"
    # (inside "it's") and would otherwise be read as an equality against
    # the rest of the sentence.
    #
    # It is skipped when the clause names a §2 metric with a window, so
    # that "the card payments in the 10 minutes" is not mistaken for an
    # implicit clause.
    metric = _detect_metric(working)
    candidates = _candidate_features(working)
    if not candidates and not (metric is not None and _has_window(working)):
        implicit = _find_implicit_leaf(working)
        if implicit is not None:
            return implicit
        spoken = _resolve_spoken_enum(working)
        if spoken is not None:
            return Leaf(fact=spoken[0], op=OP_EQ, value=spoken[1])

    # --- generic "is <value>" ----------------------------------------------------------
    # The subject may itself contain the word "is", so the *last* "is" that
    # yields a clean value is the operator.
    for match in reversed(list(re.finditer(r"\bis\s+(?P<body>.+)$", working, re.IGNORECASE | re.DOTALL))):
        body = match.group("body").strip()
        value = _parse_comparison_value(body, masker)
        if isinstance(value, str) and " is " in value.lower():
            continue
        fact = _infer_fact(working, value)
        return Leaf(fact=fact, op=OP_EQ, value=value)

    # --- bare literal --------------------------------------------------------------------
    value = _parse_comparison_value(working, masker)
    fact = _infer_fact(working, value)
    return Leaf(fact=fact, op=OP_EQ, value=value)


def _parse_comparison_value(text: str, masker: QuoteMasker) -> Any:
    """Parse the right-hand side of a comparison."""
    working = text.strip().rstrip(".")
    explicit = _parse_typed_literal(working, masker)
    if explicit[1]:
        return explicit[0]
    return _parse_quoted_or_number(working, masker)
