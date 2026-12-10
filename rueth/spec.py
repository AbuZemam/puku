"""Canonical vocabulary for the Night Watch rule language.

This module is the single source of truth, transcribed from the two
specification PDFs that ship with the contest:

  * ``Night_Watch_Problem_Statement.pdf`` - sections 5 (API contract),
    7 (request schema), 8 (response schema), 10 (bank mechanics).
  * ``Night_Watch_Rule_Language.pdf`` - section 2 (the keyword table).

Everything downstream (compiler, feature engine, evaluator, app) imports from
here, so that a keyword can never be spelled two different ways in two
places.

The three fact namespaces are:

  * ``event.<path>`` - a field of the current event (§2, "Event fields").
  * ``txn.*``, ``account.*``, ``counterparty.*`` - the built-in facts.
  * ``f.<name>`` - the features.
"""

from __future__ import annotations

from typing import Any

# --------------------------------------------------------------------------
# Decisions / reasons / actions
# --------------------------------------------------------------------------

DECISION_APPROVE = "APPROVE"
DECISION_HOLD = "HOLD"
DECISION_DECLINE = "DECLINE"
DECISION_ACK = "ACK"

DECISIONS = frozenset({DECISION_APPROVE, DECISION_HOLD, DECISION_DECLINE, DECISION_ACK})

REASON_NONE = "NONE"
REASON_ACCOUNT_TAKEOVER = "ACCOUNT_TAKEOVER"
REASON_MULE_ACTIVITY = "MULE_ACTIVITY"
REASON_SOCIAL_ENGINEERING_SCAM = "SOCIAL_ENGINEERING_SCAM"
REASON_CARD_TESTING = "CARD_TESTING"
REASON_DORMANT_REACTIVATION = "DORMANT_REACTIVATION"

REASONS = frozenset(
    {
        REASON_NONE,
        REASON_ACCOUNT_TAKEOVER,
        REASON_MULE_ACTIVITY,
        REASON_SOCIAL_ENGINEERING_SCAM,
        REASON_CARD_TESTING,
        REASON_DORMANT_REACTIVATION,
    }
)

#: The system codes the pipeline sets (never a rule) - Problem Statement §8.3.
REASON_ACCOUNT_FROZEN = "ACCOUNT_FROZEN"
REASON_INSUFFICIENT_FUNDS = "INSUFFICIENT_FUNDS"
REASON_HOLD_CAPACITY_EXCEEDED = "HOLD_CAPACITY_EXCEEDED"

SYSTEM_REASONS = frozenset(
    {
        REASON_ACCOUNT_FROZEN,
        REASON_INSUFFICIENT_FUNDS,
        REASON_HOLD_CAPACITY_EXCEEDED,
    }
)

#: The action type used when a DECLINE rule freezes the account (§8.1).
ACTION_FREEZE = "FREEZE"

# --------------------------------------------------------------------------
# Operators (§1.4)
# --------------------------------------------------------------------------

OP_EQ = "eq"
OP_NEQ = "neq"
OP_GT = "gt"
OP_GTE = "gte"
OP_LT = "lt"
OP_LTE = "lte"
OP_IN = "in"
OP_NOT_IN = "not_in"
OP_CONTAINS_ANY = "contains_any"
OP_IS_MISSING = "is_missing"

OPERATORS = frozenset(
    {
        OP_EQ,
        OP_NEQ,
        OP_GT,
        OP_GTE,
        OP_LT,
        OP_LTE,
        OP_IN,
        OP_NOT_IN,
        OP_CONTAINS_ANY,
        OP_IS_MISSING,
    }
)

#: Operators that compare a fact against a single scalar value.
ORDERING_OPERATORS = frozenset({OP_GT, OP_GTE, OP_LT, OP_LTE})

#: Operators that compare a fact against a collection of candidate values.
MEMBERSHIP_OPERATORS = frozenset({OP_IN, OP_NOT_IN, OP_CONTAINS_ANY})

# --------------------------------------------------------------------------
# Event types (§7.3) - exactly these 15
# --------------------------------------------------------------------------

EVENT_TYPES: tuple[str, ...] = (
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

EVENT_TYPE_SET = frozenset(EVENT_TYPES)

#: The two event types that bring money *in* (§10.1).
MONEY_IN_TYPES = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})

#: Every other event type that carries an amount takes money *out* (§10.1).
MONEY_OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})

#: Both kinds together.
MONEY_TYPES = MONEY_IN_TYPES | MONEY_OUT_TYPES

#: Events that never reach the rule engine.
NON_DECISION_TYPES = frozenset(
    {
        "ANALYST_VERDICT",
        "RULES_UPDATE",
        "SESSION_END",
        "SESSION_START",
    }
)

#: The four outgoing payment kinds counted by the ``f.out_*`` family (§2).
OUTGOING_PAYMENT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})

#: The transfer rails (§7.4).
RAILS = frozenset({"NPSB", "BEFTN", "RTGS", "INTERNAL"})

#: The customer segments (§7.5).
CUSTOMER_SEGMENTS = frozenset(
    {"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"}
)

#: The customer age bands (§7.5).
AGE_BANDS = frozenset({"18-25", "26-35", "36-45", "46-59", "60+"})

#: How a card was used (§7.4).
ENTRY_MODES = frozenset({"ONLINE", "POS"})

#: The analyst verdicts (§7.4).
VERDICTS = frozenset({"FRAUD", "LEGIT"})

# --------------------------------------------------------------------------
# Required fields per event type (§7.3)
#
# "Every listed field is required, except memo, which may be absent or null."
# --------------------------------------------------------------------------

REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "SESSION_START": ("seq", "session_id", "type", "ts", "config"),
    "SESSION_END": ("seq", "session_id", "type", "ts"),
    "RULES_UPDATE": ("seq", "session_id", "type", "ts", "rules"),
    "ANALYST_VERDICT": ("seq", "session_id", "type", "ts", "ref_seq", "verdict"),
    "LOGIN": ("seq", "session_id", "type", "ts", "customer", "device_id", "geo", "success"),
    "SIM_SWAP": ("seq", "session_id", "type", "ts", "customer"),
    "DEVICE_CHANGE": (
        "seq",
        "session_id",
        "type",
        "ts",
        "customer",
        "old_device_id",
        "new_device_id",
    ),
    "PASSWORD_RESET": ("seq", "session_id", "type", "ts", "customer", "device_id", "method"),
    "BENEFICIARY_ADD": ("seq", "session_id", "type", "ts", "customer", "beneficiary"),
    "TRANSFER": (
        "seq",
        "session_id",
        "type",
        "ts",
        "customer",
        "account_id",
        "amount",
        "rail",
        "device_id",
        "geo",
        "counterparty",
    ),
    "MFS_CASHOUT": (
        "seq",
        "session_id",
        "type",
        "ts",
        "customer",
        "account_id",
        "amount",
        "agent_id",
        "geo",
    ),
    "CARD_TXN": (
        "seq",
        "session_id",
        "type",
        "ts",
        "customer",
        "account_id",
        "amount",
        "card_id",
        "merchant",
        "entry_mode",
    ),
    "BILL_PAY": (
        "seq",
        "session_id",
        "type",
        "ts",
        "customer",
        "account_id",
        "amount",
        "biller_category",
    ),
    "SALARY_CREDIT": (
        "seq",
        "session_id",
        "type",
        "ts",
        "customer",
        "account_id",
        "amount",
        "source",
    ),
    "REMITTANCE_IN": (
        "seq",
        "session_id",
        "type",
        "ts",
        "customer",
        "account_id",
        "amount",
        "source_country",
    ),
}

# --------------------------------------------------------------------------
# Built-in facts (§2, "Built-in facts")
#
# These eight are the non-``event.*`` facts a rule may read.  Anything a
# rule names that is not in this table, not an ``event.*`` field and not a
# feature counts as missing (§1.6 #5).
# --------------------------------------------------------------------------

BUILTIN_FACTS: tuple[str, ...] = (
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
)

BUILTIN_FACT_SET = frozenset(BUILTIN_FACTS)

#: Namespace prefixes that a fact name must start with.
FACT_NAMESPACES = ("event.", "txn.", "account.", "counterparty.", "f.")

# --------------------------------------------------------------------------
# Event fields (§2, "Event fields") - 36 keywords
# --------------------------------------------------------------------------

EVENT_FIELDS: tuple[str, ...] = (
    "event.type",
    "event.amount",
    "event.account_id",
    "event.customer.id",
    "event.customer.segment",
    "event.customer.age_band",
    "event.customer.account_age_days",
    "event.customer.last_active_days",
    "event.customer.avg_monthly_out",
    "event.customer.home_geo",
    "event.geo",
    "event.device_id",
    "event.rail",
    "event.memo",
    "event.counterparty.account_id",
    "event.counterparty.bank",
    "event.counterparty.name",
    "event.counterparty.first_seen",
    "event.agent_id",
    "event.card_id",
    "event.merchant.id",
    "event.merchant.category",
    "event.merchant.country",
    "event.entry_mode",
    "event.biller_category",
    "event.source",
    "event.source_country",
    "event.success",
    "event.old_device_id",
    "event.new_device_id",
    "event.method",
    "event.beneficiary.account_id",
    "event.beneficiary.bank",
    "event.beneficiary.name",
    "event.ref_seq",
    "event.verdict",
)

EVENT_FIELD_SET = frozenset(EVENT_FIELDS)

# --------------------------------------------------------------------------
# The 49 features (§2, "Features")
#
# The keyword table defines one feature per listed window; ``f.out_count_{N}m``
# with N = 10 means the keyword ``f.out_count_10m``.  The list below is the
# exact expansion of that table - 49 keywords.
# --------------------------------------------------------------------------

#: Features whose value counts *distinct* values, so ``1`` and ``True`` must
#: never collapse onto the same member (§2: "values of different types
#: differ").
DISTINCT_COUNT_FEATURES = frozenset(
    {
        "f.agents_90m",
        "f.cp_senders_30m",
        "f.dev_people_60m",
        "f.devices_60m",
        "f.payers_60m",
        "f.senders_15m",
        "f.senders_to_cp_60m",
    }
)

#: Features whose value is "missing" rather than zero when nothing matches.
MISSING_WHEN_EMPTY_FEATURES = frozenset(
    {
        "f.card_max_120m",
        "f.card_max_30m",
        "f.cash_max_45m",
        "f.tr_max_60m",
        "f.last_memo",
        "f.last_out_memo",
        "f.last_reset_method",
        "f.new_device",
        "f.mins_since_device_change",
        "f.mins_since_fail",
        "f.mins_since_login",
        "f.mins_since_out",
        "f.mins_since_reset",
        "f.mins_since_sim_swap",
    }
)

FEATURES: tuple[str, ...] = (
    # --- outgoing sums (§2) ------------------------------------------------
    "f.out_sum_15m",
    "f.out_sum_30m",
    "f.out_sum_60m",
    "f.out_sum_90m",
    "f.out_sum_30m_inc",
    # --- outgoing counts (§2) ---------------------------------------------
    "f.out_count_10m",
    "f.out_count_15m",
    "f.out_count_20m",
    "f.out_count_25m",
    "f.out_count_30m",
    "f.out_cnt_60m",
    # --- bills ------------------------------------------------------------
    "f.bills_20m",
    # --- card -------------------------------------------------------------
    "f.card_30m",
    "f.card_cnt_5m",
    "f.card_count_10m",
    "f.card_txn_15m",
    "f.card_max_30m",
    "f.card_max_120m",
    "f.small_card_10m",
    # --- MFS cash-out -----------------------------------------------------
    "f.cash_count_60m",
    "f.cashouts_10m",
    "f.cash_max_45m",
    # --- device -----------------------------------------------------------
    "f.devices_60m",
    "f.dev_people_60m",
    "f.dev_fail_30m",
    "f.dev_big_60m",
    "f.new_device",
    # --- logins -----------------------------------------------------------
    "f.failed_25m",
    "f.failed_logins_20m",
    "f.failed_logins_30m",
    "f.failed_logins_45m",
    "f.failed_logins_60m",
    "f.mins_since_login",
    "f.mins_since_fail",
    # --- "minutes since" family (§2) --------------------------------------
    "f.mins_since_device_change",
    "f.mins_since_out",
    "f.mins_since_reset",
    "f.mins_since_sim_swap",
    # --- latest-event features (§2) ---------------------------------------
    "f.last_memo",
    "f.last_out_memo",
    "f.last_reset_method",
    # --- people / senders --------------------------------------------------
    "f.agents_90m",
    "f.payers_60m",
    "f.senders_15m",
    "f.cp_senders_30m",
    "f.senders_to_cp_60m",
    # --- customer aggregate ------------------------------------------------
    "f.cust_amt_60m",
    # --- transfer maximum --------------------------------------------------
    "f.tr_max_60m",
    # --- transfers to new payees -------------------------------------------
    "f.out_new_sum_90m",
)

FEATURE_SET = frozenset(FEATURES)

# --------------------------------------------------------------------------
# Grouping keys (§1.6 #3)
#
# A past event counts only if it has the same value as the current event at
# the feature's key.  If the current event has no value there, the feature is
# *missing* - never zero.
# --------------------------------------------------------------------------

GROUPING_KEYS: tuple[str, ...] = (
    "account_id",
    "customer.id",
    "card_id",
    "device_id",
    "counterparty.account_id",
)

#: Mapping of feature -> the grouping key it depends on.
FEATURE_GROUPING_KEY: dict[str, str] = {
    # outgoing sums and counts are grouped by account
    "f.out_sum_15m": "account_id",
    "f.out_sum_30m": "account_id",
    "f.out_sum_60m": "account_id",
    "f.out_sum_90m": "account_id",
    "f.out_sum_30m_inc": "account_id",
    "f.out_count_10m": "account_id",
    "f.out_count_15m": "account_id",
    "f.out_count_20m": "account_id",
    "f.out_count_25m": "account_id",
    "f.out_count_30m": "account_id",
    "f.out_cnt_60m": "account_id",
    "f.out_new_sum_90m": "account_id",
    "f.bills_20m": "account_id",
    "f.last_memo": "account_id",
    "f.last_out_memo": "account_id",
    "f.mins_since_out": "account_id",
    # card features are grouped by card
    "f.card_30m": "card_id",
    "f.card_cnt_5m": "card_id",
    "f.card_count_10m": "card_id",
    "f.card_txn_15m": "card_id",
    "f.card_max_30m": "card_id",
    "f.card_max_120m": "card_id",
    "f.small_card_10m": "card_id",
    # MFS cash-out features
    "f.cash_count_60m": "customer.id",
    "f.cashouts_10m": "account_id",
    "f.cash_max_45m": "account_id",
    # device features
    "f.devices_60m": "customer.id",
    "f.dev_people_60m": "device_id",
    "f.dev_fail_30m": "device_id",
    "f.dev_big_60m": "device_id",
    # logins
    "f.failed_25m": "customer.id",
    "f.failed_logins_20m": "customer.id",
    "f.failed_logins_30m": "customer.id",
    "f.failed_logins_45m": "customer.id",
    "f.failed_logins_60m": "customer.id",
    "f.mins_since_login": "customer.id",
    "f.mins_since_fail": "customer.id",
    # "minutes since" family
    "f.mins_since_device_change": "customer.id",
    "f.mins_since_reset": "customer.id",
    "f.mins_since_sim_swap": "customer.id",
    # latest-event features
    "f.last_reset_method": "customer.id",
    "f.new_device": "customer.id",
    # people / senders
    "f.agents_90m": "account_id",
    "f.payers_60m": "counterparty.account_id",
    "f.senders_15m": "counterparty.account_id",
    "f.cp_senders_30m": "counterparty.account_id",
    "f.senders_to_cp_60m": "counterparty.account_id",
    # customer aggregate
    "f.cust_amt_60m": "customer.id",
    # transfer maximum
    "f.tr_max_60m": "account_id",
}

#: The placeholder fact name used when a clause names a metric that is not
#: in §2.  It resolves to ``None`` at runtime and is omitted from ``facts``
#: (§1.6 #5 - a rule that mentions something the table does not define
#: reads a missing fact; never compute it yourself).
UNKNOWN_FACT = "__unknown_fact__"

#: Sentinel fact names for the counterparty group.
COUNTERPARTY_FACTS: tuple[str, ...] = (
    "counterparty.is_new",
    "counterparty.confirmed_fraud",
    "counterparty.first_seen_days",
    "counterparty.mins_since_beneficiary_add",
)


def is_feature(name: str) -> bool:
    """True when *name* is one of the 49 §2 feature keywords."""
    return name in FEATURE_SET


def is_builtin_fact(name: str) -> bool:
    """True when *name* is one of the 8 built-in facts."""
    return name in BUILTIN_FACT_SET


def is_known_fact(name: str) -> bool:
    """True when *name* may legitimately appear in a compiled AST."""
    return name in FEATURE_SET or name in BUILTIN_FACT_SET or name in EVENT_FIELD_SET


def feature_grouping_key(name: str) -> str | None:
    """The grouping key a feature depends on, if any."""
    return FEATURE_GROUPING_KEY.get(name)


def event_get(event: dict[str, Any], path: str) -> Any:
    """Read a dotted *path* out of *event*, returning ``None`` when absent.

    Used for ``event.*`` fact names so that a missing intermediate object does
    not raise.  §1.5: "A path that is absent in this event, or whose value is
    null, is missing.  An empty string "" is present."
    """
    current: Any = event
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current
