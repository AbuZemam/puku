"""The RuetH FastAPI application.

Endpoints (Problem Statement §5) - the grader calls **only** these two:

  * ``GET /health``  -> ``200 {"status": "ok"}``
  * ``POST /decide`` -> one event in, one response out.

The application owns the whole decision pipeline:

  1. **Validation** - the raw body is read and parsed by hand so that
     FastAPI never returns its default ``422`` JSON.  Malformed JSON is a
     ``400 MALFORMED_JSON``, a missing/null required field is a
     ``400 MISSING_FIELD``, a wrong type/enum/timestamp is a
     ``400 INVALID_FIELD``, an unknown event type is a ``400 UNKNOWN_TYPE``,
     an unknown session is a ``400 UNKNOWN_SESSION`` and an unknown account
     is a ``400 UNKNOWN_ACCOUNT``.  Unknown *extra* fields are ignored.
  2. **Idempotency** - a duplicate ``seq`` with an identical payload
     replays the stored response; a duplicate with a different payload is a
     ``409 PAYLOAD_MISMATCH``.
  3. **Ordering** - the per-session gap coordinator enforces the ``seq``
     order and answers late arrivals with ``409 STALE_SEQ``.
  4. **Decisioning** - the seven steps of Problem Statement §10.2, in
     order.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .evaluator import (
    EvaluationResult,
    evaluate_ruleset,
    referenced_builtin_facts,
    referenced_fact_order,
    referenced_features,
    resolve_builtin_fact,
)
from .features import DHAKA, FeatureContext, compute_feature, dhaka, event_ts, parse_ts
from .ledger import Ledger, apply_transfer, capture_hold, first_seen_date, release_hold
from .ooo import GapCoordinator
from .rule_compiler import CompilationError, compile_ruleset
from .session import Ruleset, Session, SessionStore
from .spec import (
    AGE_BANDS,
    BUILTIN_FACT_SET,
    CUSTOMER_SEGMENTS,
    DECISION_ACK,
    DECISION_APPROVE,
    DECISION_DECLINE,
    DECISION_HOLD,
    ENTRY_MODES,
    EVENT_FIELD_SET,
    EVENT_TYPES,
    MONEY_IN_TYPES,
    MONEY_OUT_TYPES,
    MONEY_TYPES,
    RAILS,
    REASON_ACCOUNT_FROZEN,
    REASON_ACCOUNT_TAKEOVER,
    REASON_HOLD_CAPACITY_EXCEEDED,
    REASON_INSUFFICIENT_FUNDS,
    REASON_NONE,
    REQUIRED_FIELDS,
    UNKNOWN_FACT,
    VERDICTS,
    event_get,
)
from .strict import is_number, strict_json_equal

# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------

#: The customer block's required fields (§7.5).
_CUSTOMER_FIELDS = (
    "id",
    "segment",
    "age_band",
    "account_age_days",
    "last_active_days",
    "avg_monthly_out",
    "home_geo",
)

#: The counterparty block's required fields (§7.6).
_COUNTERPARTY_FIELDS = ("account_id", "bank", "name", "first_seen")

#: The merchant block's required fields (§7.6).
_MERCHANT_FIELDS = ("id", "category", "country")

#: The beneficiary block's required fields (§7.6).
_BENEFICIARY_FIELDS = ("account_id", "bank", "name")

#: The plain ACK every non-money event gets (§8.2).
ACK_BODY: dict[str, Any] = {
    "decision": "ACK",
    "reason_codes": ["NONE"],
    "matched_rules": [],
    "actions": [],
}


# --------------------------------------------------------------------------
# Error responses
# --------------------------------------------------------------------------


def error(status: int, code: str) -> JSONResponse:
    """Build an error response with the spec's exact ``{"error": CODE}`` body.

    The spec (§8.4) grades both the status and the code, and the body must
    be exactly this object - no extra keys, and never FastAPI's
    ``{"detail": ...}``.
    """
    return JSONResponse(status_code=status, content={"error": code})


class ValidationFailure(Exception):
    """Raised when an event fails validation."""

    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_str(value: Any) -> bool:
    return type(value) is str


def _is_bool(value: Any) -> bool:
    return type(value) is bool


def _require_present(payload: dict[str, Any], name: str) -> Any:
    """A required field must be present and non-null (§8.4)."""
    if name not in payload or payload[name] is None:
        raise ValidationFailure(400, "MISSING_FIELD")
    return payload[name]


def _require_int(payload: dict[str, Any], name: str) -> int:
    value = _require_present(payload, name)
    if not _is_int(value):
        raise ValidationFailure(400, "INVALID_FIELD")
    return value


def _require_str(payload: dict[str, Any], name: str) -> str:
    value = _require_present(payload, name)
    if not _is_str(value):
        raise ValidationFailure(400, "INVALID_FIELD")
    return value


def _require_number(payload: dict[str, Any], name: str) -> int | float:
    value = _require_present(payload, name)
    if not is_number(value):
        raise ValidationFailure(400, "INVALID_FIELD")
    return value


def _require_bool(payload: dict[str, Any], name: str) -> bool:
    value = _require_present(payload, name)
    if not _is_bool(value):
        raise ValidationFailure(400, "INVALID_FIELD")
    return value


def _require_timestamp(payload: dict[str, Any], name: str) -> str:
    value = _require_present(payload, name)
    if not _is_str(value) or parse_ts(value) is None:
        raise ValidationFailure(400, "INVALID_FIELD")
    return value


def _require_enum(payload: dict[str, Any], name: str, allowed: frozenset[str]) -> str:
    value = _require_present(payload, name)
    if not _is_str(value) or value not in allowed:
        raise ValidationFailure(400, "INVALID_FIELD")
    return value


def _validate_customer(block: Any) -> None:
    """The customer block (§7.5)."""
    if not isinstance(block, dict):
        raise ValidationFailure(400, "INVALID_FIELD")
    for name in _CUSTOMER_FIELDS:
        _require_present(block, name)
    if not _is_str(block["id"]):
        raise ValidationFailure(400, "INVALID_FIELD")
    if block["segment"] not in CUSTOMER_SEGMENTS:
        raise ValidationFailure(400, "INVALID_FIELD")
    if block["age_band"] not in AGE_BANDS:
        raise ValidationFailure(400, "INVALID_FIELD")
    for name in ("account_age_days", "last_active_days", "avg_monthly_out"):
        if not _is_int(block[name]) or block[name] < 0:
            raise ValidationFailure(400, "INVALID_FIELD")
    if not _is_str(block["home_geo"]):
        raise ValidationFailure(400, "INVALID_FIELD")


def _validate_counterparty(block: Any) -> None:
    """The counterparty block (§7.6).

    ``first_seen`` may be null - the key itself is required.
    """
    if not isinstance(block, dict):
        raise ValidationFailure(400, "INVALID_FIELD")
    for name in _COUNTERPARTY_FIELDS:
        if name not in block:
            raise ValidationFailure(400, "MISSING_FIELD")
    _require_str(block, "account_id")
    _require_str(block, "bank")
    _require_str(block, "name")
    first_seen = block["first_seen"]
    if first_seen is not None:
        if not _is_str(first_seen):
            raise ValidationFailure(400, "INVALID_FIELD")
        try:
            date.fromisoformat(first_seen)
        except ValueError:
            raise ValidationFailure(400, "INVALID_FIELD")


def _validate_merchant(block: Any) -> None:
    if not isinstance(block, dict):
        raise ValidationFailure(400, "INVALID_FIELD")
    for name in _MERCHANT_FIELDS:
        _require_present(block, name)
        if not _is_str(block[name]):
            raise ValidationFailure(400, "INVALID_FIELD")


def _validate_beneficiary(block: Any) -> None:
    if not isinstance(block, dict):
        raise ValidationFailure(400, "INVALID_FIELD")
    for name in _BENEFICIARY_FIELDS:
        _require_present(block, name)
        if not _is_str(block[name]):
            raise ValidationFailure(400, "INVALID_FIELD")


def validate_event(payload: Any) -> dict[str, Any]:
    """Validate a raw decoded event body.

    Raises :class:`ValidationFailure` carrying the spec's error code.
    """
    if not isinstance(payload, dict):
        raise ValidationFailure(400, "MALFORMED_JSON")

    raw_type = payload.get("type")
    if raw_type is None:
        raise ValidationFailure(400, "MISSING_FIELD")
    if not _is_str(raw_type):
        raise ValidationFailure(400, "INVALID_FIELD")
    if raw_type not in EVENT_TYPES:
        raise ValidationFailure(400, "UNKNOWN_TYPE")

    # The envelope: seq, session_id, type, ts.
    _require_int(payload, "seq")
    if payload["seq"] < 1:
        raise ValidationFailure(400, "INVALID_FIELD")
    _require_str(payload, "session_id")
    _require_timestamp(payload, "ts")

    # ``received_at`` is optional but must be a timestamp when present.
    if "received_at" in payload and payload["received_at"] is not None:
        _require_timestamp(payload, "received_at")

    event_type_value = raw_type

    # --- per-type required fields (§7.3) --------------------------------
    for name in REQUIRED_FIELDS.get(event_type_value, ()):
        _require_present(payload, name)

    if event_type_value == "ANALYST_VERDICT":
        if _require_int(payload, "ref_seq") < 1:
            raise ValidationFailure(400, "INVALID_FIELD")
        _require_enum(payload, "verdict", VERDICTS)
    elif event_type_value == "LOGIN":
        _validate_customer(payload["customer"])
        _require_str(payload, "device_id")
        _require_str(payload, "geo")
        _require_bool(payload, "success")
    elif event_type_value == "SIM_SWAP":
        _validate_customer(payload["customer"])
    elif event_type_value == "DEVICE_CHANGE":
        _validate_customer(payload["customer"])
        _require_str(payload, "old_device_id")
        _require_str(payload, "new_device_id")
    elif event_type_value == "PASSWORD_RESET":
        _validate_customer(payload["customer"])
        _require_str(payload, "device_id")
        _require_str(payload, "method")
    elif event_type_value == "BENEFICIARY_ADD":
        _validate_customer(payload["customer"])
        _validate_beneficiary(payload["beneficiary"])
    elif event_type_value == "TRANSFER":
        _validate_customer(payload["customer"])
        _require_str(payload, "account_id")
        amount = _require_int(payload, "amount")
        if amount <= 0:
            raise ValidationFailure(400, "INVALID_FIELD")
        _require_enum(payload, "rail", RAILS)
        _require_str(payload, "device_id")
        _require_str(payload, "geo")
        _validate_counterparty(payload["counterparty"])
        if "memo" in payload and payload["memo"] is not None and not _is_str(payload["memo"]):
            raise ValidationFailure(400, "INVALID_FIELD")
    elif event_type_value == "MFS_CASHOUT":
        _validate_customer(payload["customer"])
        _require_str(payload, "account_id")
        amount = _require_int(payload, "amount")
        if amount <= 0:
            raise ValidationFailure(400, "INVALID_FIELD")
        _require_str(payload, "agent_id")
        _require_str(payload, "geo")
        if "memo" in payload and payload["memo"] is not None and not _is_str(payload["memo"]):
            raise ValidationFailure(400, "INVALID_FIELD")
    elif event_type_value == "CARD_TXN":
        _validate_customer(payload["customer"])
        _require_str(payload, "account_id")
        amount = _require_int(payload, "amount")
        if amount <= 0:
            raise ValidationFailure(400, "INVALID_FIELD")
        _require_str(payload, "card_id")
        _validate_merchant(payload["merchant"])
        _require_enum(payload, "entry_mode", ENTRY_MODES)
    elif event_type_value == "BILL_PAY":
        _validate_customer(payload["customer"])
        _require_str(payload, "account_id")
        amount = _require_int(payload, "amount")
        if amount <= 0:
            raise ValidationFailure(400, "INVALID_FIELD")
        _require_str(payload, "biller_category")
    elif event_type_value == "SALARY_CREDIT":
        _validate_customer(payload["customer"])
        _require_str(payload, "account_id")
        amount = _require_int(payload, "amount")
        if amount <= 0:
            raise ValidationFailure(400, "INVALID_FIELD")
        _require_str(payload, "source")
    elif event_type_value == "REMITTANCE_IN":
        _validate_customer(payload["customer"])
        _require_str(payload, "account_id")
        amount = _require_int(payload, "amount")
        if amount <= 0:
            raise ValidationFailure(400, "INVALID_FIELD")
        _require_str(payload, "source_country")
    elif event_type_value == "SESSION_START":
        if payload["seq"] != 1:
            raise ValidationFailure(400, "INVALID_FIELD")
        _validate_config(payload["config"])
    elif event_type_value == "RULES_UPDATE":
        if not isinstance(payload["rules"], dict):
            raise ValidationFailure(400, "INVALID_FIELD")

    return payload


def _validate_config(config: Any) -> None:
    """The session configuration (§7.7)."""
    if not isinstance(config, dict):
        raise ValidationFailure(400, "INVALID_FIELD")
    for name in ("night_start", "night_end"):
        if name in config and config[name] is not None:
            if not _is_str(config[name]) or parse_ts(config[name]) is None:
                raise ValidationFailure(400, "INVALID_FIELD")
    for name in ("hold_capacity_per_hour", "gap_timeout_ms"):
        if name in config and config[name] is not None:
            if not _is_int(config[name]):
                raise ValidationFailure(400, "INVALID_FIELD")
    if "accounts" in config and config["accounts"] is not None:
        accounts = config["accounts"]
        if not isinstance(accounts, list):
            raise ValidationFailure(400, "INVALID_FIELD")
        for account in accounts:
            if not isinstance(account, dict):
                raise ValidationFailure(400, "INVALID_FIELD")
            for name in ("account_id", "customer_id", "balance"):
                if name not in account:
                    raise ValidationFailure(400, "MISSING_FIELD")
            if not _is_str(account["account_id"]) or not _is_str(account["customer_id"]):
                raise ValidationFailure(400, "INVALID_FIELD")
            if not is_number(account["balance"]):
                raise ValidationFailure(400, "INVALID_FIELD")
    if "rules" in config and config["rules"] is not None:
        if not isinstance(config["rules"], dict):
            raise ValidationFailure(400, "INVALID_FIELD")


def check_accounts(session: Session, event: dict[str, Any]) -> None:
    """Verify that the event's account and payee are known (§8.4).

    * A money event's ``account_id`` must be in ``config.accounts``.
    * The ``counterparty.account_id`` of an **INTERNAL** transfer must also
      be in ``config.accounts`` - on an INTERNAL rail the payee is another
      A- account of the night.
    """
    if not session.accounts:
        return

    event_type_value = event.get("type")
    account_id = event.get("account_id")
    if event_type_value in MONEY_TYPES and account_id is not None:
        if account_id not in session.accounts:
            raise ValidationFailure(400, "UNKNOWN_ACCOUNT")

    if event_type_value == "TRANSFER" and event.get("rail") == "INTERNAL":
        counterparty = event.get("counterparty")
        if isinstance(counterparty, dict):
            target = counterparty.get("account_id")
            if target is not None and target not in session.accounts:
                raise ValidationFailure(400, "UNKNOWN_ACCOUNT")


# --------------------------------------------------------------------------
# The application
# --------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Build the FastAPI application."""
    app = FastAPI(title="RuetH", version="2.0.0")
    store = SessionStore()
    coordinators: dict[str, GapCoordinator] = {}
    app.state.store = store
    app.state.coordinators = coordinators

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(status_code=200, content={"status": "ok"})

    @app.post("/decide")
    async def decide(request: Request) -> JSONResponse:
        return await handle_event(request, store, coordinators)

    return app


app = create_app()


# --------------------------------------------------------------------------
# Event handling
# --------------------------------------------------------------------------


async def handle_event(
    request: Request,
    store: SessionStore,
    coordinators: dict[str, GapCoordinator],
) -> JSONResponse:
    """Handle one inbound event."""
    # --- Step 0: read and parse the raw body ----------------------------
    raw = await request.body()
    try:
        decoded = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return error(400, "MALFORMED_JSON")

    # --- Step 1: validate ------------------------------------------------
    try:
        event = validate_event(decoded)
    except ValidationFailure as failure:
        return error(failure.status, failure.code)

    session_id = event["session_id"]
    seq = event["seq"]

    # --- Step 2: session lookup -----------------------------------------
    # ``SESSION_START`` creates the session; every other event type needs
    # an existing session.
    session = store.get(session_id)
    if session is None:
        if event["type"] != "SESSION_START":
            return error(400, "UNKNOWN_SESSION")
        session = store.get_or_create(session_id)

    # --- Step 3: idempotency --------------------------------------------
    stored = session.idempotency.get(seq)
    if stored is not None:
        if strict_json_equal(session.idempotency_payloads.get(seq), event):
            # An exact duplicate replays the stored response verbatim.
            return JSONResponse(status_code=stored["status_code"], content=stored["body"])
        return error(409, "PAYLOAD_MISMATCH")

    # --- Step 4: account existence ---------------------------------------
    # §8.4: "An event that names an account the night does not have is
    # rejected with UNKNOWN_ACCOUNT.  It changes no state and does not
    # take its seq's turn."  The check therefore happens *before* the
    # coordinator takes the seq's turn - otherwise the rejected event
    # would still consume its slot in the night.
    #
    # The set of accounts is fixed by the SESSION_START config and never
    # changes afterwards, so checking here is equivalent to checking
    # inside the ordered pipeline.
    try:
        check_accounts(session, event)
    except ValidationFailure as failure:
        return error(failure.status, failure.code)

    # --- Step 5: ordering ------------------------------------------------
    coordinator = coordinators.get(session_id)
    if coordinator is None:
        gap_timeout = session.config.get("gap_timeout_ms", 1500)
        if not isinstance(gap_timeout, int):
            gap_timeout = 1500
        # The coordinator starts at the sequence the session has actually
        # reached, so that a session whose first events were already
        # processed does not wait for them again.
        coordinator = GapCoordinator(
            gap_timeout_ms=gap_timeout,
            next_expected_seq=session.next_expected_seq,
        )
        coordinators[session_id] = coordinator


    async def process(payload: dict[str, Any]) -> dict[str, Any]:
        return await process_event(payload, session)

    outcome = await coordinator.submit(seq, event, process)

    if isinstance(outcome, dict) and outcome.get("__stale__"):
        return error(409, "STALE_SEQ")
    if isinstance(outcome, dict) and outcome.get("__mismatch__"):
        return error(409, "PAYLOAD_MISMATCH")

    status_code = outcome.get("__status_code", 200)
    body = outcome.get("__body", outcome)
    return JSONResponse(status_code=status_code, content=body)


async def process_event(event: dict[str, Any], session: Session) -> dict[str, Any]:
    """Run the decision pipeline for one event.

    The returned dict carries ``__status_code``/``__body`` so that the
    coordinator can replay it verbatim for a duplicate.
    """
    seq = event["seq"]
    event_type_value = event["type"]

    if event_type_value == "SESSION_START":
        response = handle_session_start(session, event)
    elif event_type_value == "RULES_UPDATE":
        response = handle_rules_update(session, event)
    elif event_type_value == "ANALYST_VERDICT":
        response = handle_analyst_verdict(session, event)
    else:
        response = await handle_decision_event(session, event)

    # Every valid, non-duplicate event joins the history - even a decline.
    session.append_history(event)
    session.remember_first_seen(event)

    session.idempotency[seq] = {
        "status_code": response.get("__status_code", 200),
        "body": response.get("__body"),
    }
    session.idempotency_payloads[seq] = event
    if seq >= session.next_expected_seq:
        session.next_expected_seq = seq + 1
    return response


# --------------------------------------------------------------------------
# Control events
# --------------------------------------------------------------------------


def handle_session_start(session: Session, event: dict[str, Any]) -> dict[str, Any]:
    """Initialise the session's config and accounts.

    A ``SESSION_START`` carries its ruleset inside ``config.rules``.  When
    that ruleset fails to compile the response is ``422 COMPILATION_FAILED`` -
    but the night still exists with its config and accounts and *no* rules,
    so every event that reaches the rule engine gets the ruleset's default
    (Rule Language §1.8).
    """
    config = event.get("config")
    if not isinstance(config, dict):
        config = {}
    session.config = config

    # Seed the ledger with the opening balances of §7.7.
    ledger = Ledger(
        hold_capacity_limit=config.get("hold_capacity_per_hour", 3)
        if type(config.get("hold_capacity_per_hour")) is int
        else 3
    )
    accounts = config.get("accounts")
    account_ids: set[str] = set()
    if isinstance(accounts, list):
        for account in accounts:
            if isinstance(account, dict):
                account_id = account.get("account_id")
                if isinstance(account_id, str):
                    account_ids.add(account_id)
                    balance = account.get("balance")
                    if is_number(balance):
                        ledger.set_balance(account_id, balance)
    session.ledger = ledger
    session.accounts = account_ids

    rules = config.get("rules")
    def_dec = _default_decision(rules)
    def_rsn = _default_reason(rules)
    session.ruleset = Ruleset(
        rules=[],
        version=0,
        name="default",
        default_decision=def_dec,
        default_reason=def_rsn,
    )
    session.ruleset_by_name["default"] = session.ruleset

    if isinstance(rules, dict) and rules.get("rules"):
        try:
            compiled = compile_ruleset(rules)
        except CompilationError:
            return {"__status_code": 422, "__body": {"error": "COMPILATION_FAILED"}}
        session.ruleset = Ruleset(
            rules=compiled,
            version=1,
            name="live",
            default_decision=def_dec,
            default_reason=def_rsn,
        )
        session.ruleset_by_name["live"] = session.ruleset

    return {"__status_code": 200, "__body": dict(ACK_BODY)}


def _default_decision(ruleset: Any) -> str:
    """The ruleset's fallback decision (§1.2)."""
    default = ruleset.get("default") if isinstance(ruleset, dict) else None
    if isinstance(default, dict):
        decision = default.get("decision")
        if isinstance(decision, str) and decision in ("APPROVE", "HOLD", "DECLINE"):
            return decision
    return "APPROVE"


def _default_reason(ruleset: Any) -> str:
    """The ruleset's fallback reason (§1.2)."""
    default = ruleset.get("default") if isinstance(ruleset, dict) else None
    if isinstance(default, dict):
        reason = default.get("reason")
        if isinstance(reason, str) and reason != "":
            return reason
    return "NONE"


def handle_rules_update(session: Session, event: dict[str, Any]) -> dict[str, Any]:
    """Compile and install a new ruleset.

    A ruleset that cannot be compiled produces ``422 COMPILATION_FAILED``;
    the previous ruleset stays in force (Rule Language §1.8).
    """
    rules = event.get("rules")
    try:
        compiled = compile_ruleset(rules)
    except CompilationError:
        return {"__status_code": 422, "__body": {"error": "COMPILATION_FAILED"}}

    version = session.ruleset.version + 1
    session.ruleset = Ruleset(
        rules=compiled,
        version=version,
        name="live",
        default_decision=_default_decision(rules),
        default_reason=_default_reason(rules),
    )
    session.ruleset_by_name["live"] = session.ruleset

    return {"__status_code": 200, "__body": dict(ACK_BODY)}


def handle_analyst_verdict(session: Session, event: dict[str, Any]) -> dict[str, Any]:
    """Apply an analyst verdict to an earlier event of the same night.

    §10.4: the verdict names an earlier event by ``ref_seq``.  If the stored
    decision for that event was HOLD and the hold is still open, ``FRAUD``
    returns the reserved amount to the sender and ``LEGIT`` turns the
    reservation into a final debit - crediting the receiving account for an
    INTERNAL transfer.  In every other case the verdict has no money
    effect.

    A ``FRAUD`` verdict on a ``TRANSFER`` also marks its payee as a
    confirmed fraudster, whatever was decided about that transfer.
    """
    verdict = event["verdict"]
    ref_seq = event["ref_seq"]

    original = _find_event_by_seq(session, ref_seq)
    stored = session.idempotency.get(ref_seq)

    # A FRAUD verdict on a TRANSFER marks the payee as a fraudster, whatever
    # we decided about that transfer.
    if verdict == "FRAUD" and original is not None and original.get("type") == "TRANSFER":
        counterparty = original.get("counterparty")
        if isinstance(counterparty, dict):
            target = counterparty.get("account_id")
            if target is not None:
                session.confirmed_fraud_payees.add(target)

    # The verdict only has a money effect when the stored decision was HOLD
    # and the hold is still open.
    if stored is not None:
        body = stored.get("body") or {}
        if body.get("decision") == DECISION_HOLD:
            hold = session.ledger.get_hold(str(ref_seq))
            if hold is not None and not hold.resolved:
                session.ledger.resolve_hold(hold.event_id, verdict)
                if verdict == "FRAUD":
                    # Release the reservation back to the sender.
                    release_hold(session.ledger, hold)
                else:
                    # Capture it; an INTERNAL transfer credits the payee.
                    capture_hold(session.ledger, hold)

    return {"__status_code": 200, "__body": dict(ACK_BODY)}


def _find_event_by_seq(session: Session, seq: int) -> dict[str, Any] | None:
    for event in session.history:
        if event.get("seq") == seq:
            return event
    return None


# --------------------------------------------------------------------------
# Decision events
# --------------------------------------------------------------------------


async def handle_decision_event(session: Session, event: dict[str, Any]) -> dict[str, Any]:
    """Run the seven steps of Problem Statement §10.2 for one event."""
    event_type_value = event["type"]
    account_id = event.get("account_id")
    amount = event.get("amount")

    # --- Non-money events -------------------------------------------------
    # LOGIN, SIM_SWAP, DEVICE_CHANGE, PASSWORD_RESET, BENEFICIARY_ADD and
    # SESSION_END never move money and never reach the rule engine.
    if event_type_value not in MONEY_TYPES:
        return {"__status_code": 200, "__body": dict(ACK_BODY)}

    # --- Step 1: money coming in -----------------------------------------
    # Money coming in is always credited, even into a frozen account, and
    # no rule is consulted.
    if event_type_value in MONEY_IN_TYPES:
        session.ledger.credit(account_id, amount)
        body = {
            "decision": DECISION_APPROVE,
            "reason_codes": [REASON_NONE],
            "matched_rules": [],
            "actions": [],
            "balance_after": session.ledger.balance_of(account_id),
            "explanation": (
                f"{event_type_value} of {amount} credited to {account_id}. "
                "Money coming in is always credited, even into a frozen account."
            ),
        }
        return {"__status_code": 200, "__body": body}

    # --- Step 2: frozen account -------------------------------------------
    if account_id in session.frozen_accounts:
        body = {
            "decision": DECISION_DECLINE,
            "reason_codes": [REASON_ACCOUNT_FROZEN],
            "matched_rules": [],
            "actions": [],
            "balance_after": session.ledger.balance_of(account_id),
            "explanation": (
                f"Account {account_id} is frozen, so the {event_type_value} of {amount} was declined."
            ),
        }
        return {"__status_code": 200, "__body": body}

    # --- Step 3: funds ----------------------------------------------------
    if session.ledger.balance_of(account_id) < amount:
        body = {
            "decision": DECISION_DECLINE,
            "reason_codes": [REASON_INSUFFICIENT_FUNDS],
            "matched_rules": [],
            "actions": [],
            "balance_after": session.ledger.balance_of(account_id),
            "explanation": (
                f"The available balance of {account_id} is lower than {amount}, "
                "so the transaction was declined."
            ),
        }
        return {"__status_code": 200, "__body": body}

    # --- Step 4: the rule engine ------------------------------------------
    rules = session.ruleset.enabled_rules()
    evaluated_facts, facts = _resolve_facts(session, event, rules)

    result: EvaluationResult = evaluate_ruleset(rules, evaluated_facts)

    decision = result.decision
    reason_codes = result.reason_codes
    # §8.2: "matched_rules array Rule ids in evaluation order."
    matched = [match.rule_id for match in result.matched_rules]

    # The default ruleset decision applies when no rule matched (§1.2).
    if not result.matched_rules:
        decision = session.ruleset_default_decision()
        reason_codes = [session.ruleset_default_reason()]

    # --- Step 5: hold capacity ---------------------------------------------
    capacity_exceeded = False
    if decision == DECISION_HOLD:
        bucket = session.ledger.capacity_bucket_for(event)
        if not session.ledger.can_hold(bucket):
            # The decision becomes APPROVE and reason_codes becomes
            # ["HOLD_CAPACITY_EXCEEDED"].  matched_rules does not change.
            decision = DECISION_APPROVE
            reason_codes = [REASON_HOLD_CAPACITY_EXCEEDED]
            capacity_exceeded = True

    # --- Step 6: freeze ----------------------------------------------------
    actions: list[dict[str, Any]] = []
    if decision == DECISION_DECLINE and result.frozen:
        session.frozen_accounts.add(account_id)
        actions.append({"type": "FREEZE", "account_id": account_id})

    # --- Step 7: apply and store -------------------------------------------
    receiver = _receiver_for(session, event)
    is_internal = _is_internal(event)

    outcome = apply_transfer(
        session.ledger,
        event,
        amount,
        decision,
        reason_codes,
        receiver_account_id=receiver,
        is_internal=is_internal,
        facts=facts,
        matched_rules=matched,
    )


    body = {
        "decision": outcome.decision,
        "reason_codes": outcome.reason_codes,
        "matched_rules": matched,
        "actions": actions + list(result.actions),
        "balance_after": outcome.balance_after,
        "explanation": outcome.explanation,
        "facts": facts,
    }
    return {"__status_code": 200, "__body": body}


def _is_internal(event: dict[str, Any]) -> bool:
    """True when the event is an INTERNAL-rail transfer (§7.4)."""
    return event.get("type") == "TRANSFER" and event.get("rail") == "INTERNAL"


def _receiver_for(session: Session, event: dict[str, Any]) -> Any:
    """The account that receives the money, if any.

    An INTERNAL transfer's payee is another A- account of the night, so it
    is credited.  A transfer over any other rail goes to a payee at another
    bank, so the money leaves Byte City Bank and nothing is credited.
    """
    if not _is_internal(event):
        return None
    counterparty = event.get("counterparty")
    if isinstance(counterparty, dict):
        return counterparty.get("account_id")
    return None


# --------------------------------------------------------------------------
# Facts
# --------------------------------------------------------------------------


def _resolve_facts(
    session: Session,
    event: dict[str, Any],
    rules: list[Any],
) -> dict[str, Any]:
    """Compute every fact an enabled rule of the live ruleset reads.

    §8.2: "the value of every feature and every built-in fact that an
    enabled rule of the live ruleset reads, computed for this event, with
    null for a missing value."  Disabled rules' facts are not echoed, and
    neither are ``event.*`` fields.
    """
    features = referenced_features(rules)
    builtins = referenced_builtin_facts(rules)

    ctx = FeatureContext(current=event, history=session.history, session=session)

    facts: dict[str, Any] = {}

    # The facts are echoed in the order the rules read them, so that the
    # explanation reads in the same order as the rule text.
    evaluated: dict[str, Any] = {}
    for name in referenced_fact_order(rules):
        if name.startswith("event."):
            # Event fields are never echoed as facts (§8.2), but the rule
            # engine still has to see them: "the amount is more than 100"
            # is a condition on ``event.amount``.
            evaluated[name] = event_get(event, name[len("event.") :])
            continue
        if name == UNKNOWN_FACT:
            evaluated[name] = None
            continue
        if name in features:
            value = compute_feature(name, ctx)
            facts[name] = value
            evaluated[name] = value
        elif name in BUILTIN_FACT_SET:
            value = resolve_builtin_fact(name, ctx, session, event)
            facts[name] = value
            evaluated[name] = value
        else:
            evaluated[name] = None

    # The evaluator sees every fact the rules read; the response echoes
    # only the features and built-in facts (§8.2).
    return evaluated, facts
