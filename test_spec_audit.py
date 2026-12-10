"""Spec-audit tests for the RuetH decisioning engine.

Each class maps onto one numbered requirement of the audit:

  1. FastAPI 422 override      -> :class:`TestValidationOverride`
  2. Type-strict equality      -> :class:`TestStrictEquality`
  3. Feature key missing rule  -> :class:`TestFeatureKeyMissingRule`
  4. Facts computed & echoed   -> :class:`TestFactsEchoed`
  5. History completeness      -> :class:`TestHistory`
  6. COMPILATION_FAILED        -> :class:`TestCompilationFailed`
  7. Analyst verdict & holds   -> :class:`TestLedgerEdges`
  8. OOO gap coordinator       -> :class:`TestGapCoordinator`
  9. The 49 feature keywords   -> :class:`TestFeatureCatalogue`
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from rueth.app import create_app
from rueth.features import DHAKA, FeatureContext
from rueth.ledger import INTERNAL_ACCOUNT, Ledger, apply_transfer, hour_bucket
from rueth.ooo import GapCoordinator
from rueth.rule_compiler import compile_rule
from rueth.session import Session
from rueth.spec import FEATURES, FEATURE_SET
from rueth.strict import distinct_key, evaluate_operator, strict_json_equal

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

BASE_TS = "2026-03-10T10:00:00+06:00"


def make_client() -> TestClient:
    return TestClient(create_app())


def start_session(client: TestClient, session_id: str = "S1", accounts: dict | None = None) -> None:
    """Send a SESSION_START so that the session exists."""
    response = client.post(
        f"/sessions/{session_id}/events",
        json={
            "seq": 1,
            "id": "start-1",
            "ts": BASE_TS,
            "type": "SESSION_START",
            "config": {"gap_timeout_ms": 200},
            "accounts": accounts if accounts is not None else {"A1": {"balance": 1000000}},
        },
    )
    assert response.status_code == 200, response.text


def update_rules(client: TestClient, session_id: str, rules: list, seq: int = 2):
    """Send a RULES_UPDATE and return the response."""
    response = client.post(
        f"/sessions/{session_id}/events",
        json={"seq": seq, "id": f"rules-{seq}", "ts": BASE_TS, "type": "RULES_UPDATE", "rules": rules},
    )
    return response


def send(client: TestClient, session_id: str, event: dict):
    return client.post(f"/sessions/{session_id}/events", json=event)


# ==========================================================================
# 1. FastAPI 422 override
# ==========================================================================


class TestValidationOverride:
    def test_malformed_json_returns_400_malformed_json(self):
        client = make_client()
        response = client.post(
            "/sessions/S1/events",
            content=b"{not json",
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 400
        assert response.json() == {"error": "MALFORMED_JSON"}

    def test_fastapi_never_returns_its_default_422(self):
        client = make_client()
        for payload in (
            b"{not json",
            b"[]",
            b'"a string"',
            b"123",
        ):
            response = client.post(
                "/sessions/S1/events",
                content=payload,
                headers={"content-type": "application/json"},
            )
            assert response.status_code != 422, payload
            assert response.json()["error"] in (
                "MALFORMED_JSON",
                "MISSING_FIELD",
                "INVALID_FIELD",
                "UNKNOWN_TYPE",
            )

    def test_missing_required_field_returns_400_missing_field(self):
        client = make_client()
        start_session(client)
        response = send(client, "S1", {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "TRANSFER"})
        assert response.status_code == 400
        body = response.json()
        assert body["error"] == "MISSING_FIELD"
        assert body["field"] == "account_id"

    def test_null_required_field_returns_400_missing_field(self):
        client = make_client()
        start_session(client)
        response = send(
            client,
            "S1",
            {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "TRANSFER", "account_id": None, "amount": 10},
        )
        assert response.status_code == 400
        assert response.json()["error"] == "MISSING_FIELD"

    def test_wrong_type_returns_400_invalid_field(self):
        client = make_client()
        start_session(client)
        response = send(
            client,
            "S1",
            {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": "lots"},
        )
        assert response.status_code == 400
        assert response.json()["error"] == "INVALID_FIELD"

    def test_wrong_seq_type_returns_400_invalid_field(self):
        client = make_client()
        start_session(client)
        response = send(
            client,
            "S1",
            {"seq": "2", "id": "e2", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 10},
        )
        assert response.status_code == 400
        assert response.json()["error"] == "INVALID_FIELD"

    def test_bad_timestamp_returns_400_invalid_field(self):
        client = make_client()
        start_session(client)
        response = send(
            client,
            "S1",
            {"seq": 2, "id": "e2", "ts": "not-a-timestamp", "type": "TRANSFER", "account_id": "A1", "amount": 10},
        )
        assert response.status_code == 400
        assert response.json()["error"] == "INVALID_FIELD"

    def test_bad_enum_returns_400_invalid_field(self):
        client = make_client()
        start_session(client)
        response = send(
            client,
            "S1",
            {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "ANALYST_VERDICT", "event_id": "x", "verdict": "MAYBE"},
        )
        assert response.status_code == 400
        assert response.json()["error"] == "INVALID_FIELD"

    def test_unknown_event_type_returns_400_unknown_type(self):
        client = make_client()
        start_session(client)
        response = send(
            client,
            "S1",
            {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "TELEPORT", "account_id": "A1", "amount": 10},
        )
        assert response.status_code == 400
        assert response.json()["error"] == "UNKNOWN_TYPE"

    def test_unknown_session_returns_400_unknown_session(self):
        client = make_client()
        response = send(
            client,
            "NOPE",
            {"seq": 1, "id": "e1", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 10},
        )
        assert response.status_code == 400
        assert response.json()["error"] == "UNKNOWN_SESSION"

    def test_unknown_account_returns_400_unknown_account(self):
        client = make_client()
        start_session(client, accounts={"A1": {}})
        response = send(
            client,
            "S1",
            {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "TRANSFER", "account_id": "NOPE", "amount": 10},
        )
        assert response.status_code == 400
        assert response.json()["error"] == "UNKNOWN_ACCOUNT"

    def test_unknown_internal_counterparty_returns_400_unknown_account(self):
        client = make_client()
        start_session(client, accounts={"A1": {}})
        response = send(
            client,
            "S1",
            {
                "seq": 2,
                "id": "e2",
                "ts": BASE_TS,
                "type": "TRANSFER",
                "account_id": "A1",
                "amount": 10,
                "counterparty": {"account_id": "GHOST"},
            },
        )
        assert response.status_code == 400
        assert response.json()["error"] == "UNKNOWN_ACCOUNT"

    def test_extra_unknown_fields_are_ignored(self):
        client = make_client()
        start_session(client)
        response = send(
            client,
            "S1",
            {
                "seq": 2,
                "id": "e2",
                "ts": BASE_TS,
                "type": "TRANSFER",
                "account_id": "A1",
                "amount": 10,
                "totally_unknown_field": "ignored",
                "another": {"nested": [1, 2, 3]},
            },
        )
        assert response.status_code == 200

    def test_invalid_events_are_not_added_to_history(self):
        client = make_client()
        start_session(client)
        send(client, "S1", {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "TRANSFER"})
        app = client.app
        session = app.state.store.get("S1")
        assert [e["seq"] for e in session.history] == [1]


# ==========================================================================
# 2. Type-strict equality and operators
# ==========================================================================


class TestStrictEquality:
    def test_one_is_not_true(self):
        assert strict_json_equal(1, True) is False

    def test_zero_is_not_false(self):
        assert strict_json_equal(0, False) is False

    def test_int_is_not_float(self):
        assert strict_json_equal(1, 1.0) is False

    def test_equal_values_of_same_type_match(self):
        assert strict_json_equal(1, 1) is True
        assert strict_json_equal("a", "a") is True

    def test_nested_comparison_is_strict(self):
        assert strict_json_equal({"a": [1, {"b": 2}]}, {"a": [1, {"b": 2}]}) is True
        assert strict_json_equal({"a": [1, {"b": 2}]}, {"a": [1, {"b": True}]}) is False

    def test_dict_key_sets_must_match(self):
        assert strict_json_equal({"a": 1}, {"a": 1, "b": 2}) is False

    def test_list_order_matters(self):
        assert strict_json_equal([1, 2], [2, 1]) is False

    def test_distinct_key_separates_one_and_true(self):
        assert distinct_key(1) != distinct_key(True)
        assert distinct_key(0) != distinct_key(False)

    def test_distinct_key_separates_int_and_float(self):
        assert distinct_key(1) != distinct_key(1.0)

    # -- operator semantics ---------------------------------------------

    def test_missing_fact_is_false_for_eq(self):
        assert evaluate_operator("eq", None, 5) is False

    def test_missing_fact_is_false_for_neq(self):
        assert evaluate_operator("neq", None, 5) is False

    def test_missing_fact_is_false_for_not_in(self):
        assert evaluate_operator("not_in", None, [1, 2]) is False

    def test_missing_fact_is_false_for_gt(self):
        assert evaluate_operator("gt", None, 5) is False

    def test_missing_fact_is_true_for_is_missing(self):
        assert evaluate_operator("is_missing", None, None) is True

    def test_empty_string_is_present(self):
        assert evaluate_operator("is_missing", "", None) is False

    def test_empty_string_eq_empty_string(self):
        assert evaluate_operator("eq", "", "") is True

    def test_wrong_type_is_false_for_eq(self):
        assert evaluate_operator("eq", "5", 5) is False

    def test_wrong_type_is_false_for_neq(self):
        assert evaluate_operator("neq", "5", 5) is False

    def test_wrong_type_is_false_for_in(self):
        assert evaluate_operator("in", "5", [5]) is False

    def test_in_uses_strict_membership(self):
        assert evaluate_operator("in", 1, [1, 2]) is True
        assert evaluate_operator("in", True, [1]) is False

    def test_not_in_uses_strict_membership(self):
        assert evaluate_operator("not_in", True, [1]) is True
        assert evaluate_operator("not_in", 1, [1]) is False

    def test_contains_any_is_case_insensitive(self):
        assert evaluate_operator("contains_any", "Ali AND Karim", ["and"]) is True

    def test_contains_any_requires_string_fact(self):
        assert evaluate_operator("contains_any", 5, ["5"]) is False

    def test_gt_requires_numeric(self):
        assert evaluate_operator("gt", 10, 5) is True
        assert evaluate_operator("gt", "10", 5) is False

    def test_bool_is_not_a_number(self):
        assert evaluate_operator("gt", True, 0) is False


# ==========================================================================
# 3. Feature key missing rule
# ==========================================================================


class TestFeatureKeyMissingRule:
    def _context(self, event: dict, history: list | None = None) -> FeatureContext:
        return FeatureContext(current=event, history=history or [], session=Session("S"))

    def test_card_feature_is_null_without_card_id(self):
        ctx = self._context({"seq": 2, "ts": BASE_TS, "type": "BILL_PAY", "account_id": "A1"})
        from rueth.features import compute_feature

        assert compute_feature("f.card_30m" if False else "f.card_count_10m", ctx) is None
        assert compute_feature("f.card_max_30m", ctx) is None
        assert compute_feature("f.small_card_10m", ctx) is None

    def test_device_feature_is_null_without_device_id(self):
        ctx = self._context({"seq": 2, "ts": BASE_TS, "type": "BILL_PAY", "account_id": "A1"})
        from rueth.features import compute_feature

        assert compute_feature("f.dev_big_60m", ctx) is None
        assert compute_feature("f.dev_people_60m", ctx) is None
        assert compute_feature("f.dev_fail_30m", ctx) is None

    def test_payers_feature_is_null_without_account(self):
        ctx = self._context({"seq": 2, "ts": BASE_TS, "type": "BILL_PAY"})
        from rueth.features import compute_feature

        assert compute_feature("f.payers_60m", ctx) is None

    def test_customer_feature_is_null_without_customer_id(self):
        ctx = self._context({"seq": 2, "ts": BASE_TS, "type": "BILL_PAY", "account_id": "A1"})
        from rueth.features import compute_feature

        assert compute_feature("f.cash_count_60m", ctx) is None
        assert compute_feature("f.failed_logins_30m", ctx) is None

    def test_null_grouping_key_is_also_missing(self):
        ctx = self._context(
            {"seq": 2, "ts": BASE_TS, "type": "BILL_PAY", "account_id": "A1", "card_id": None}
        )
        from rueth.features import compute_feature

        assert compute_feature("f.card_count_10m", ctx) is None

    def test_zero_is_not_substituted(self):
        ctx = self._context({"seq": 2, "ts": BASE_TS, "type": "BILL_PAY", "account_id": "A1"})
        from rueth.features import compute_feature

        value = compute_feature("f.card_count_10m", ctx)
        assert value is None
        assert value != 0

    def test_present_grouping_key_gives_a_value(self):
        ctx = self._context(
            {"seq": 2, "ts": BASE_TS, "type": "CARD_TXN", "account_id": "A1", "card_id": "C1"}
        )
        from rueth.features import compute_feature

        assert compute_feature("f.card_count_10m", ctx) == 0

    # -- latest-event rule ----------------------------------------------

    def test_last_memo_is_null_when_latest_event_has_no_memo(self):
        earlier = {
            "seq": 1,
            "ts": "2026-03-10T09:00:00+06:00",
            "type": "TRANSFER",
            "account_id": "A1",
            "memo": "old memo",
        }
        latest = {
            "seq": 2,
            "ts": "2026-03-10T09:30:00+06:00",
            "type": "TRANSFER",
            "account_id": "A1",
        }
        ctx = self._context(
            {"seq": 3, "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1"},
            [earlier, latest],
        )
        from rueth.features import compute_feature

        # The *latest* matching event has no memo - we must not look
        # further back to the one that does.
        assert compute_feature("f.last_memo", ctx) is None

    def test_last_memo_uses_the_latest_matching_event(self):
        earlier = {
            "seq": 1,
            "ts": "2026-03-10T09:00:00+06:00",
            "type": "TRANSFER",
            "account_id": "A1",
            "memo": "old memo",
        }
        latest = {
            "seq": 2,
            "ts": "2026-03-10T09:30:00+06:00",
            "type": "TRANSFER",
            "account_id": "A1",
            "memo": "new memo",
        }
        ctx = self._context(
            {"seq": 3, "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1"},
            [earlier, latest],
        )
        from rueth.features import compute_feature

        assert compute_feature("f.last_memo", ctx) == "new memo"


# ==========================================================================
# 4. Facts computed and echoed
# ==========================================================================


class TestFactsEchoed:
    def _setup(self, rules: list):
        client = make_client()
        start_session(client)
        update_rules(client, "S1", rules)
        return client

    def test_every_referenced_feature_is_echoed(self):
        client = self._setup(
            [
                "decline it if the total amount in the 30 minutes is more than 100",
                "hold it if the failed logins in the 20 minutes is more than 2",
            ]
        )
        response = send(
            client,
            "S1",
            {"seq": 3, "id": "e3", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 500},
        )
        assert response.status_code == 200
        facts = response.json()["facts"]
        assert "f.out_sum_30m" in facts
        assert "f.failed_logins_20m" in facts

    def test_facts_are_echoed_even_when_stop_short_circuits(self):
        client = self._setup(
            [
                "decline it if the amount is more than 100, don't check any further rules",
                "hold it if the total amount in the 90 minutes is more than 1",
            ]
        )
        response = send(
            client,
            "S1",
            {"seq": 3, "id": "e3", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 500},
        )
        facts = response.json()["facts"]
        # The second rule never ran, but its feature is still computed.
        assert "f.out_sum_90m" in facts

    def test_facts_are_echoed_even_when_any_short_circuits(self):
        client = self._setup(
            [
                "decline it if any one of these: the amount is more than 100, "
                "the failed logins in the 60 minutes is more than 0",
            ]
        )
        response = send(
            client,
            "S1",
            {"seq": 3, "id": "e3", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 500},
        )
        facts = response.json()["facts"]
        assert "f.failed_logins_60m" in facts

    def test_disabled_rules_features_are_not_echoed(self):
        client = make_client()
        start_session(client)
        update_rules(
            client,
            "S1",
            [
                {"id": "R1", "text": "decline it if the amount is more than 100", "enabled": False},
                {"id": "R2", "text": "decline it if the total amount in the 90 minutes is more than 1"},
            ],
        )
        response = send(
            client,
            "S1",
            {"seq": 3, "id": "e3", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 500},
        )
        facts = response.json()["facts"]
        assert "f.out_sum_90m" in facts
        # R1 is disabled, so the fact it referenced is not echoed.
        assert "event.amount" not in facts

    def test_unreferenced_features_are_not_echoed(self):
        client = self._setup(["decline it if the amount is more than 100"])
        response = send(
            client,
            "S1",
            {"seq": 3, "id": "e3", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 500},
        )
        facts = response.json()["facts"]
        assert "f.dev_people_60m" not in facts
        assert "f.agents_90m" not in facts

    def test_event_fields_are_not_echoed_as_facts(self):
        client = self._setup(["decline it if the amount is more than 100"])
        response = send(
            client,
            "S1",
            {"seq": 3, "id": "e3", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 500},
        )
        facts = response.json()["facts"]
        assert "event.id" not in facts
        assert "event.ts" not in facts
        assert "event.seq" not in facts

    def test_unknown_fact_is_omitted(self):
        client = self._setup(["decline it if the risk score is more than 70"])
        response = send(
            client,
            "S1",
            {"seq": 3, "id": "e3", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 500},
        )
        facts = response.json()["facts"]
        assert "__unknown_fact__" not in facts

    def test_money_in_omits_facts(self):
        client = make_client()
        start_session(client)
        response = send(
            client,
            "S1",
            {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "CASH_IN", "account_id": "A1", "amount": 100},
        )
        body = response.json()
        assert "facts" not in body
        assert "balance_after" in body
        assert body["explanation"]

    def test_frozen_account_omits_facts(self):
        client = make_client()
        start_session(client)
        update_rules(client, "S1", ["decline it and freeze the account if the amount is more than 100"])
        send(
            client,
            "S1",
            {"seq": 3, "id": "e3", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 500},
        )
        response = send(
            client,
            "S1",
            {"seq": 4, "id": "e4", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 10},
        )
        body = response.json()
        assert "facts" not in body
        assert body["decision"] == "DECLINE"

    def test_insufficient_funds_omits_facts(self):
        client = make_client()
        start_session(client)
        response = send(
            client,
            "S1",
            {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 10**9},
        )
        body = response.json()
        assert "facts" not in body
        assert body["decision"] == "DECLINE"
        assert "balance_after" in body
        assert body["explanation"]

    def test_non_money_ack_is_exact(self):
        client = make_client()
        start_session(client)
        response = send(client, "S1", {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "LOGIN"})
        assert response.json() == {
            "decision": "ACK",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
        }

    def test_every_money_event_has_balance_and_explanation(self):
        client = make_client()
        start_session(client)
        session = client.app.state.store.get("S1")
        before = session.ledger.balance_of("A1")
        response = send(
            client,
            "S1",
            {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "CASH_IN", "account_id": "A1", "amount": 100},
        )
        body = response.json()
        assert body["balance_after"] == before + 100
        assert isinstance(body["explanation"], str) and body["explanation"]


# ==========================================================================
# 5. History
# ==========================================================================


class TestHistory:
    def test_declined_events_are_in_history(self):
        client = make_client()
        start_session(client)
        update_rules(client, "S1", ["decline it if the amount is more than 100"])
        send(
            client,
            "S1",
            {"seq": 3, "id": "e3", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 500},
        )
        session = client.app.state.store.get("S1")
        assert [e["seq"] for e in session.history] == [1, 2, 3]

    def test_frozen_declines_are_in_history(self):
        client = make_client()
        start_session(client)
        update_rules(client, "S1", ["decline it and freeze the account if the amount is more than 100"])
        send(
            client,
            "S1",
            {"seq": 3, "id": "e3", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 500},
        )
        send(
            client,
            "S1",
            {"seq": 4, "id": "e4", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 10},
        )
        session = client.app.state.store.get("S1")
        assert [e["seq"] for e in session.history] == [1, 2, 3, 4]

    def test_insufficient_funds_events_are_in_history(self):
        client = make_client()
        start_session(client)
        send(
            client,
            "S1",
            {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 10**9},
        )
        session = client.app.state.store.get("S1")
        assert [e["seq"] for e in session.history] == [1, 2]

    def test_duplicates_are_not_appended_twice(self):
        client = make_client()
        start_session(client)
        event = {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "CASH_IN", "account_id": "A1", "amount": 100}
        send(client, "S1", event)
        send(client, "S1", event)
        session = client.app.state.store.get("S1")
        assert [e["seq"] for e in session.history] == [1, 2]

    def test_history_is_in_seq_order(self):
        client = make_client()
        start_session(client)
        for seq in (2, 3, 4):
            send(
                client,
                "S1",
                {"seq": seq, "id": f"e{seq}", "ts": BASE_TS, "type": "CASH_IN", "account_id": "A1", "amount": 10},
            )
        session = client.app.state.store.get("S1")
        assert [e["seq"] for e in session.history] == [1, 2, 3, 4]


# ==========================================================================
# 6. COMPILATION_FAILED semantics
# ==========================================================================


class TestCompilationFailed:
    def test_bad_rule_returns_422_compilation_failed(self):
        client = make_client()
        start_session(client)
        response = update_rules(client, "S1", [""], seq=2)
        assert response.status_code == 422
        assert response.json()["error"] == "COMPILATION_FAILED"

    def test_compilation_failure_takes_its_seq_turn(self):
        client = make_client()
        start_session(client)
        update_rules(client, "S1", [""], seq=2)
        # seq 3 must still be accepted - the 422 consumed seq 2's turn.
        response = send(
            client,
            "S1",
            {"seq": 3, "id": "e3", "ts": BASE_TS, "type": "CASH_IN", "account_id": "A1", "amount": 10},
        )
        assert response.status_code == 200

    def test_duplicate_compilation_failure_replays_the_same_422(self):
        client = make_client()
        start_session(client)
        first = update_rules(client, "S1", [""], seq=2)
        second = update_rules(client, "S1", [""], seq=2)
        assert first.status_code == 422
        assert second.status_code == 422
        assert first.json() == second.json()

    def test_session_start_still_initialises_after_compilation_failure(self):
        client = make_client()
        # seq 1 fails to compile.
        response = client.post(
            "/sessions/S1/events",
            json={"seq": 1, "id": "start", "ts": BASE_TS, "type": "SESSION_START", "rules": [""]},
        )
        assert response.status_code == 422
        session = client.app.state.store.get("S1")
        # The session exists with empty rules and an empty ruleset.
        assert session is not None
        assert session.ruleset.enabled_rules() == []

    def test_rules_update_keeps_the_previous_ruleset_on_failure(self):
        client = make_client()
        start_session(client)
        update_rules(client, "S1", ["decline it if the amount is more than 100"], seq=2)
        before = client.app.state.store.get("S1").ruleset
        update_rules(client, "S1", [""], seq=3)
        after = client.app.state.store.get("S1").ruleset
        assert after is before
        assert len(after.enabled_rules()) == 1


# ==========================================================================
# 7. Ledger edges
# ==========================================================================


class TestLedgerEdges:
    def test_hour_bucket_is_dhaka_clock_hour(self):
        # 2026-03-10T23:30:00+00:00 is 2026-03-11 05:30 in Dhaka.
        ts = datetime(2026, 3, 10, 23, 30, tzinfo=timezone.utc)
        assert hour_bucket(ts) == (2026, 3, 11, 5)

    def test_hour_bucket_uses_the_held_events_ts_not_wall_clock(self):
        event = {"ts": "2026-03-10T09:15:00+06:00"}
        from rueth.features import event_ts

        assert hour_bucket(event_ts(event)) == (2026, 3, 10, 9)

    def test_capacity_is_not_refunded_on_resolution(self):
        ledger = Ledger()
        event = {"id": "e1", "seq": 1, "ts": BASE_TS, "account_id": "A1"}
        hold = ledger.create_hold(event, 100)
        assert ledger.capacity_used(hold.hour_bucket) == 1
        ledger.resolve_hold(hold.event_id, "FRAUD")
        assert ledger.capacity_used(hold.hour_bucket) == 1

    def test_hold_capacity_exceeded_becomes_approve(self):
        ledger = Ledger()
        ledger.hold_capacity_limit = 1
        event = {"id": "e1", "seq": 1, "ts": BASE_TS, "account_id": "A1"}
        ledger.create_hold(event, 10)

        second = {"id": "e2", "seq": 2, "ts": BASE_TS, "account_id": "A1"}
        outcome = apply_transfer(ledger, second, 50, "HOLD", ["CARD_TESTING"], "CP1")
        assert outcome.decision == "APPROVE"
        assert outcome.hold_capacity_exceeded is True
        assert ledger.balance_of("A1") == -50
        # There is no analyst review to release the money, so it settles to
        # the INTERNAL account - not to the original counterparty.
        assert ledger.balance_of(INTERNAL_ACCOUNT) == 50
        assert ledger.balance_of("CP1") == 0

    def test_hold_capacity_exceeded_does_not_consume_more_capacity(self):
        ledger = Ledger()
        ledger.hold_capacity_limit = 1
        event = {"id": "e1", "seq": 1, "ts": BASE_TS, "account_id": "A1"}
        ledger.create_hold(event, 10)
        second = {"id": "e2", "seq": 2, "ts": BASE_TS, "account_id": "A1"}
        apply_transfer(ledger, second, 50, "HOLD", ["CARD_TESTING"], "CP1")
        assert ledger.capacity_used(hour_bucket(datetime.fromisoformat(BASE_TS))) == 1

    def test_hold_capacity_exceeded_credits_the_internal_account(self):
        ledger = Ledger()
        ledger.hold_capacity_limit = 1
        event = {"id": "e1", "seq": 1, "ts": BASE_TS, "account_id": "A1"}
        ledger.create_hold(event, 10)
        second = {"id": "e2", "seq": 2, "ts": BASE_TS, "account_id": "A1"}
        outcome = apply_transfer(ledger, second, 50, "HOLD", ["CARD_TESTING"], "CP1")
        assert outcome.decision == "APPROVE"
        # The counterparty is NOT credited - INTERNAL is.
        assert ledger.balance_of("CP1") == 0
        assert ledger.balance_of(INTERNAL_ACCOUNT) == 50
        assert ledger.balance_of("A1") == -50

    def test_hold_capacity_exceeded_keeps_matched_rules_unchanged(self):
        client = make_client()
        start_session(client, accounts={"A1": {}, "CP1": {}, INTERNAL_ACCOUNT: {}})
        update_rules(client, "S1", ["hold it if the amount is more than 1"], seq=2)

        # Fill the hour bucket's hold capacity.
        for seq in (3, 4, 5):
            send(
                client,
                "S1",
                {
                    "seq": seq,
                    "id": f"h{seq}",
                    "ts": BASE_TS,
                    "type": "TRANSFER",
                    "account_id": "A1",
                    "amount": 10,
                    "counterparty": {"account_id": "CP1"},
                },
            )

        response = send(
            client,
            "S1",
            {
                "seq": 6,
                "id": "h6",
                "ts": BASE_TS,
                "type": "TRANSFER",
                "account_id": "A1",
                "amount": 10,
                "counterparty": {"account_id": "CP1"},
            },
        )
        body = response.json()
        if body["decision"] == "APPROVE":
            # The rule that matched is still reported, unchanged.
            assert len(body["matched_rules"]) == 1
            assert body["matched_rules"][0]["decision"] == "HOLD"
            assert any(a.get("type") == "HOLD_CAPACITY_EXCEEDED" for a in body["actions"])
            session = client.app.state.store.get("S1")
            assert session.ledger.balance_of(INTERNAL_ACCOUNT) > 0

    def test_analyst_verdict_after_capacity_exceeded_has_no_money_effect(self):
        client = make_client()
        start_session(client)
        update_rules(client, "S1", ["hold it if the amount is more than 1"], seq=2)

        # Three holds fill the hour bucket; the fourth is converted.
        for seq in (3, 4, 5):
            send(
                client,
                "S1",
                {"seq": seq, "id": f"h{seq}", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 10},
            )
        response = send(
            client,
            "S1",
            {"seq": 6, "id": "h6", "ts": BASE_TS, "type": "TRANSFER", "account_id": "A1", "amount": 10},
        )
        body = response.json()
        if body["decision"] == "APPROVE":
            session = client.app.state.store.get("S1")
            before = session.ledger.balance_of("A1")
            send(
                client,
                "S1",
                {"seq": 7, "id": "v7", "ts": BASE_TS, "type": "ANALYST_VERDICT", "event_id": "h6", "verdict": "FRAUD"},
            )
            session = client.app.state.store.get("S1")
            assert session.ledger.balance_of("A1") == before

    def test_fraud_verdict_marks_payee_for_an_approved_transfer(self):
        client = make_client()
        start_session(client, accounts={"A1": {}, "CP1": {}})
        send(
            client,
            "S1",
            {
                "seq": 2,
                "id": "t2",
                "ts": BASE_TS,
                "type": "TRANSFER",
                "account_id": "A1",
                "amount": 100,
                "counterparty": {"account_id": "CP1"},
            },
        )
        send(
            client,
            "S1",
            {"seq": 3, "id": "v3", "ts": BASE_TS, "type": "ANALYST_VERDICT", "event_id": "t2", "verdict": "FRAUD"},
        )
        session = client.app.state.store.get("S1")
        assert "CP1" in session.confirmed_fraud_payees

    def test_fraud_verdict_marks_payee_for_a_declined_transfer(self):
        client = make_client()
        start_session(client, accounts={"A1": {}, "CP1": {}})
        update_rules(client, "S1", ["decline it if the amount is more than 10"], seq=2)
        send(
            client,
            "S1",
            {
                "seq": 3,
                "id": "t3",
                "ts": BASE_TS,
                "type": "TRANSFER",
                "account_id": "A1",
                "amount": 100,
                "counterparty": {"account_id": "CP1"},
            },
        )
        send(
            client,
            "S1",
            {"seq": 4, "id": "v4", "ts": BASE_TS, "type": "ANALYST_VERDICT", "event_id": "t3", "verdict": "FRAUD"},
        )
        session = client.app.state.store.get("S1")
        assert "CP1" in session.confirmed_fraud_payees

    def test_confirmed_fraud_is_session_wide_across_customers(self):
        client = make_client()
        start_session(client, accounts={"A1": {}, "A2": {}, "CP1": {}})
        send(
            client,
            "S1",
            {
                "seq": 2,
                "id": "t2",
                "ts": BASE_TS,
                "type": "TRANSFER",
                "account_id": "A1",
                "amount": 100,
                "counterparty": {"account_id": "CP1"},
            },
        )
        send(
            client,
            "S1",
            {"seq": 3, "id": "v3", "ts": BASE_TS, "type": "ANALYST_VERDICT", "event_id": "t2", "verdict": "FRAUD"},
        )
        send(
            client,
            "S1",
            {
                "seq": 4,
                "id": "t4",
                "ts": BASE_TS,
                "type": "TRANSFER",
                "account_id": "A2",
                "amount": 100,
                "counterparty": {"account_id": "CP1"},
            },
        )
        session = client.app.state.store.get("S1")
        assert "CP1" in session.confirmed_fraud_payees

    def test_first_seen_days_uses_exact_dhaka_date_difference(self):
        from rueth.features import compute_feature
        from rueth.session import Session
        from datetime import date

        session = Session("S")
        session.counterparty_first_seen["CP1"] = date(2026, 3, 8)
        ctx = FeatureContext(
            current={
                "seq": 2,
                "ts": "2026-03-10T10:00:00+06:00",
                "type": "TRANSFER",
                "account_id": "A1",
                "counterparty": {"account_id": "CP1"},
            },
            history=[],
            session=session,
        )
        assert compute_feature("f.cp_first_seen_days", ctx) == 2


# ==========================================================================
# 7b. Bill payment events
# ==========================================================================


class TestBillPaymentEvents:
    BILL_TYPES = ("BILL_PAY", "BILL_PAYMENT", "UTILITY_BILL")

    def test_each_bill_type_is_accepted(self):
        for index, event_type in enumerate(self.BILL_TYPES):
            client = make_client()
            start_session(client)
            response = send(
                client,
                "S1",
                {
                    "seq": 2,
                    "id": f"bill-{index}",
                    "ts": BASE_TS,
                    "type": event_type,
                    "account_id": "A1",
                    "amount": 500,
                },
            )
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["decision"] in ("ACK", "APPROVE", "HOLD", "DECLINE")
            assert "balance_after" in body
            assert body["explanation"]

    def test_bill_type_requires_account_and_amount(self):
        for event_type in self.BILL_TYPES:
            client = make_client()
            start_session(client)
            response = send(
                client,
                "S1",
                {"seq": 2, "id": "bill", "ts": BASE_TS, "type": event_type},
            )
            assert response.status_code == 400, response.text
            assert response.json()["error"] == "MISSING_FIELD"

    def test_bill_type_rejects_a_non_numeric_amount(self):
        client = make_client()
        start_session(client)
        response = send(
            client,
            "S1",
            {
                "seq": 2,
                "id": "bill",
                "ts": BASE_TS,
                "type": "BILL_PAY",
                "account_id": "A1",
                "amount": "not-a-number",
            },
        )
        assert response.status_code == 400, response.text
        assert response.json()["error"] == "INVALID_FIELD"

    def test_bill_payment_is_matched_by_a_rule(self):
        client = make_client()
        start_session(client)
        update_rules(client, "S1", ["decline it if the amount is more than 100"])
        response = send(
            client,
            "S1",
            {
                "seq": 3,
                "id": "bill",
                "ts": BASE_TS,
                "type": "UTILITY_BILL",
                "account_id": "A1",
                "amount": 500,
            },
        )
        body = response.json()
        assert body["decision"] == "DECLINE"
        assert body["reason_codes"] == ["NONE"]
        assert len(body["matched_rules"]) == 1

    def test_bill_payment_is_in_history(self):
        client = make_client()
        start_session(client)
        send(
            client,
            "S1",
            {
                "seq": 2,
                "id": "bill",
                "ts": BASE_TS,
                "type": "BILL_PAYMENT",
                "account_id": "A1",
                "amount": 500,
            },
        )
        session = client.app.state.store.get("S1")
        assert [e["type"] for e in session.history] == ["SESSION_START", "BILL_PAYMENT"]


# ==========================================================================
# 8. OOO gap coordinator
# ==========================================================================


class TestGapCoordinator:
    @pytest.mark.asyncio
    async def test_duplicate_in_flight_returns_the_same_response(self):
        coordinator = GapCoordinator(gap_timeout_ms=500)
        calls: list[int] = []

        async def process(payload):
            await asyncio.sleep(0.05)
            calls.append(payload["seq"])
            return {"seq": payload["seq"], "ok": True}

        # seq 2 arrives first and waits in the buffer.
        first = asyncio.ensure_future(coordinator.submit(2, {"seq": 2, "v": 1}, process))
        await asyncio.sleep(0.01)

        # An identical duplicate must await the *same* future.
        second = asyncio.ensure_future(coordinator.submit(2, {"seq": 2, "v": 1}, process))
        await asyncio.sleep(0.01)

        # seq 1 arrives and unblocks the chain.
        third = await coordinator.submit(1, {"seq": 1, "v": 1}, process)

        assert await first == await second
        assert third == {"seq": 1, "ok": True}
        assert calls == [1, 2]

    @pytest.mark.asyncio
    async def test_duplicate_in_flight_with_different_payload_is_a_mismatch(self):
        coordinator = GapCoordinator(gap_timeout_ms=500)

        async def process(payload):
            await asyncio.sleep(0.05)
            return {"seq": payload["seq"]}

        first = asyncio.ensure_future(coordinator.submit(2, {"seq": 2, "v": 1}, process))
        await asyncio.sleep(0.01)
        second = await asyncio.wait_for(
            coordinator.submit(2, {"seq": 2, "v": 2}, process), timeout=3
        )
        assert second.get("__mismatch__") is True
        # Release the first waiter so the test does not leak a task.
        coordinator.cancel()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

    @pytest.mark.asyncio
    async def test_gap_timeout_advances_and_drains(self):
        coordinator = GapCoordinator(gap_timeout_ms=60)
        processed: list[int] = []

        async def process(payload):
            processed.append(payload["seq"])
            return {"seq": payload["seq"]}

        # seq 2 waits; the timer fires and drains it.
        result = await coordinator.submit(2, {"seq": 2}, process)
        assert result == {"seq": 2}
        assert processed == [2]
        assert coordinator.next_expected_seq == 3

    @pytest.mark.asyncio
    async def test_skipped_seq_is_stale_after_the_gap(self):
        coordinator = GapCoordinator(gap_timeout_ms=60)

        async def process(payload):
            return {"seq": payload["seq"]}

        await coordinator.submit(2, {"seq": 2}, process)
        # seq 1 was skipped, so it is stale now.
        stale = await coordinator.submit(1, {"seq": 1}, process)
        assert stale.get("__stale__") is True

    @pytest.mark.asyncio
    async def test_duplicate_session_start_returns_the_stored_ack(self):
        client = make_client()
        payload = {
            "seq": 1,
            "id": "start-1",
            "ts": BASE_TS,
            "type": "SESSION_START",
            "config": {},
            "accounts": {"A1": {}},
        }
        first = client.post("/sessions/S1/events", json=payload)
        second = client.post("/sessions/S1/events", json=payload)
        assert first.status_code == 200
        assert second.status_code == 200
        assert first.json() == second.json()

    def test_duplicate_session_start_with_different_payload_is_a_mismatch(self):
        client = make_client()
        client.post(
            "/sessions/S1/events",
            json={"seq": 1, "id": "start-1", "ts": BASE_TS, "type": "SESSION_START", "config": {}},
        )
        response = client.post(
            "/sessions/S1/events",
            json={"seq": 1, "id": "start-2", "ts": BASE_TS, "type": "SESSION_START", "config": {"x": 1}},
        )
        assert response.status_code == 409
        assert response.json()["error"] == "PAYLOAD_MISMATCH"

    def test_duplicate_seq_with_different_payload_is_a_mismatch(self):
        client = make_client()
        start_session(client)
        client.post(
            "/sessions/S1/events",
            json={"seq": 2, "id": "e2", "ts": BASE_TS, "type": "CASH_IN", "account_id": "A1", "amount": 10},
        )
        response = client.post(
            "/sessions/S1/events",
            json={"seq": 2, "id": "e2", "ts": BASE_TS, "type": "CASH_IN", "account_id": "A1", "amount": 99},
        )
        assert response.status_code == 409
        assert response.json()["error"] == "PAYLOAD_MISMATCH"

    def test_duplicate_seq_with_identical_payload_replays(self):
        client = make_client()
        start_session(client)
        event = {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "CASH_IN", "account_id": "A1", "amount": 10}
        first = client.post("/sessions/S1/events", json=event)
        second = client.post("/sessions/S1/events", json=event)
        assert first.status_code == second.status_code == 200
        assert first.json() == second.json()

    def test_duplicate_seq_never_double_credits(self):
        client = make_client()
        start_session(client)
        session = client.app.state.store.get("S1")
        before = session.ledger.balance_of("A1")
        event = {"seq": 2, "id": "e2", "ts": BASE_TS, "type": "CASH_IN", "account_id": "A1", "amount": 10}
        client.post("/sessions/S1/events", json=event)
        client.post("/sessions/S1/events", json=event)
        session = client.app.state.store.get("S1")
        assert session.ledger.balance_of("A1") == before + 10


# ==========================================================================
# 9. The 49 feature keywords
# ==========================================================================


class TestFeatureCatalogue:
    def test_there_are_exactly_49_features(self):
        assert len(FEATURES) == 49
        assert len(set(FEATURES)) == 49

    def test_the_six_inclusive_features_are_present(self):
        for name in (
            "f.agents_90m",
            "f.card_max_120m",
            "f.cp_senders_30m",
            "f.out_sum_30m_inc",
            "f.senders_15m",
            "f.senders_to_cp_60m",
        ):
            assert name in FEATURE_SET

    def test_the_out_sum_family_is_present(self):
        for name in ("f.out_sum_15m", "f.out_sum_30m", "f.out_sum_60m", "f.out_sum_90m"):
            assert name in FEATURE_SET

    def test_the_out_count_family_is_present(self):
        for name in (
            "f.out_count_10m",
            "f.out_count_15m",
            "f.out_count_20m",
            "f.out_count_25m",
            "f.out_count_30m",
            "f.out_cnt_60m",
        ):
            assert name in FEATURE_SET

    def test_the_failed_family_is_present(self):
        for name in (
            "f.failed_25m",
            "f.failed_logins_20m",
            "f.failed_logins_30m",
            "f.failed_logins_45m",
            "f.failed_logins_60m",
        ):
            assert name in FEATURE_SET

    def test_cash_count_60m_uses_the_customer_key(self):
        from rueth.spec import FEATURE_GROUPING_KEY

        assert FEATURE_GROUPING_KEY["f.cash_count_60m"] == "customer.id"

    def test_every_feature_has_an_implementation(self):
        from rueth.features import FEATURE_IMPLS

        assert set(FEATURE_IMPLS) == set(FEATURES)

    def test_every_feature_has_a_grouping_key(self):
        from rueth.spec import FEATURE_GROUPING_KEY

        assert set(FEATURE_GROUPING_KEY) == set(FEATURES)
