"""Night 0 replay and full API-contract audit.

This module is the executable form of the two specification PDFs:

  * ``Night_Watch_Problem_Statement.pdf`` - §5 (API contract), §7 (request
    schema), §8 (response schema), §10 (bank mechanics).
  * ``Night_Watch_Rule_Language.pdf`` - §2 (the keyword table).

It contains three groups of tests:

  1. **Night 0 replay** - every delivery of ``Night_Watch_Night_0.json`` is
     replayed against a real HTTP server, with the out-of-order wave
     ``[4, 3]`` sent concurrently (seq 4 first, seq 3 thirty milliseconds
     later), exactly as the grader does.  Every graded field is compared
     for exact equality.

  2. **The INTERNAL transfer mechanics** - §10.1, §10.4 and §10.5: an
     approved INTERNAL transfer credits the receiving A- account
     immediately, a held one only after a ``LEGIT`` verdict, a ``FRAUD``
     verdict refunds the sender and marks the payee as a fraudster, and a
     hold downgraded to an approval settles at once.

  3. **The contract audit** - all 15 event types, all 9 error codes and
     the exact ``GET /health`` body.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from rueth.app import create_app

# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

SPEC_DIR = Path(__file__).resolve().parent / "spec"
NIGHT_0_PATH = SPEC_DIR / "Night_Watch_Night_0.json"

BASE_TS = "2026-03-10T10:00:00+06:00"

#: The graded fields of a response (Problem Statement §11).
GRADED_FIELDS = ("decision", "reason_codes", "matched_rules", "actions", "balance_after", "facts")


@pytest.fixture(scope="module")
def night_0() -> dict[str, Any]:
    """The Night 0 file, loaded straight from disk."""
    if not NIGHT_0_PATH.exists():
        pytest.skip(f"Night 0 file not found at {NIGHT_0_PATH}")
    return json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def live_server():
    """A real uvicorn server, so the tests go over real HTTP."""
    config = uvicorn.Config(
        create_app(),
        host="127.0.0.1",
        port=8799,
        log_level="error",
        lifespan="off",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 15
    while time.time() < deadline and not server.started:
        time.sleep(0.05)
    if not server.started:
        pytest.fail("the test server did not start")

    yield f"http://127.0.0.1:8799"

    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture
def client(live_server: str):
    """A fresh HTTP client against a fresh application."""
    return httpx.Client(base_url=live_server, timeout=8.0)


def night_events(night_0: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """The Night 0 deliveries, keyed by ``seq``."""
    return {d["event"]["seq"]: d for d in night_0["deliveries"]}


# --------------------------------------------------------------------------
# Builders for synthetic events
# --------------------------------------------------------------------------


def customer(customer_id: str = "C-1") -> dict[str, Any]:
    return {
        "id": customer_id,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 1460,
        "last_active_days": 1,
        "avg_monthly_out": 30000,
        "home_geo": "Rajshahi",
    }


def session_start(
    session_id: str,
    accounts: list[dict[str, Any]] | None = None,
    rules: list[dict[str, Any]] | None = None,
    hold_capacity: int = 5,
    gap_timeout_ms: int = 1500,
    ts: str = BASE_TS,
) -> dict[str, Any]:
    """A SESSION_START event (§7.7)."""
    if accounts is None:
        accounts = [{"account_id": "A-1", "customer_id": "C-1", "balance": 100000}]
    return {
        "session_id": session_id,
        "seq": 1,
        "received_at": ts,
        "ts": ts,
        "type": "SESSION_START",
        "config": {
            "night_start": ts,
            "night_end": ts,
            "hold_capacity_per_hour": hold_capacity,
            "gap_timeout_ms": gap_timeout_ms,
            "accounts": accounts,
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules if rules is not None else [],
            },
        },
    }


def transfer(
    session_id: str,
    seq: int,
    amount: int,
    rail: str = "NPSB",
    account_id: str = "A-1",
    counterparty: str = "X-1",
    first_seen: str | None = None,
    ts: str = BASE_TS,
    memo: str | None = None,
) -> dict[str, Any]:
    """A TRANSFER event (§7.3, §7.4)."""
    event: dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "received_at": ts,
        "ts": ts,
        "type": "TRANSFER",
        "customer": customer(),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": counterparty,
            "bank": "Eastern Bank",
            "name": "Rakib Traders",
            "first_seen": first_seen,
        },
    }
    if memo is not None:
        event["memo"] = memo
    return event


def analyst_verdict(session_id: str, seq: int, ref_seq: int, verdict: str, ts: str = BASE_TS) -> dict[str, Any]:
    """An ANALYST_VERDICT event (§7.3)."""
    return {
        "session_id": session_id,
        "seq": seq,
        "received_at": ts,
        "ts": ts,
        "type": "ANALYST_VERDICT",
        "ref_seq": ref_seq,
        "verdict": verdict,
    }


def withdrawal(
    session_id: str,
    seq: int,
    amount: int,
    account_id: str = "A-2",
    ts: str = BASE_TS,
) -> dict[str, Any]:
    """A BILL_PAY from *account_id*, used to prove a balance really moved."""
    return {
        "session_id": session_id,
        "seq": seq,
        "received_at": ts,
        "ts": ts,
        "type": "BILL_PAY",
        "customer": customer("C-2"),
        "account_id": account_id,
        "amount": amount,
        "biller_category": "ELECTRICITY",
    }


def start_session(client: httpx.Client, session_id: str, **kwargs: Any) -> httpx.Response:
    """Send a SESSION_START and return the response."""
    return client.post("/decide", json=session_start(session_id, **kwargs))


# ==========================================================================
# 1. Night 0 replay
# ==========================================================================


class TestNight0Replay:
    """Every delivery of Night 0, replayed exactly as the grader does."""

    def test_the_night_file_is_the_expected_one(self, night_0: dict[str, Any]):
        """Sanity check on the fixture itself."""
        assert night_0["night"] == "P-03"
        assert night_0["path"] == "main"
        assert night_0["waves"] == [{"kind": "ooo", "order": [4, 3]}]
        assert len(night_0["deliveries"]) == 7

    def test_every_delivery_matches_exactly(self, live_server: str, night_0: dict[str, Any]):
        """Replay the whole night over real HTTP and compare every field.

        The out-of-order wave ``[4, 3]`` is sent concurrently - seq 4
        first, seq 3 thirty milliseconds later - exactly as the grader
        does, so that both are in flight at the same time.
        """
        events = night_events(night_0)

        async def replay() -> None:
            async with httpx.AsyncClient(base_url=live_server, timeout=8.0) as client:
                # seq 1 and seq 2, in order.
                for seq in (1, 2):
                    response = await client.post("/decide", json=events[seq]["event"])
                    assert response.status_code == events[seq]["status"], (
                        f"seq {seq}: status {response.status_code} != {events[seq]['status']}"
                    )
                    assert response.json() == events[seq]["body"], f"seq {seq} body"

                # The out-of-order wave: 4 first, then 3 thirty ms later,
                # both in flight together.
                async def send(seq: int) -> httpx.Response:
                    return await client.post("/decide", json=events[seq]["event"])

                async def send_late() -> httpx.Response:
                    await asyncio.sleep(0.03)
                    return await send(3)

                response_4, response_3 = await asyncio.gather(send(4), send_late())

                for seq, response in ((4, response_4), (3, response_3)):
                    expected = events[seq]
                    assert response.status_code == expected["status"], (
                        f"seq {seq}: status {response.status_code} != {expected['status']}"
                    )
                    body = response.json()
                    for field in GRADED_FIELDS:
                        if field not in expected["body"]:
                            continue
                        assert body.get(field) == expected["body"][field], (
                            f"seq {seq}: {field} was {body.get(field)!r}, "
                            f"expected {expected['body'][field]!r}"
                        )

                # The rest of the night, in order.
                for seq in (5, 6, 7):
                    expected = events[seq]
                    response = await client.post("/decide", json=events[seq]["event"])
                    assert response.status_code == expected["status"], (
                        f"seq {seq}: status {response.status_code} != {expected['status']}"
                    )
                    body = response.json()
                    for field in GRADED_FIELDS:
                        if field not in expected["body"]:
                            continue
                        assert body.get(field) == expected["body"][field], (
                            f"seq {seq}: {field} was {body.get(field)!r}, "
                            f"expected {expected['body'][field]!r}"
                        )

        asyncio.run(replay())

    def test_money_events_carry_an_explanation_and_acks_do_not(
        self, live_server: str, night_0: dict[str, Any]
    ):
        """§8.2: the explanation is required on money events and absent on ACKs."""
        events = night_events(night_0)

        async def replay() -> None:
            async with httpx.AsyncClient(base_url=live_server, timeout=8.0) as client:
                for seq in (1, 2):
                    await client.post("/decide", json=events[seq]["event"])

                async def send(seq: int) -> httpx.Response:
                    return await client.post("/decide", json=events[seq]["event"])

                async def send_late() -> httpx.Response:
                    await asyncio.sleep(0.03)
                    return await send(3)

                await asyncio.gather(send(4), send_late())

                for seq in (5, 6, 7):
                    response = await client.post("/decide", json=events[seq]["event"])
                    body = response.json()
                    if body["decision"] == "ACK":
                        assert "explanation" not in body, f"seq {seq}: ACK carried an explanation"
                    else:
                        assert isinstance(body.get("explanation"), str), f"seq {seq}"
                        assert body["explanation"].strip(), f"seq {seq}: empty explanation"

        asyncio.run(replay())

    def test_the_ack_body_is_exact(self, live_server: str, night_0: dict[str, Any]):
        """§8.2: the correct response to a non-money event is exactly this."""
        events = night_events(night_0)
        expected_ack = {
            "decision": "ACK",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
        }
        assert events[1]["body"] == expected_ack
        assert events[2]["body"] == expected_ack
        assert events[7]["body"] == expected_ack


# ==========================================================================
# 2. INTERNAL transfer mechanics (§7.4, §10.1, §10.4, §10.5)
# ==========================================================================


class TestInternalTransferMechanics:
    """INTERNAL is a *rail*, not an account."""

    ACCOUNTS = [
        {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
        {"account_id": "A-2", "customer_id": "C-2", "balance": 0},
    ]

    def test_an_approved_internal_transfer_credits_the_receiver_at_once(self, client: httpx.Client):
        """§10.1: an approved INTERNAL transfer credits the A- account at once."""
        start_session(client, "S-INT-1", accounts=self.ACCOUNTS)

        response = client.post("/decide", json=transfer("S-INT-1", 2, 25000, rail="INTERNAL", counterparty="A-2"))
        assert response.status_code == 200
        body = response.json()
        assert body["decision"] == "APPROVE"
        assert body["balance_after"] == 75000

        # A withdrawal from A-2 proves the money really arrived.
        response = client.post("/decide", json=withdrawal("S-INT-1", 3, 5000, account_id="A-2"))
        assert response.status_code == 200
        assert response.json()["decision"] == "APPROVE", "A-2 had no money to withdraw"

    def test_a_held_internal_transfer_does_not_credit_the_receiver(self, client: httpx.Client):
        """§10.1: a held INTERNAL transfer credits the receiver only after LEGIT."""
        rules = [
            {
                "id": "R-HOLD",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is more than 20000, hold it for the analysts with no fraud "
                "reason, and keep checking the rest.",
            }
        ]
        start_session(client, "S-INT-2", accounts=self.ACCOUNTS, rules=rules)

        response = client.post("/decide", json=transfer("S-INT-2", 2, 25000, rail="INTERNAL", counterparty="A-2"))
        assert response.status_code == 200
        body = response.json()
        assert body["decision"] == "HOLD"
        # The amount is reserved, so the sender's available balance drops.
        assert body["balance_after"] == 75000

        # A-2 has no money yet: a withdrawal is declined.
        response = client.post("/decide", json=withdrawal("S-INT-2", 3, 5000, account_id="A-2"))
        assert response.status_code == 200
        assert response.json()["decision"] == "DECLINE"
        assert response.json()["reason_codes"] == ["INSUFFICIENT_FUNDS"]

        # The analysts say LEGIT: the receiver is credited now.
        response = client.post("/decide", json=analyst_verdict("S-INT-2", 4, 2, "LEGIT"))
        assert response.status_code == 200
        assert response.json()["decision"] == "ACK"

        # Now the withdrawal succeeds.
        response = client.post("/decide", json=withdrawal("S-INT-2", 5, 5000, account_id="A-2"))
        assert response.status_code == 200
        assert response.json()["decision"] == "APPROVE", "A-2 still had no money after LEGIT"

    def test_a_fraud_verdict_refunds_the_sender_and_marks_the_payee(self, client: httpx.Client):
        """§10.4: FRAUD releases the reservation and confirms the payee as a fraudster."""
        rules = [
            {
                "id": "R-HOLD",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is more than 20000, hold it for the analysts with no fraud "
                "reason, and keep checking the rest.",
            }
        ]
        start_session(client, "S-INT-3", accounts=self.ACCOUNTS, rules=rules)

        response = client.post("/decide", json=transfer("S-INT-3", 2, 25000, rail="INTERNAL", counterparty="A-2"))
        assert response.json()["decision"] == "HOLD"
        assert response.json()["balance_after"] == 75000

        response = client.post("/decide", json=analyst_verdict("S-INT-3", 3, 2, "FRAUD"))
        assert response.status_code == 200

        # The sender is refunded.
        response = client.post("/decide", json=withdrawal("S-INT-3", 4, 90000, account_id="A-1"))
        assert response.status_code == 200
        assert response.json()["decision"] == "APPROVE", "the sender was not refunded"
        assert response.json()["balance_after"] == 100000

        # A-2 was never credited.
        response = client.post("/decide", json=withdrawal("S-INT-3", 5, 100, account_id="A-2"))
        assert response.json()["decision"] == "DECLINE"
        assert response.json()["reason_codes"] == ["INSUFFICIENT_FUNDS"]

    def test_the_payee_is_confirmed_as_a_fraudster_after_a_fraud_verdict(self, client: httpx.Client):
        """§10.4: counterparty.confirmed_fraud is true for every later transfer to it."""
        rules = [
            {
                "id": "R-FRAUD",
                "priority": 10,
                "enabled": True,
                "text": "If the payee is confirmed as a fraudster, decline it as card testing, "
                "and don't check any further rules.",
            }
        ]
        start_session(client, "S-INT-4", accounts=self.ACCOUNTS, rules=rules)

        # A transfer that is approved, then a FRAUD verdict on it.
        response = client.post("/decide", json=transfer("S-INT-4", 2, 100, rail="NPSB", counterparty="X-9"))
        assert response.json()["decision"] == "APPROVE"

        response = client.post("/decide", json=analyst_verdict("S-INT-4", 3, 2, "FRAUD"))
        assert response.status_code == 200

        # The next transfer to the same payee is declined.
        response = client.post("/decide", json=transfer("S-INT-4", 4, 100, rail="NPSB", counterparty="X-9"))
        body = response.json()
        assert body["decision"] == "DECLINE"
        assert body["reason_codes"] == ["CARD_TESTING"]
        assert body["matched_rules"] == ["R-FRAUD"]

    def test_a_hold_downgraded_to_an_approval_credits_at_once(self, client: httpx.Client):
        """§10.2 step 5: a HOLD beyond the capacity becomes an APPROVE and settles."""
        rules = [
            {
                "id": "R-HOLD",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is more than 20000, hold it for the analysts with no fraud "
                "reason, and keep checking the rest.",
            }
        ]
        start_session(client, "S-INT-5", accounts=self.ACCOUNTS, rules=rules, hold_capacity=1)

        # The first hold uses the hour's only slot.
        response = client.post("/decide", json=transfer("S-INT-5", 2, 25000, rail="NPSB", counterparty="X-1"))
        assert response.json()["decision"] == "HOLD"

        # The second hold is downgraded to an approval, and the INTERNAL
        # receiver is credited immediately.
        response = client.post("/decide", json=transfer("S-INT-5", 3, 25000, rail="INTERNAL", counterparty="A-2"))
        body = response.json()
        assert body["decision"] == "APPROVE"
        assert body["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        assert any(action.get("type") == "HOLD_CAPACITY_EXCEEDED" for action in body["actions"])
        # The matched rule is unchanged by the conversion.
        assert body["matched_rules"] == ["R-HOLD"]

        # A-2 really got the money.
        response = client.post("/decide", json=withdrawal("S-INT-5", 4, 5000, account_id="A-2"))
        assert response.json()["decision"] == "APPROVE", "A-2 was not credited after the downgrade"

        # A later verdict on the converted hold has no money effect.
        response = client.post("/decide", json=analyst_verdict("S-INT-5", 5, 3, "FRAUD"))
        assert response.status_code == 200
        assert response.json()["decision"] == "ACK"

        response = client.post("/decide", json=withdrawal("S-INT-5", 6, 20000, account_id="A-1"))
        assert response.json()["decision"] == "APPROVE", "the sender was debited twice"

    def test_an_internal_transfer_to_an_unknown_account_is_rejected(self, client: httpx.Client):
        """§8.4: the counterparty of an INTERNAL transfer must be in config.accounts."""
        start_session(client, "S-INT-6", accounts=self.ACCOUNTS)

        response = client.post(
            "/decide", json=transfer("S-INT-6", 2, 1000, rail="INTERNAL", counterparty="A-999")
        )
        assert response.status_code == 400
        assert response.json() == {"error": "UNKNOWN_ACCOUNT"}

    def test_a_rejected_internal_transfer_changes_no_state(self, client: httpx.Client):
        """§8.4: an invalid event changes no state and does not take its seq's turn."""
        start_session(client, "S-INT-7", accounts=self.ACCOUNTS)

        response = client.post(
            "/decide", json=transfer("S-INT-7", 2, 1000, rail="INTERNAL", counterparty="A-999")
        )
        assert response.status_code == 400

        # The same seq, now valid, is accepted - the invalid one did not
        # take the seq's turn.
        response = client.post(
            "/decide", json=transfer("S-INT-7", 2, 1000, rail="INTERNAL", counterparty="A-2")
        )
        assert response.status_code == 200
        assert response.json()["decision"] == "APPROVE"

    def test_a_non_internal_transfer_does_not_credit_any_account(self, client: httpx.Client):
        """§7.4: on any other rail the payee is at another bank."""
        start_session(client, "S-INT-8", accounts=self.ACCOUNTS)

        response = client.post("/decide", json=transfer("S-INT-8", 2, 5000, rail="NPSB", counterparty="X-7"))
        assert response.status_code == 200
        assert response.json()["balance_after"] == 95000

        # A-2 was never credited.
        response = client.post("/decide", json=withdrawal("S-INT-8", 3, 100, account_id="A-2"))
        assert response.json()["reason_codes"] == ["INSUFFICIENT_FUNDS"]


# ==========================================================================
# 3. The contract audit
# ==========================================================================


class TestHealth:
    """§5: GET /health returns {"status": "ok"} with HTTP 200."""

    def test_health_returns_the_exact_body(self, client: httpx.Client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestEventTypes:
    """§7.3: exactly these 15 event types, each with its required fields."""

    ALL_TYPES = (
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

    def test_there_are_exactly_fifteen_event_types(self):
        from rueth.spec import EVENT_TYPES

        assert len(EVENT_TYPES) == 15
        assert set(EVENT_TYPES) == set(self.ALL_TYPES)

    def _minimal_event(self, event_type: str, session_id: str, seq: int) -> dict[str, Any]:
        """A valid event of each type, with only the required fields."""
        base: dict[str, Any] = {
            "session_id": session_id,
            "seq": seq,
            "received_at": BASE_TS,
            "ts": BASE_TS,
            "type": event_type,
        }
        if event_type == "SESSION_START":
            base["config"] = {
                "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 1000}],
                "rules": {"version": "R-1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
            }
        elif event_type == "SESSION_END":
            pass
        elif event_type == "RULES_UPDATE":
            base["rules"] = {
                "version": "R-2",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            }
        elif event_type == "ANALYST_VERDICT":
            base["ref_seq"] = 1
            base["verdict"] = "LEGIT"
        elif event_type == "LOGIN":
            base.update(customer=customer(), device_id="D-1", geo="Dhaka", success=True)
        elif event_type == "SIM_SWAP":
            base["customer"] = customer()
        elif event_type == "DEVICE_CHANGE":
            base.update(customer=customer(), old_device_id="D-1", new_device_id="D-2")
        elif event_type == "PASSWORD_RESET":
            base.update(customer=customer(), device_id="D-1", method="SMS_OTP")
        elif event_type == "BENEFICIARY_ADD":
            base.update(
                customer=customer(),
                beneficiary={"account_id": "A-9", "bank": "Eastern Bank", "name": "Rakib"},
            )
        elif event_type == "TRANSFER":
            base.update(
                customer=customer(),
                account_id="A-1",
                amount=100,
                rail="NPSB",
                device_id="D-1",
                geo="Dhaka",
                counterparty={
                    "account_id": "X-1",
                    "bank": "Eastern Bank",
                    "name": "Rakib",
                    "first_seen": None,
                },
            )
        elif event_type == "MFS_CASHOUT":
            base.update(customer=customer(), account_id="A-1", amount=100, agent_id="AG-1", geo="Dhaka")
        elif event_type == "CARD_TXN":
            base.update(
                customer=customer(),
                account_id="A-1",
                amount=100,
                card_id="CARD-1",
                merchant={"id": "M-1", "category": "GROCERY", "country": "BD"},
                entry_mode="POS",
            )
        elif event_type == "BILL_PAY":
            base.update(customer=customer(), account_id="A-1", amount=100, biller_category="ELECTRICITY")
        elif event_type == "SALARY_CREDIT":
            base.update(customer=customer(), account_id="A-1", amount=100, source="ACME")
        elif event_type == "REMITTANCE_IN":
            base.update(customer=customer(), account_id="A-1", amount=100, source_country="AE")
        return base

    def test_every_event_type_is_accepted(self, client: httpx.Client):
        """Each of the 15 types is answered with HTTP 200."""
        for index, event_type in enumerate(self.ALL_TYPES):
            session_id = f"S-TYPE-{index}"
            if event_type == "SESSION_START":
                response = client.post("/decide", json=self._minimal_event(event_type, session_id, 1))
            else:
                start_session(client, session_id)
                response = client.post("/decide", json=self._minimal_event(event_type, session_id, 2))
            assert response.status_code == 200, f"{event_type}: {response.text}"
            body = response.json()
            assert "decision" in body, event_type

    def test_an_unknown_event_type_is_rejected(self, client: httpx.Client):
        start_session(client, "S-UNK")
        response = client.post(
            "/decide",
            json={
                "session_id": "S-UNK",
                "seq": 2,
                "received_at": BASE_TS,
                "ts": BASE_TS,
                "type": "TELEPORT",
            },
        )
        assert response.status_code == 400
        assert response.json() == {"error": "UNKNOWN_TYPE"}


class TestErrorCodes:
    """§8.4: all nine error codes, with their exact status and body."""

    def test_malformed_json(self, client: httpx.Client):
        response = client.post(
            "/decide",
            content=b"{not json",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 400
        assert response.json() == {"error": "MALFORMED_JSON"}

    def test_a_json_array_is_malformed(self, client: httpx.Client):
        response = client.post(
            "/decide",
            content=b"[1, 2, 3]",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 400
        assert response.json() == {"error": "MALFORMED_JSON"}

    def test_missing_field(self, client: httpx.Client):
        start_session(client, "S-E1")
        response = client.post(
            "/decide",
            json={"session_id": "S-E1", "seq": 2, "received_at": BASE_TS, "ts": BASE_TS, "type": "LOGIN"},
        )
        assert response.status_code == 400
        assert response.json() == {"error": "MISSING_FIELD"}

    def test_a_null_required_field_is_missing(self, client: httpx.Client):
        start_session(client, "S-E2")
        response = client.post(
            "/decide",
            json={
                "session_id": "S-E2",
                "seq": 2,
                "received_at": BASE_TS,
                "ts": BASE_TS,
                "type": "LOGIN",
                "customer": customer(),
                "device_id": None,
                "geo": "Dhaka",
                "success": True,
            },
        )
        assert response.status_code == 400
        assert response.json() == {"error": "MISSING_FIELD"}

    def test_invalid_field(self, client: httpx.Client):
        start_session(client, "S-E3")
        response = client.post(
            "/decide",
            json={
                "session_id": "S-E3",
                "seq": "two",
                "received_at": BASE_TS,
                "ts": BASE_TS,
                "type": "LOGIN",
            },
        )
        assert response.status_code == 400
        assert response.json() == {"error": "INVALID_FIELD"}

    def test_an_impossible_amount_is_invalid(self, client: httpx.Client):
        start_session(client, "S-E4")
        event = transfer("S-E4", 2, 100)
        event["amount"] = 0
        response = client.post("/decide", json=event)
        assert response.status_code == 400
        assert response.json() == {"error": "INVALID_FIELD"}

    def test_an_unknown_rail_is_invalid(self, client: httpx.Client):
        start_session(client, "S-E5")
        event = transfer("S-E5", 2, 100)
        event["rail"] = "PIGEON"
        response = client.post("/decide", json=event)
        assert response.status_code == 400
        assert response.json() == {"error": "INVALID_FIELD"}

    def test_a_malformed_timestamp_is_invalid(self, client: httpx.Client):
        start_session(client, "S-E6")
        event = transfer("S-E6", 2, 100)
        event["ts"] = "the tenth of March"
        response = client.post("/decide", json=event)
        assert response.status_code == 400
        assert response.json() == {"error": "INVALID_FIELD"}

    def test_unknown_session(self, client: httpx.Client):
        response = client.post("/decide", json=transfer("S-NEVER", 2, 100))
        assert response.status_code == 400
        assert response.json() == {"error": "UNKNOWN_SESSION"}

    def test_unknown_account(self, client: httpx.Client):
        start_session(client, "S-E7")
        event = transfer("S-E7", 2, 100, account_id="A-NOPE")
        response = client.post("/decide", json=event)
        assert response.status_code == 400
        assert response.json() == {"error": "UNKNOWN_ACCOUNT"}

    def test_payload_mismatch(self, client: httpx.Client):
        """§6: the same seq with a different payload."""
        start_session(client, "S-E8")
        first = transfer("S-E8", 2, 100)
        assert client.post("/decide", json=first).status_code == 200

        second = transfer("S-E8", 2, 999)
        response = client.post("/decide", json=second)
        assert response.status_code == 409
        assert response.json() == {"error": "PAYLOAD_MISMATCH"}

    def test_a_duplicate_replays_the_first_response(self, client: httpx.Client):
        """§6: a duplicate is answered with exactly the first response."""
        start_session(client, "S-E9")
        event = transfer("S-E9", 2, 100)
        first = client.post("/decide", json=event)
        second = client.post("/decide", json=event)
        assert first.status_code == second.status_code == 200
        assert first.json() == second.json()

    def test_stale_seq(self, client: httpx.Client):
        """§8.4: an event that arrives after its seq was given up."""
        start_session(client, "S-E10", gap_timeout_ms=50)
        # seq 3 arrives first and waits for seq 2.
        late = client.post("/decide", json=transfer("S-E10", 3, 100))
        assert late.status_code == 200

        # Now seq 2 arrives - it was given up when the gap timed out.
        response = client.post("/decide", json=transfer("S-E10", 2, 100))
        assert response.status_code == 409
        assert response.json() == {"error": "STALE_SEQ"}

    def test_compilation_failed(self, client: httpx.Client):
        """§8.4: a ruleset that cannot be compiled."""
        response = client.post(
            "/decide",
            json=session_start(
                "S-E11",
                rules=[
                    {
                        "id": "R-BAD",
                        "priority": 10,
                        "enabled": True,
                        "text": "Approve it.",
                    }
                ],
            ),
        )
        assert response.status_code == 422
        assert response.json() == {"error": "COMPILATION_FAILED"}

    def test_a_failed_rules_update_keeps_the_previous_ruleset(self, client: httpx.Client):
        """Rule Language §1.8: after a failed RULES_UPDATE the old rules stay."""
        start_session(client, "S-E12")
        response = client.post(
            "/decide",
            json={
                "session_id": "S-E12",
                "seq": 2,
                "received_at": BASE_TS,
                "ts": BASE_TS,
                "type": "RULES_UPDATE",
                "rules": {
                    "version": "R-2",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [
                        {
                            "id": "R-BAD",
                            "priority": 10,
                            "enabled": True,
                            "text": "Approve it.",
                        }
                    ],
                },
            },
        )
        assert response.status_code == 422
        assert response.json() == {"error": "COMPILATION_FAILED"}

    def test_every_error_body_is_exactly_one_key(self, client: httpx.Client):
        """§8.4: an error body is {"error": "<CODE>"} and nothing else."""
        cases = [
            (client.post("/decide", content=b"{", headers={"Content-Type": "application/json"}), 400),
            (client.post("/decide", json=transfer("S-NOPE", 2, 100)), 400),
        ]
        for response, status in cases:
            assert response.status_code == status
            body = response.json()
            assert list(body.keys()) == ["error"], body
            assert isinstance(body["error"], str)

    def test_fastapi_never_returns_its_default_422(self, client: httpx.Client):
        """The grader never expects FastAPI's {"detail": ...} body."""
        for payload in (
            {"session_id": "S-X", "seq": 2, "ts": BASE_TS, "type": "LOGIN"},
            {"session_id": "S-X", "seq": "x", "ts": BASE_TS, "type": "LOGIN"},
            {"session_id": "S-X", "seq": 2, "ts": "nope", "type": "LOGIN"},
        ):
            response = client.post("/decide", json=payload)
            body = response.json()
            assert "detail" not in body, body
            assert response.status_code in (400, 409), response.status_code


class TestPipelineOrder:
    """§10.2: the seven steps, in order."""

    def test_money_coming_in_is_always_credited(self, client: httpx.Client):
        accounts = [{"account_id": "A-1", "customer_id": "C-1", "balance": 0}]
        start_session(client, "S-P1", accounts=accounts)

        response = client.post(
            "/decide",
            json={
                "session_id": "S-P1",
                "seq": 2,
                "received_at": BASE_TS,
                "ts": BASE_TS,
                "type": "SALARY_CREDIT",
                "customer": customer(),
                "account_id": "A-1",
                "amount": 5000,
                "source": "ACME",
            },
        )
        body = response.json()
        assert body["decision"] == "APPROVE"
        assert body["reason_codes"] == ["NONE"]
        assert body["matched_rules"] == []
        assert body["balance_after"] == 5000

    def test_a_frozen_account_is_declined(self, client: httpx.Client):
        """§10.2 step 2 and §10.5."""
        rules = [
            {
                "id": "R-FREEZE",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is more than 100, decline it as an account takeover, freeze "
                "the account, and don't check any further rules.",
            }
        ]
        start_session(client, "S-P2", rules=rules)

        response = client.post("/decide", json=transfer("S-P2", 2, 500))
        body = response.json()
        assert body["decision"] == "DECLINE"
        assert body["reason_codes"] == ["ACCOUNT_TAKEOVER"]
        assert body["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]

        # Every later money-out event from the frozen account is declined.
        response = client.post("/decide", json=transfer("S-P2", 3, 500))
        body = response.json()
        assert body["decision"] == "DECLINE"
        assert body["reason_codes"] == ["ACCOUNT_FROZEN"]
        assert body["matched_rules"] == []
        assert body["actions"] == []

    def test_money_coming_in_is_not_blocked_by_a_freeze(self, client: httpx.Client):
        """§10.1: money coming in is always credited, even into a frozen account."""
        rules = [
            {
                "id": "R-FREEZE",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is more than 100, decline it as an account takeover, freeze "
                "the account, and don't check any further rules.",
            }
        ]
        start_session(client, "S-P3", rules=rules)
        client.post("/decide", json=transfer("S-P3", 2, 500))

        response = client.post(
            "/decide",
            json={
                "session_id": "S-P3",
                "seq": 3,
                "received_at": BASE_TS,
                "ts": BASE_TS,
                "type": "SALARY_CREDIT",
                "customer": customer(),
                "account_id": "A-1",
                "amount": 5000,
                "source": "ACME",
            },
        )
        body = response.json()
        assert body["decision"] == "APPROVE"
        # A-1 started with 100000 and the frozen transfer of 500 was
        # declined, so the salary credit lands on 100000 + 5000.
        assert body["balance_after"] == 105000

    def test_insufficient_funds_is_decided_before_the_rules(self, client: httpx.Client):
        """§10.2 step 3: the funds check comes before the rule engine."""
        rules = [
            {
                "id": "R-ALWAYS",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is more than 100, approve it as card testing, and don't "
                "check any further rules.",
            }
        ]
        accounts = [{"account_id": "A-1", "customer_id": "C-1", "balance": 50}]
        start_session(client, "S-P4", accounts=accounts, rules=rules)

        response = client.post("/decide", json=transfer("S-P4", 2, 500))
        body = response.json()
        assert body["decision"] == "DECLINE"
        assert body["reason_codes"] == ["INSUFFICIENT_FUNDS"]
        assert body["matched_rules"] == []
        assert body["actions"] == []

    def test_the_default_decision_is_used_when_no_rule_matches(self, client: httpx.Client):
        """§1.2: the ruleset's default applies when no rule matches."""
        rules = [
            {
                "id": "R-NEVER",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is more than 1000000, decline it as card testing, and don't "
                "check any further rules.",
            }
        ]
        start_session(client, "S-P5", rules=rules)

        response = client.post("/decide", json=transfer("S-P5", 2, 100))
        body = response.json()
        assert body["decision"] == "APPROVE"
        assert body["reason_codes"] == ["NONE"]
        assert body["matched_rules"] == []

    def test_a_disabled_rule_is_skipped_entirely(self, client: httpx.Client):
        """§1.2: a disabled rule is skipped and its facts are not echoed."""
        rules = [
            {
                "id": "R-OFF",
                "priority": 10,
                "enabled": False,
                "text": "If the amount is more than 100, decline it as card testing, and don't "
                "check any further rules.",
            }
        ]
        start_session(client, "S-P6", rules=rules)

        response = client.post("/decide", json=transfer("S-P6", 2, 100))
        body = response.json()
        assert body["decision"] == "APPROVE"
        assert body["matched_rules"] == []
        assert body["facts"] == {}


class TestFactsEcho:
    """§8.2: exactly the facts the live rules read, with null for missing."""

    def test_only_the_read_facts_are_echoed(self, client: httpx.Client):
        rules = [
            {
                "id": "R-ONE",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is more than 100, decline it as card testing, and don't "
                "check any further rules.",
            }
        ]
        start_session(client, "S-F1", rules=rules)

        response = client.post("/decide", json=transfer("S-F1", 2, 100))
        body = response.json()
        assert body["facts"] == {}

    def test_a_missing_feature_is_echoed_as_null(self, client: httpx.Client):
        rules = [
            {
                "id": "R-CARD",
                "priority": 10,
                "enabled": True,
                "text": "If the number of card payments of the same card in the 30 minutes before "
                "this event is more than 2, decline it as card testing, and don't check any further "
                "rules.",
            }
        ]
        start_session(client, "S-F2", rules=rules)

        # A TRANSFER has no card_id, so the card feature is missing.
        response = client.post("/decide", json=transfer("S-F2", 2, 100))
        body = response.json()
        assert body["facts"] == {"f.card_30m": None}

    def test_event_fields_are_not_echoed(self, client: httpx.Client):
        """§8.2: "Do not echo event.* fields"."""
        rules = [
            {
                "id": "R-AMOUNT",
                "priority": 10,
                "enabled": True,
                "text": "If the amount is more than 100, decline it as card testing, and don't "
                "check any further rules.",
            }
        ]
        start_session(client, "S-F3", rules=rules)

        response = client.post("/decide", json=transfer("S-F3", 2, 100))
        body = response.json()
        assert "event.amount" not in body["facts"]
        assert "event.type" not in body["facts"]


class TestKeywordTable:
    """§2: the keyword table is exactly what the spec says."""

    def test_there_are_exactly_forty_nine_features(self):
        from rueth.spec import FEATURES

        assert len(FEATURES) == 49
        assert len(set(FEATURES)) == 49

    def test_the_eight_built_in_facts(self):
        from rueth.spec import BUILTIN_FACTS

        assert set(BUILTIN_FACTS) == {
            "account.balance",
            "txn.hour",
            "txn.geo_is_home",
            "txn.amount_pct_of_monthly_avg",
            "counterparty.is_new",
            "counterparty.first_seen_days",
            "counterparty.confirmed_fraud",
            "counterparty.mins_since_beneficiary_add",
        }

    def test_there_are_thirty_six_event_fields(self):
        from rueth.spec import EVENT_FIELDS

        assert len(EVENT_FIELDS) == 36
        assert len(set(EVENT_FIELDS)) == 36

    def test_every_feature_has_an_implementation(self):
        from rueth.features import FEATURE_IMPLS
        from rueth.spec import FEATURES

        assert set(FEATURE_IMPLS) == set(FEATURES)

    def test_every_feature_has_a_grouping_key(self):
        from rueth.spec import FEATURE_GROUPING_KEY, FEATURES

        assert set(FEATURE_GROUPING_KEY) == set(FEATURES)

    def test_the_night_0_rules_compile_to_the_specified_asts(self):
        """Rule Language §1.7 gives the exact ASTs of both Night 0 rules."""
        from rueth.rule_compiler import compile_rule

        rule_02 = compile_rule(
            "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a "
            "payee they have never paid before, and on top of both of those either the amount is "
            "50000 Taka or more or the account has already sent 1 or more outgoing payments "
            "(transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before "
            "this one, then decline it as an account takeover, freeze the account, and don't check "
            "any further rules.",
            "R-ATO-02",
        )
        assert rule_02.condition == {
            "all": [
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                {"fact": "counterparty.is_new", "op": "eq", "value": True},
                {
                    "any": [
                        {"fact": "event.amount", "op": "gte", "value": 50000},
                        {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                    ]
                },
            ]
        }
        assert rule_02.decision == "DECLINE"
        assert rule_02.reason == "ACCOUNT_TAKEOVER"
        assert rule_02.freeze is True
        assert rule_02.stop is True

        rule_03 = compile_rule(
            "If the customer has failed to log in 2 or more times in the 45 minutes before this "
            "event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as "
            "an account takeover, and keep checking the rest.",
            "R-ATO-03",
        )
        assert rule_03.condition == {
            "all": [
                {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            ]
        }
        assert rule_03.decision == "HOLD"
        assert rule_03.reason == "ACCOUNT_TAKEOVER"
        assert rule_03.freeze is False
        assert rule_03.stop is False
