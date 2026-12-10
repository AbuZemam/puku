"""Throwaway probe: is the ruleset compiled and stored?"""

from fastapi.testclient import TestClient

from rueth.app import create_app

app = create_app()
client = TestClient(app)

TS = "2026-03-10T10:00:00+06:00"

RULES = [
    {
        "id": "R-HOLD",
        "priority": 10,
        "enabled": True,
        "text": "If the amount is more than 100, hold it for the analysts with no fraud "
        "reason, and keep checking the rest.",
    }
]

start = {
    "session_id": "S-X",
    "seq": 1,
    "received_at": TS,
    "ts": TS,
    "type": "SESSION_START",
    "config": {
        "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 100000}],
        "rules": {
            "version": "R-1",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": RULES,
        },
    },
}

client.post("/decide", json=start)
session = app.state.store.get("S-X")
print("ruleset:", session.ruleset)
print("attributes:", [a for a in dir(session) if not a.startswith("_")])
for name in ("compiled_rules", "rules", "engine"):
    if hasattr(session, name):
        print(name, "=", getattr(session, name))
