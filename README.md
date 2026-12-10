# Night Watch — Real-Time Fraud Decisioning & Rule Engine (`RuetH`)

**Competition:** Byte City – AI Hackathon | RUET CSE Fest 2K27 (Mission 01: Online Preliminary)  
**Organised by:** Department of Computer Science & Engineering, RUET (Presented by Pubali Bank PLC)  
**Service Contract:** Stateless HTTP interface (`GET /health`, `POST /decide`) backed by isolated per-session stateful processing

---

## 1. Executive Overview

`RuetH` is a deterministic, type-strict, real-time banking fraud rule engine built to enforce the **Night Watch** specification. For each simulated banking night (`session_id`), the service ingests heterogeneous banking and security events, restores sequence order under congested network conditions, dynamically compiles natural-English fraud rulesets into executable Abstract Syntax Trees (ASTs), maintains an accurate account ledger and rolling event history, and returns synchronous HTTP decisions.

### Core Engineering Philosophy
- **100% Deterministic & Zero External Runtime Dependencies:** Ruleset compilation runs locally via a four-stage deterministic compiler in sub-millisecond time. Avoiding external runtime LLM calls eliminates third-party network latency, rate limits, and quota exhaustion across the 48-hour automated evaluation window while staying comfortably within the 8-second per-request SLA.
- **Specification Fidelity:** Every vocabulary keyword, operator edge case, strict JSON type rule, Dhaka-timezone calendar boundary, and error code adheres directly to the *Night Watch Problem Statement* and *Night Watch Rule Language* specifications.

---

## 2. System Architecture

### Request Processing Lifecycle

```text
HTTP POST /decide
   │
   ▼
[1. Raw Body & Schema Validation]   ──► 400 (MALFORMED_JSON / MISSING_FIELD / INVALID_FIELD
   │                                         UNKNOWN_TYPE / UNKNOWN_SESSION / UNKNOWN_ACCOUNT)
   ▼                                    (Zero state mutation; does NOT consume seq)
[2. Idempotency Gate]               ──► Exact match (strict JSON equality) -> Verbatim Replay
   │                                ──► Different payload for same seq    -> 409 PAYLOAD_MISMATCH
   ▼
[3. Per-Session GapCoordinator]     ──► seq < next_expected_seq           -> 409 STALE_SEQ
   │  (asyncio.Lock + 1500ms timer  ──► seq > next_expected_seq           -> Buffered until predecessor
   │   + sequential runner loop)                                             arrives or gap_timeout_ms expires
   ▼
[4. Ordered Event Pipeline]
   ├── SESSION_START / RULES_UPDATE ──► 4-Stage Rule Compiler -> ACK (or 422 COMPILATION_FAILED)
   ├── ANALYST_VERDICT              ──► Release/Capture open HOLD + mark confirmed_fraud payee -> ACK
   ├── Non-Money Events             ──► Append to session history -> ACK
   └── Money Events (§10.2)         ──► 7-Step Decision Pipeline -> APPROVE / HOLD / DECLINE
```

### Codebase Organization

```text
.
├── Dockerfile                   # Single-worker container image for production deployment
├── requirements.txt             # Runtime Python dependencies
├── README.md                    # Project documentation and disclosures
├── rueth/
│   ├── __init__.py              # Package metadata
│   ├── app.py                   # FastAPI app, GET /health, POST /decide, manual validation, 7-step pipeline
│   ├── spec.py                  # Single source of truth for §2 vocabulary (15 types, 36 fields, 8 built-ins, 49 features)
│   ├── strict.py                # Type-strict JSON comparison, distinct-value keys, operator semantics & Unicode NFC
│   ├── rule_compiler.py         # Ruleset compilation orchestrator, AST normalization, priority/ID sorting
│   ├── compiler_outcome.py      # Stage 1 & 2: Quote masking (Bangla/Unicode safe) & outcome/reason/freeze/stop extraction
│   ├── compiler_tree.py         # Stage 3: Recursive boolean tree parser (all / any / not / paired combinators)
│   ├── compiler_leaf.py         # Stage 4: Operator/typed-literal extraction & 4-axis §2 keyword disambiguation
│   ├── features.py              # Rolling-window, distinct-count, and latest-event computations for all 49 features
│   ├── evaluator.py             # Built-in fact resolution, AST evaluation, and multi-rule precedence resolution
│   ├── ledger.py                # Account balances, reserved holds, Dhaka-hour capacity buckets, INTERNAL rail settlement
│   ├── session.py               # Per-session isolated state store, ordered history, and idempotency registry
│   └── ooo.py                   # Race-free per-session async out-of-order coordinator and gap timer
└── test_*.py                    # Automated unit, compiler, and end-to-end contract test suites
```

---

## 3. Four-Stage Deterministic Rule Compiler

Live rulesets arrive in `SESSION_START` (`config.rules`) and are replaced mid-night via `RULES_UPDATE`. Each rule's `text` is compiled into a structured AST (`all`, `any`, `not`, leaf) through four deterministic stages:

1. **Stage 1 — Quote Masking (`compiler_outcome.py`):** Double-quoted open-text literals (memos, merchant categories, reset methods, Bangla/Banglish Unicode strings) are masked as `__Q<n>__` placeholders before any grammatical splitting so keywords like `"and"`, `"or"`, commas, or colons inside values never corrupt boolean structure.
2. **Stage 2 — Outcome & Stop Extraction (`compiler_outcome.py`):** Extracts `stop` (`"don't check any further rules"` vs. `"keep checking the rest"`), `decision` (`APPROVE`, `HOLD`, `DECLINE`), fraud `reason` (`ACCOUNT_TAKEOVER`, `MULE_ACTIVITY`, `SOCIAL_ENGINEERING_SCAM`, `CARD_TESTING`, `DORMANT_REACTIVATION`, `NONE`), and `freeze` (`"freeze the account"`, valid on `DECLINE` only), regardless of whether outcomes appear before, after, or split across sentences.
3. **Stage 3 — Recursive Boolean Tree Parsing (`compiler_tree.py`):** Recursively constructs nested ASTs supporting `it is not the case that ...`, explicit headers (`all of these:`, `any one of these:`, `three things come together:`), paired combinators (`both ... and ...`, `either ... or ...`), chained connectors (`on top of both of those`, `and also`), and empty groups (`{"all": []}` / `{"any": []}`) while protecting boundary phrases (`"or more"`, `"or less"`, `"is missing or null"`).
4. **Stage 4 — Strict Leaf Parsing & 4-Axis Disambiguation (`compiler_leaf.py`):** Extracts exact operators (`eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `in`, `not_in`, `contains_any`, `is_missing`) and explicit type qualifiers (`"the number 1"`, `'the string "7000"'`), then resolves every fact strictly across four axes: **metric family**, **event types**, **grouping key**, and **exact window + inclusivity**.
   - **No Wrong Snapping (§1.6 #5):** Metrics or windows outside the §2 Keyword Table compile cleanly to a sentinel missing fact (`__unknown_fact__`) that evaluates as `null`/missing at runtime and is excluded from echoed `facts`, rather than snapping to a neighboring window or raising a `422`.
   - **Rule Ordering (§1.2):** Compiled rules are sorted by `(priority ASC, id ASC)` in ascending Unicode code-point order.
   - **Failure Isolation (§1.8):** If a ruleset genuinely fails to compile, the API returns `422 {"error": "COMPILATION_FAILED"}`, consumes its `seq` turn for idempotency, retains `config`/`accounts` with fallback default rules on `SESSION_START`, and keeps the previous live ruleset active on `RULES_UPDATE`.

---

## 4. Decision Pipeline & Bank Mechanics

Every valid, non-duplicate money event executes the exact seven-step pipeline (§10.2):

1. **Money Coming In (`SALARY_CREDIT`, `REMITTANCE_IN`):** Credited immediately even into frozen accounts; responds `APPROVE` with `["NONE"]`, skipping the rule engine.
2. **Frozen Account Check:** If `account_id` is frozen, declines immediately with `["ACCOUNT_FROZEN"]`, `matched_rules: []`, `actions: []`.
3. **Funds Check:** If available balance `< amount`, declines immediately with `["INSUFFICIENT_FUNDS"]`, `matched_rules: []`, `actions: []`.
4. **Rule Engine Evaluation:** Computes all built-in facts and `f.*` features referenced by **enabled** rules (even if an earlier rule stops evaluation) and evaluates enabled rules in priority order. Multiple matched rules combine via strict severity precedence (`DECLINE > HOLD > APPROVE`) with de-duplicated fraud reason codes preserved in evaluation order.
5. **Analyst Hold Capacity (§10.3):** Checked against the Dhaka clock hour (`UTC+06:00`) of the held event's own `ts`. If hourly capacity is exhausted, `decision` downgrades to `APPROVE`, `reason_codes` becomes `["HOLD_CAPACITY_EXCEEDED"]`, `matched_rules` remains unchanged, `actions` remains `[]`, and capacity is not consumed. Capacity is never refunded upon verdict resolution.
6. **Freeze Action (§10.5):** If the final decision is `DECLINE` and any matched `DECLINE` rule sets `freeze: true`, emits `[{"type": "FREEZE", "account_id": "<account_id>"}]` and permanently freezes the account for the remainder of the night.
7. **Ledger Settlement & Storage:**
   - `APPROVE`: Debits sender immediately; on `TRANSFER` with `rail == "INTERNAL"`, credits `counterparty.account_id` immediately.
   - `HOLD`: Reserves/debits sender available balance immediately and records an open hold; an `INTERNAL` receiver is credited only upon a later `ANALYST_VERDICT` of `LEGIT`.
   - `DECLINE`: Leaves balances unchanged.
   - **Analyst Verdicts (§10.4):** `FRAUD` refunds an open hold to the sender; `LEGIT` captures the hold (and credits the `INTERNAL` payee). Any `FRAUD` verdict on a `TRANSFER` permanently marks `counterparty.account_id` in session-wide `confirmed_fraud_payees`, regardless of the original decision.

---

## 5. Feature Engine & Strict Type Semantics

- **Complete §2 Coverage:** Implements all **49 history features** (`f.*`), **8 built-in facts** (`account.balance`, `txn.hour`, `txn.geo_is_home`, `txn.amount_pct_of_monthly_avg`, `counterparty.is_new`, `counterparty.first_seen_days`, `counterparty.confirmed_fraud`, `counterparty.mins_since_beneficiary_add`), and **36 event fields** (`event.*`).
- **Window & Inclusivity Accuracy:** Rolling windows evaluate `[t - W, t]` inclusive on Dhaka `ts` timestamps; elapsed time uses `floor((t - t_last) / 60s)`. Explicitly distinguishes the 6 current-event-inclusive features (`f.agents_90m`, `f.card_max_120m`, `f.cp_senders_30m`, `f.out_sum_30m_inc`, `f.senders_15m`, `f.senders_to_cp_60m`) from the 43 earlier-only features.
- **Missing Key & Latest-Event Semantics:** If the current event lacks a feature's grouping key (`account_id`, `customer.id`, `card_id`, `device_id`, `counterparty.account_id`), the feature returns `null` rather than `0`. Latest-event features (`f.last_memo`, `f.last_out_memo`, `f.last_reset_method`, `f.new_device`) inspect solely the single latest matching earlier event.
- **Type-Strict Evaluation (§1.4):** Python's `bool`-is-`int` inheritance is explicitly blocked (`type(x) is int`). Missing or mismatched types evaluate to `False` for every operator except `is_missing` (including `neq` and `not_in`). Distinct-count sets key on `(type(v), v)`. `contains_any` applies Unicode **NFC normalization** and lower-casing to both sides for Bangla/Banglish reliability.
- **Facts Echo Filtering (§8.2):** Responses reaching Step 4 echo only built-in facts and `f.*` features read by enabled rules (omitting `event.*`, disabled-rule facts, and unlisted names).

---

## 6. Concurrency, Out-of-Order Delivery & Idempotency

- **Per-Session Isolation:** All balances, holds, freezes, histories, rulesets, and fraud registries are strictly scoped to `session_id` inside `SessionStore`.
- **Race-Free Sequential Execution (`rueth/ooo.py`):** Each session's `GapCoordinator` uses an `asyncio.Lock` paired with a single sequential `_run_loop()` worker so concurrent rush-hour bursts (30+ simultaneous requests) execute strictly in `seq` order with zero double-spend race conditions.
- **Gap Buffering & Timeout:** Out-of-order events (`seq > next_expected_seq`) wait in `pending` while a single timer runs for `config.gap_timeout_ms` (`1500ms`). When missing predecessors arrive, all contiguous events drain immediately. If a predecessor is dropped and the timer expires, `next_expected_seq` advances to `min(pending.keys())`; any late arrival for skipped slots receives `409 {"error": "STALE_SEQ"}`.
- **Strict Idempotency:** Duplicate requests (both completed and currently in-flight/buffered) are verified via recursive `strict_json_equal()`. Identical payloads replay the exact original status and body verbatim (even after mid-night rule updates); differing payloads return `409 {"error": "PAYLOAD_MISMATCH"}`.

---

## 7. API Contract & Error Reference

### Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Readiness probe; returns `HTTP 200` with `{"status": "ok"}`. |
| `POST` | `/decide` | Processes a single event JSON object and synchronously returns the decision or error JSON. |

### Sample Money-Out Decision Response (`POST /decide`)

```json
{
  "decision": "HOLD",
  "reason_codes": ["ACCOUNT_TAKEOVER"],
  "matched_rules": ["R-ATO-03"],
  "actions": [],
  "balance_after": 65000,
  "facts": {
    "f.mins_since_sim_swap": 15,
    "counterparty.is_new": true,
    "f.out_count_10m": 0,
    "f.failed_logins_45m": 2
  },
  "explanation": "HOLD by R-ATO-03 (ACCOUNT_TAKEOVER); facts: f.mins_since_sim_swap=15, counterparty.is_new=true, f.out_count_10m=0, f.failed_logins_45m=2."
}
```

### Error Responses (§8.4)

Raw request bodies are manually parsed and validated so FastAPI never leaks default `422` schemas. All errors return `{"error": "<CODE>"}`:

| HTTP Status | Error Code | Condition | Consumes `seq`? |
| :---: | :--- | :--- | :---: |
| `400` | `MALFORMED_JSON` | Invalid JSON syntax or top-level value is not a JSON object | No |
| `400` | `MISSING_FIELD` | Required field is absent or `null` | No |
| `400` | `INVALID_FIELD` | Wrong JSON type (e.g., float/bool amount), invalid enum, or malformed timestamp/date | No |
| `400` | `UNKNOWN_TYPE` | `type` is not one of the 15 specification event types | No |
| `400` | `UNKNOWN_SESSION` | `session_id` has not received a valid `SESSION_START` | No |
| `400` | `UNKNOWN_ACCOUNT` | `account_id` (or `INTERNAL` transfer's `counterparty.account_id`) not in `config.accounts` | No |
| `409` | `PAYLOAD_MISMATCH` | Duplicate `seq` arrived with a non-identical payload | Already taken |
| `409` | `STALE_SEQ` | Event arrived after its `seq` slot was skipped via gap timeout | Already skipped |
| `422` | `COMPILATION_FAILED` | Uncompilable ruleset on `SESSION_START` or `RULES_UPDATE` | Yes |

---

## 8. Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python 3.11+ |
| **API Framework** | FastAPI |
| **ASGI Server** | Uvicorn (`--workers 1` for consistent in-memory per-session state) |
| **Containerization** | Docker (`python:3.11-slim`) |
| **Testing & Verification** | `pytest`, `pytest-asyncio`, `httpx` |

---

## 9. Setup, Run & Deployment Instructions

### Local Development
```bash
# 1. Clone the repository
git clone <YOUR_GITHUB_REPO_URL>
cd <YOUR_REPO_FOLDER>

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows

# 3. Install runtime dependencies
pip install -r requirements.txt

# 4. Run the server (MUST use --workers 1 so session state stays in a single process)
uvicorn rueth.app:app --host 0.0.0.0 --port 8000 --workers 1
```

### Health Check Verification
```bash
curl -i http://localhost:8000/health
# Expected: HTTP/1.1 200 OK -> {"status":"ok"}
```

### Docker Deployment
```bash
docker build -t night-watch-api .
docker run -d -p 7860:7860 -e PORT=7860 --name night-watch night-watch-api
```

> **Production Note:** Deploy with strictly **1 worker process** (`--workers 1`) and **1 container instance** so all concurrent requests for the same `session_id` hit the same in-memory `SessionStore` and `GapCoordinator`.

### Running Automated Tests
```bash
pip install pytest pytest-asyncio httpx
pytest -q
```

---

## 10. AI Coding Assistants Disclosure & Open-Source Credits

Per Section 4.1 and Section 6.1 of the Official Byte City AI Hackathon Rulebook, all AI coding assistants and open-source software used during development are disclosed below:

### AI Coding Assistants Used
- **Puku (`Opus 4.8`):** Used during the build window for initial modular scaffolding, deterministic rule compiler drafting, and exhaustive unit test creation.
- **Google Gemini:** Used for line-by-line specification auditing against the *Night Watch Problem Statement* and *Rule Language*, edge-case debugging (concurrency serialization, strict typing, feature semantics), and technical documentation.

*Runtime Disclosure:* No external AI/LLM APIs, hosted models, or third-party external services are called at runtime by the deployed API.

### Open-Source Libraries & Tools
- **[FastAPI](https://fastapi.tiangolo.com/)** (MIT License) — ASGI web framework
- **[Uvicorn](https://www.uvicorn.org/)** (BSD-3-Clause License) — Lightning-fast ASGI server
- **[Starlette](https://www.starlette.io/)** (BSD-3-Clause License) — Underlying ASGI toolkit
- **[HTTPX](https://www.python-httpx.org/)** (BSD-3-Clause License) — Async HTTP test client
- **[pytest](https://docs.pytest.org/) & [pytest-asyncio](https://pytest-asyncio.readthedocs.io/)** (MIT / Apache-2.0 License) — Automated testing suite

---

## 11. Team Information

| Field | Details |
| :--- | :--- |
| **Team Name** | `<YOUR_TEAM_NAME>` |
| **Team ID** | `<YOUR_TEAM_ID>` |
| **Members** | `<MEMBER_1_NAME>`, `<MEMBER_2_NAME>`, `<MEMBER_3_NAME>`, `<MEMBER_4_NAME>` |
| **Deployed Base URL** | `<YOUR_PUBLIC_HTTPS_URL>` |
