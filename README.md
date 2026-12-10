# Night Watch — Real-Time Fraud Rule Engine (`RuetH`)

**Event:** Byte City – AI Hackathon | RUET CSE Fest 2K27 (Mission 01: Online Preliminary)  
**Problem:** Night Watch — Stateful Real-Time Transaction Decisioning & Natural-English Fraud Rule Engine

---

## Overview

`RuetH` is a deterministic, type-strict HTTP API service built with **Python** and **FastAPI**. It processes simulated banking nights concurrently, compiles natural-English fraud rules into executable ASTs on the fly, maintains per-session account ledgers and rolling event histories, handles out-of-order and duplicate deliveries safely, and returns synchronous decisions via `POST /decide`.

---

## Tech Stack

- **Language:** Python 3.11+
- **Web Framework & Server:** FastAPI, Uvicorn (single-worker async event loop)
- **Testing:** pytest, pytest-asyncio, httpx
- **Deployment:** Docker (single-worker `uvicorn` to keep per-session in-memory state consistent)

---

## Architecture & Module Breakdown

```text
rueth/
├── app.py               # FastAPI endpoints (GET /health, POST /decide), raw JSON validation, 7-step decision pipeline
├── spec.py              # Canonical §2 vocabulary: 15 event types, 36 event fields, 8 built-in facts, 49 features
├── strict.py            # Strict JSON type equality, distinct-key hashing, type-strict operator evaluation (with Unicode NFC)
├── rule_compiler.py     # Top-level deterministic English-to-AST ruleset compiler and priority sorting
├── compiler_outcome.py  # Stage 1 & 2: Quote masking (Unicode/Bangla safe) and outcome/reason/freeze/stop extraction
├── compiler_tree.py     # Stage 3: Recursive boolean AST parser (all / any / not / paired combinators)
├── compiler_leaf.py     # Stage 4: Strict leaf operator/value parsing and 4-axis §2 keyword disambiguation
├── features.py          # Rolling window & latest-event computation for all 49 §2 history features
├── evaluator.py         # Built-in fact resolution, AST evaluation, and multi-rule precedence (DECLINE > HOLD > APPROVE)
├── ledger.py            # Balances, reserved
