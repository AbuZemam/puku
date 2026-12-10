"""RuetH - a deterministic, type-strict transaction decisioning engine.

The package is organised as:

  * :mod:`rueth.spec`            - the canonical §2 vocabulary.
  * :mod:`rueth.strict`          - strict JSON equality and operator rules.
  * :mod:`rueth.rule_compiler`   - the deterministic English-to-AST compiler.
  * :mod:`rueth.features`        - the 49 §2 feature computations.
  * :mod:`rueth.evaluator`       - the rule evaluation engine.
  * :mod:`rueth.ledger`          - balances, holds and analyst verdicts.
  * :mod:`rueth.session`         - sessions, history and idempotency.
  * :mod:`rueth.ooo`             - the out-of-order gap coordinator.
  * :mod:`rueth.app`             - the FastAPI application.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "1.0.0"
