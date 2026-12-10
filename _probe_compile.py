"""Throwaway probe: metric detection for the failing clauses."""

from rueth.compiler_leaf import _candidate_features, _detect_metric

CASES = [
    ("f.out_new_sum_90m", "the total amount to new payees in the 90 minutes"),
    ("f.cash_max_45m", "the largest cashout in the 45 minutes"),
    ("f.devices_60m", "the distinct devices in the 60 minutes"),
    ("f.new_device", "a brand new device"),
    ("f.mins_since_login", "the minutes since the last successful login"),
    ("f.mins_since_fail", "the minutes since the last failed login"),
    ("f.agents_90m", "the distinct agents in the 90 minutes"),
    ("f.cust_amt_60m", "the total amount for the customer in the 60 minutes"),
]

for feature, clause in CASES:
    metric = _detect_metric(clause)
    cands = _candidate_features(clause)
    names = [c.feature for c in cands]
    mark = "OK " if feature in names else "MISS"
    print(f"{mark} {feature:24} metric={metric!r:28} -> {names[:4]}")
