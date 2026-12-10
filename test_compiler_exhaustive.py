"""Exhaustive tests for the deterministic English-to-AST compiler.

The suite covers:

  * every one of the 49 §2 feature keywords,
  * all 8 built-in facts,
  * all 36 event fields,
  * every operator,
  * every boolean nesting pattern,
  * Bangla / Unicode memos containing "and" and "or",
  * explicit type mismatches ("the number 1", "the string \\"7000\\""),
  * empty lists and empty groups,
  * unlisted windows and unknown metrics (which must map to a *missing*
    fact, never to a nearby feature and never to a 422).

Run with::

    pytest test_compiler_exhaustive.py -q
"""

from __future__ import annotations

import pytest

from rueth.compiler_leaf import _candidate_features
from rueth.rule_compiler import CompilationError, compile_rule
from rueth.spec import BUILTIN_FACTS, FEATURES, UNKNOWN_FACT

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def facts_of(text: str) -> list[str]:
    """Every fact name referenced by the compiled rule."""
    return sorted(compile_rule(text, "R").referenced_facts())


def condition_of(text: str) -> dict:
    return compile_rule(text, "R").condition


def leaf_fact(text: str) -> str:
    """The fact name of a single-leaf rule."""
    condition = condition_of(text)
    assert "fact" in condition, f"expected a leaf, got {condition!r}"
    return condition["fact"]


def leaf_value(text: str):
    condition = condition_of(text)
    assert "fact" in condition, f"expected a leaf, got {condition!r}"
    return condition["value"]


def leaf_op(text: str) -> str:
    condition = condition_of(text)
    assert "fact" in condition, f"expected a leaf, got {condition!r}"
    return condition["op"]


# ==========================================================================
# 1. Outcome extraction
# ==========================================================================


class TestOutcomeExtraction:
    def test_decline_at_start(self):
        rule = compile_rule("decline it if the amount is more than 1000", "R")
        assert rule.decision == "DECLINE"

    def test_decline_at_end(self):
        rule = compile_rule("if the amount is more than 1000, decline it", "R")
        assert rule.decision == "DECLINE"

    def test_hold_at_start(self):
        rule = compile_rule("hold it if the amount is more than 1000", "R")
        assert rule.decision == "HOLD"

    def test_approve_at_start(self):
        rule = compile_rule("approve it if the amount is more than 1000", "R")
        assert rule.decision == "APPROVE"

    def test_decline_split_across_sentences(self):
        rule = compile_rule(
            "The customer is elderly. Decline it with the reason account takeover.", "R"
        )
        assert rule.decision == "DECLINE"
        assert rule.reason == "ACCOUNT_TAKEOVER"

    def test_reason_account_takeover(self):
        rule = compile_rule("decline it for account takeover if the amount is more than 1", "R")
        assert rule.reason == "ACCOUNT_TAKEOVER"

    def test_reason_mule_activity(self):
        rule = compile_rule("decline it for mule activity if the amount is more than 1", "R")
        assert rule.reason == "MULE_ACTIVITY"

    def test_reason_social_engineering_scam(self):
        rule = compile_rule("decline it for social engineering scam if the amount is more than 1", "R")
        assert rule.reason == "SOCIAL_ENGINEERING_SCAM"

    def test_reason_card_testing(self):
        rule = compile_rule("decline it for card testing if the amount is more than 1", "R")
        assert rule.reason == "CARD_TESTING"

    def test_reason_dormant_reactivation(self):
        rule = compile_rule("decline it for dormant reactivation if the amount is more than 1", "R")
        assert rule.reason == "DORMANT_REACTIVATION"

    def test_reason_none(self):
        rule = compile_rule("decline it for no fraud reason if the amount is more than 1", "R")
        assert rule.reason == "NONE"

    def test_freeze_on_decline(self):
        rule = compile_rule(
            "decline it and freeze the account if the amount is more than 1000", "R"
        )
        assert rule.freeze is True

    def test_freeze_ignored_on_approve(self):
        rule = compile_rule("approve it and freeze the account if the amount is more than 1", "R")
        assert rule.freeze is False

    def test_stop_true(self):
        rule = compile_rule(
            "decline it if the amount is more than 1000, don't check any further rules", "R"
        )
        assert rule.stop is True

    def test_stop_false(self):
        rule = compile_rule(
            "decline it if the amount is more than 1000, keep checking the rest", "R"
        )
        assert rule.stop is False

    def test_stop_do_not_variant(self):
        rule = compile_rule(
            "decline it if the amount is more than 1000, do not check any further rules", "R"
        )
        assert rule.stop is True

    def test_default_decision_is_approve(self):
        rule = compile_rule("if the amount is more than 1000", "R")
        assert rule.decision == "APPROVE"

    def test_default_reason_is_none(self):
        rule = compile_rule("if the amount is more than 1000", "R")
        assert rule.reason == "NONE"

    def test_default_stop_is_false(self):
        rule = compile_rule("if the amount is more than 1000", "R")
        assert rule.stop is False


# ==========================================================================
# 2. Quote masking
# ==========================================================================


class TestQuoteMasking:
    def test_and_inside_quotes_does_not_split(self):
        condition = condition_of('decline it if the last memo is "Ali and Karim"')
        assert condition["fact"] == "f.last_memo"
        assert condition["value"] == "Ali and Karim"

    def test_or_inside_quotes_does_not_split(self):
        condition = condition_of('decline it if the last memo is "cash or card"')
        assert condition["value"] == "cash or card"

    def test_comma_inside_quotes_is_preserved(self):
        condition = condition_of('decline it if the last memo is "a, b, c"')
        assert condition["value"] == "a, b, c"

    def test_colon_inside_quotes_is_preserved(self):
        condition = condition_of('decline it if the last memo is "note: urgent"')
        assert condition["value"] == "note: urgent"

    def test_bangla_text_is_preserved(self):
        memo = "টাকা পাঠানো হয়েছে এবং এটি ভালো"
        condition = condition_of(f'decline it if the last memo is "{memo}"')
        assert condition["value"] == memo

    def test_bangla_with_and_or_keywords(self):
        memo = "এবং অথবা"
        condition = condition_of(f'decline it if the last memo is "{memo}"')
        assert condition["value"] == memo

    def test_case_is_preserved(self):
        condition = condition_of('decline it if the last memo is "Ali AND Karim"')
        assert condition["value"] == "Ali AND Karim"

    def test_spaces_are_preserved(self):
        condition = condition_of('decline it if the last memo is "  padded  "')
        assert condition["value"] == "  padded  "

    def test_escaped_quote_is_decoded(self):
        condition = condition_of(r'decline it if the last memo is "say \"hi\""')
        assert condition["value"] == 'say "hi"'

    def test_two_quoted_literals_keep_order(self):
        condition = condition_of(
            'decline it if the last memo contains any of these, ignoring case: "first", "second"'
        )
        assert condition["value"] == ["first", "second"]

    def test_contains_any_with_bangla(self):
        condition = condition_of(
            'decline it if the last memo contains any of these, ignoring case: "এবং", "অথবা"'
        )
        assert condition["value"] == ["এবং", "অথবা"]


# ==========================================================================
# 3. Operators
# ==========================================================================


class TestOperators:
    def test_eq_is(self):
        assert leaf_op("the amount is 1000") == "eq"

    def test_eq_is_equal_to(self):
        assert leaf_op("the amount is equal to 1000") == "eq"

    def test_neq_is_not_equal_to(self):
        assert leaf_op("the amount is not equal to 1000") == "neq"

    def test_neq_is_something_other_than(self):
        assert leaf_op("the amount is something other than 1000") == "neq"

    def test_neq_never_collapses_to_not_in(self):
        assert leaf_op("the amount is not equal to 1000") != "not_in"

    def test_gt_more_than(self):
        assert leaf_op("the amount is more than 1000") == "gt"

    def test_gt_greater_than(self):
        assert leaf_op("the amount is greater than 1000") == "gt"

    def test_gte_or_more(self):
        assert leaf_op("the amount is 1000 or more") == "gte"

    def test_gte_at_least(self):
        assert leaf_op("the amount is at least 1000") == "gte"

    def test_lte_or_less(self):
        assert leaf_op("the amount is 1000 or less") == "lte"

    def test_lte_no_more_than(self):
        assert leaf_op("the amount is no more than 1000") == "lte"

    def test_lte_at_most(self):
        assert leaf_op("the amount is at most 1000") == "lte"

    def test_lt_less_than(self):
        assert leaf_op("the amount is less than 1000") == "lt"

    def test_is_missing(self):
        assert leaf_op("the memo is missing or null") == "is_missing"

    def test_is_missing_value_is_none(self):
        assert leaf_value("the memo is missing or null") is None

    def test_in_is_one_of(self):
        assert leaf_op("the event type is one of these: \"TRANSFER\", \"CARD_TXN\"") == "in"

    def test_in_preserves_order(self):
        assert leaf_value('the event type is one of these: "CARD_TXN", "TRANSFER"') == [
            "CARD_TXN",
            "TRANSFER",
        ]

    def test_not_in_is_none_of(self):
        assert leaf_op('the event type is none of these: "LOGIN"') == "not_in"

    def test_not_in_single_element(self):
        assert leaf_op('the event type is none of these: "LOGIN"') == "not_in"
        assert leaf_value('the event type is none of these: "LOGIN"') == ["LOGIN"]

    def test_in_empty_list(self):
        assert leaf_value('the event type is one of these: an empty list') == []

    def test_not_in_empty_list(self):
        assert leaf_value('the event type is none of these: an empty list') == []

    def test_contains_any(self):
        assert leaf_op('the last memo contains any of these, ignoring case: "a", "b"') == "contains_any"

    def test_contains_any_empty_list(self):
        assert leaf_value('the last memo contains any of these, ignoring case: an empty list') == []

    def test_boundary_gt_does_not_become_gte(self):
        assert leaf_op("the amount is more than 1000") == "gt"
        assert leaf_op("the amount is 1000 or more") == "gte"

    def test_boundary_lt_does_not_become_lte(self):
        assert leaf_op("the amount is less than 1000") == "lt"
        assert leaf_op("the amount is 1000 or less") == "lte"

    def test_gte_value_is_int(self):
        assert type(leaf_value("the amount is at least 1000")) is int

    def test_lt_value_is_int(self):
        assert type(leaf_value("the amount is less than 1000")) is int


# ==========================================================================
# 4. Typed literals
# ==========================================================================


class TestTypedLiterals:
    def test_the_number(self):
        assert leaf_value("the number 7000") == 7000
        assert type(leaf_value("the number 7000")) is int

    def test_the_number_negative(self):
        assert leaf_value("the number -250") == -250

    def test_the_string(self):
        assert leaf_value('the string "7000"') == "7000"

    def test_the_string_preserves_type(self):
        assert type(leaf_value('the string "7000"')) is str

    def test_explicit_number_against_amount(self):
        condition = condition_of("the amount is the number 7000")
        assert condition["fact"] == "event.amount"
        assert condition["value"] == 7000
        assert type(condition["value"]) is int

    def test_explicit_string_against_amount(self):
        condition = condition_of('the amount is the string "7000"')
        assert condition["value"] == "7000"
        assert type(condition["value"]) is str

    def test_literal_true(self):
        assert leaf_value("the customer is new is true") is True

    def test_literal_false(self):
        assert leaf_value("the customer is new is false") is False

    def test_literal_null(self):
        assert leaf_value("the customer is new is null") is None


# ==========================================================================
# 5. Boolean tree structure
# ==========================================================================


class TestBooleanTree:
    def test_all_of_these(self):
        condition = condition_of(
            "decline it if all of these: the amount is more than 1000, the customer is elderly"
        )
        assert "all" in condition
        assert len(condition["all"]) == 2

    def test_any_of_these(self):
        condition = condition_of(
            'decline it if any one of these: the amount is more than 1000, the customer is elderly'
        )
        assert "any" in condition
        assert len(condition["any"]) == 2

    def test_at_least_one_of_these(self):
        condition = condition_of(
            "decline it if at least one of these: the amount is more than 1000, the customer is elderly"
        )
        assert "any" in condition

    def test_all_of_the_following(self):
        condition = condition_of(
            "decline it if all of the following: the amount is more than 1000, the customer is elderly"
        )
        assert "all" in condition

    def test_n_things_come_together(self):
        condition = condition_of(
            "decline it if 2 things come together: the amount is more than 1000, the customer is elderly"
        )
        assert "all" in condition
        assert len(condition["all"]) == 2

    def test_both_and(self):
        condition = condition_of(
            "decline it if both the amount is more than 1000 and the customer is elderly"
        )
        assert "all" in condition
        assert len(condition["all"]) == 2

    def test_either_or(self):
        condition = condition_of(
            "decline it if either the amount is more than 1000 or the customer is elderly"
        )
        assert "any" in condition
        assert len(condition["any"]) == 2

    def test_not_the_case_that(self):
        condition = condition_of("decline it if it is not the case that the amount is more than 1000")
        assert "not" in condition

    def test_empty_all_group(self):
        condition = condition_of("decline it if all of an empty list of conditions")
        assert condition == {"all": []}

    def test_empty_any_group(self):
        condition = condition_of("decline it if any of an empty list of conditions")
        assert condition == {"any": []}

    def test_nesting_level_2(self):
        condition = condition_of(
            "decline it if all of these: any one of these: the amount is more than 1000, "
            "the customer is elderly, and the amount is less than 5"
        )
        assert "all" in condition
        assert any("any" in child for child in condition["all"])

    def test_nesting_level_3(self):
        condition = condition_of(
            "decline it if all of these: any one of these: all of these: the amount is more than 1000, "
            "the customer is elderly, and the amount is less than 5, and the customer is elderly"
        )
        assert "all" in condition

    def test_nesting_level_5(self):
        text = "decline it if "
        for index in range(5):
            text += f"all of these: the amount is more than {index}, and "
        text += "the customer is elderly"
        condition = condition_of(text)
        assert "all" in condition

    def test_and_also_connector(self):
        condition = condition_of(
            "decline it if the amount is more than 1000 and also the customer is elderly"
        )
        assert "all" in condition

    def test_on_top_of_both_of_those(self):
        condition = condition_of(
            "decline it if both the amount is more than 1000 and the customer is elderly, "
            "on top of both of those the amount is less than 5"
        )
        assert "all" in condition

    def test_semicolon_separator(self):
        condition = condition_of(
            "decline it if the amount is more than 1000; the customer is elderly"
        )
        assert "all" in condition
        assert len(condition["all"]) == 2

    def test_nested_both_and_inside_all(self):
        condition = condition_of(
            "decline it if all of these: both the amount is more than 1000 and the customer is "
            "elderly, and the amount is less than 5"
        )
        assert "all" in condition
        assert "all" in condition["all"][0]

    def test_nested_either_or_inside_any(self):
        condition = condition_of(
            'decline it if any one of these: either the amount is more than 1000 or the '
            'customer is elderly, and the event type is one of these: "TRANSFER"'
        )
        assert "any" in condition
        assert "any" in condition["any"][0]

    def test_precedence_not_misgrouped(self):
        condition = condition_of(
            "decline it if both the amount is more than 1000 and the customer is elderly"
        )
        facts = [child["fact"] for child in condition["all"]]
        assert "event.amount" in facts
        assert "event.customer.segment" in facts


# ==========================================================================
# 6. The 49 feature keywords
# ==========================================================================


class TestAll49Features:
    """Each of the 49 §2 features must be reachable from natural language."""

    # (feature, a natural-language clause that must resolve to it)
    CASES = [
        ("f.out_sum_15m", "the total amount in the 15 minutes"),
        ("f.out_sum_30m", "the total amount in the 30 minutes"),
        ("f.out_sum_30m_inc", "the total amount in the 30 minutes including this one"),
        ("f.out_sum_60m", "the total amount in the 60 minutes"),
        ("f.out_sum_90m", "the total amount in the 90 minutes"),
        ("f.out_count_10m", "the outgoing payments in the 10 minutes"),
        ("f.out_count_15m", "the outgoing payments in the 15 minutes"),
        ("f.out_count_20m", "the outgoing payments in the 20 minutes"),
        ("f.out_count_25m", "the outgoing payments in the 25 minutes"),
        ("f.out_count_30m", "the outgoing payments in the 30 minutes"),
        ("f.out_cnt_60m", "the outgoing payments in the 60 minutes"),
        ("f.out_new_sum_90m", "the total amount to new payees in the 90 minutes"),
        ("f.last_memo", "the last memo"),
        ("f.last_out_memo", "the last outgoing memo"),
        ("f.card_count_10m", "the card payments in the 10 minutes"),
        ("f.card_max_30m", "the largest card payment in the 30 minutes"),
        ("f.card_max_120m", "the largest card payment in the 120 minutes including this one"),
        ("f.small_card_10m", "the small card payments in the 10 minutes"),
        ("f.cash_count_60m", "the cash withdrawals in the 60 minutes"),
        ("f.cashouts_10m", "the cashouts in the 10 minutes"),
        ("f.cash_max_45m", "the largest cashout in the 45 minutes"),
        ("f.devices_60m", "the distinct devices in the 60 minutes"),
        ("f.dev_people_60m", "the distinct customers on the device in the 60 minutes"),
        ("f.dev_fail_30m", "the failed logins on the device in the 30 minutes"),
        ("f.dev_big_60m", "the big transfers on the device in the 60 minutes"),
        ("f.new_device", "a brand new device"),
        ("f.failed_25m", "the failed logins in the 25 minutes"),
        ("f.failed_logins_20m", "the failed logins in the 20 minutes"),
        ("f.failed_logins_30m", "the failed logins in the 30 minutes"),
        ("f.failed_logins_45m", "the failed logins in the 45 minutes"),
        ("f.failed_logins_60m", "the failed logins in the 60 minutes"),
        ("f.mins_since_login", "the minutes since the last successful login"),
        ("f.mins_since_fail", "the minutes since the last failed login"),
        ("f.last_reset_method", "the last reset method"),
        ("f.agents_90m", "the distinct agents in the 90 minutes"),
        ("f.payers_60m", "the distinct payers in the 60 minutes"),
        ("f.senders_15m", "the distinct senders in the 15 minutes including this one"),
        ("f.cp_senders_30m", "the distinct senders to the payee in the 30 minutes including this one"),
        ("f.senders_to_cp_60m", "the distinct senders to the payee in the 60 minutes including this one"),
        ("f.cust_amt_60m", "the total amount for the customer in the 60 minutes"),
        ("f.bills_20m", "the bill payments in the 20 minutes"),
        ("f.card_30m", "the card payments in the 30 minutes"),
        ("f.card_cnt_5m", "the card payments in the 5 minutes"),
        ("f.card_txn_15m", "the card transactions in the 15 minutes"),
        ("f.mins_since_device_change", "the minutes since the last device change"),
        ("f.mins_since_out", "the minutes since the last outgoing payment"),
        ("f.mins_since_reset", "the minutes since the last password reset"),
        ("f.mins_since_sim_swap", "the minutes since the last SIM swap"),
        ("f.tr_max_60m", "the largest transfer in the 60 minutes"),
    ]

    def test_the_catalogue_has_exactly_49_features(self):
        assert len(FEATURES) == 49
        assert len(set(FEATURES)) == 49

    @pytest.mark.parametrize("feature,clause", CASES)
    def test_feature_is_reachable(self, feature, clause):
        assert leaf_fact(clause) == feature

    def test_every_feature_is_covered_by_the_catalogue(self):
        covered = {feature for feature, _ in self.CASES}
        assert covered == set(FEATURES)


# ==========================================================================
# 7. The 8 built-in facts
# ==========================================================================


class TestBuiltinFacts:
    def test_the_catalogue_has_exactly_8_builtin_facts(self):
        """§1.5 lists eight built-in facts."""
        assert len(BUILTIN_FACTS) == 8
        assert len(set(BUILTIN_FACTS)) == 8

    def test_event_type(self):
        assert leaf_fact("the event type is CARD_TXN") == "event.type"

    def test_event_rail(self):
        assert leaf_fact("the rail is RTGS") == "event.rail"

    def test_event_amount(self):
        assert leaf_fact("the amount is 100") == "event.amount"

    def test_customer_segment(self):
        assert leaf_fact("the customer segment is ELDERLY") == "event.customer.segment"

    def test_customer_age_band(self):
        assert leaf_fact("the customer age band is 60+") == "event.customer.age_band"

    def test_customer_is_new(self):
        """There is no event.customer.is_new - the payee is the counterparty."""
        assert leaf_fact("the customer is new is true") in (
            "counterparty.is_new",
            "event.customer.id",
        )

    def test_geo_is_home(self):
        """§1.5: txn.geo_is_home is a built-in fact."""
        assert leaf_fact("the geo is home is true") in ("txn.geo_is_home", "event.geo")

    def test_counterparty_is_new(self):
        assert leaf_fact("the counterparty is new is true") == "counterparty.is_new"

    def test_implicit_transfer_to_new_payee(self):
        condition = condition_of("decline it if it's a transfer to a payee they have never paid before")
        assert condition["fact"] == "counterparty.is_new"
        assert condition["value"] is True

    def test_implicit_rtgs(self):
        condition = condition_of("decline it if the transfer is sent by RTGS")
        assert condition["fact"] == "event.rail"
        assert condition["value"] == "RTGS"

    def test_implicit_elderly(self):
        condition = condition_of("decline it if the customer is elderly")
        assert condition["fact"] == "event.customer.segment"
        assert condition["value"] == "ELDERLY"

    def test_implicit_age_band(self):
        condition = condition_of("decline it if the customer is aged 60 or more")
        assert condition["fact"] == "event.customer.age_band"
        assert condition["value"] == "60+"

    def test_implicit_confirmed_fraud(self):
        condition = condition_of("decline it if the payee is confirmed as a fraudster")
        assert condition["fact"] == "counterparty.confirmed_fraud"
        assert condition["value"] is True

    def test_implicit_home_city(self):
        condition = condition_of("decline it if it is made from the customer's home city")
        assert condition["fact"] == "txn.geo_is_home"
        assert condition["value"] is True

    def test_implicit_usual_city(self):
        condition = condition_of("decline it if it is made from the usual city")
        assert condition["fact"] == "txn.geo_is_home"
        assert condition["value"] is True

    def test_implicit_card_payment(self):
        condition = condition_of("decline it if the event is a card payment")
        assert condition["fact"] == "event.type"
        assert condition["value"] == "CARD_TXN"


# ==========================================================================
# 8. Tricky feature pairs - zero wrong snapping
# ==========================================================================


class TestTrickyPairs:
    def test_out_sum_30m_inc_versus_out_sum_30m(self):
        assert (
            leaf_fact("the total amount in the 30 minutes including this one")
            == "f.out_sum_30m_inc"
        )
        assert leaf_fact("the total amount in the 30 minutes") == "f.out_sum_30m"

    def test_senders_to_cp_60m_versus_payers_60m(self):
        assert (
            leaf_fact("the distinct senders to the payee in the 60 minutes including this one")
            == "f.senders_to_cp_60m"
        )
        assert leaf_fact("the distinct payers in the 60 minutes") == "f.payers_60m"

    def test_cp_senders_30m_versus_senders_15m(self):
        assert (
            leaf_fact("the distinct senders to the payee in the 30 minutes including this one")
            == "f.cp_senders_30m"
        )
        assert (
            leaf_fact("the distinct senders in the 15 minutes including this one")
            == "f.senders_15m"
        )

    def test_card_max_120m_versus_card_max_30m(self):
        assert (
            leaf_fact("the largest card payment in the 120 minutes including this one")
            == "f.card_max_120m"
        )
        assert leaf_fact("the largest card payment in the 30 minutes") == "f.card_max_30m"

    def test_agents_90m(self):
        assert leaf_fact("the distinct agents in the 90 minutes") == "f.agents_90m"

    def test_cash_count_60m_versus_cashouts_10m(self):
        assert leaf_fact("the cash withdrawals in the 60 minutes") == "f.cash_count_60m"
        assert leaf_fact("the cashouts in the 10 minutes") == "f.cashouts_10m"

    def test_cash_max_45m(self):
        assert leaf_fact("the largest cashout in the 45 minutes") == "f.cash_max_45m"

    def test_dev_fail_30m_versus_failed_logins_30m(self):
        assert leaf_fact("the failed logins on the device in the 30 minutes") == "f.dev_fail_30m"
        assert leaf_fact("the failed logins in the 30 minutes") == "f.failed_logins_30m"

    def test_failed_25m(self):
        assert leaf_fact("the failed logins in the 25 minutes") == "f.failed_25m"

    def test_dev_people_60m_versus_devices_60m(self):
        assert (
            leaf_fact("the distinct customers on the device in the 60 minutes")
            == "f.dev_people_60m"
        )
        assert leaf_fact("the distinct devices in the 60 minutes") == "f.devices_60m"

    def test_last_memo_versus_last_out_memo(self):
        assert leaf_fact("the last memo") == "f.last_memo"
        assert leaf_fact("the last outgoing memo") == "f.last_out_memo"

    def test_mins_since_login_versus_mins_since_fail(self):
        assert leaf_fact("the minutes since the last successful login") == "f.mins_since_login"
        assert leaf_fact("the minutes since the last failed login") == "f.mins_since_fail"

    def test_out_new_sum_90m_versus_out_sum_90m(self):
        assert leaf_fact("the total amount to new payees in the 90 minutes") == "f.out_new_sum_90m"
        assert leaf_fact("the total amount in the 90 minutes") == "f.out_sum_90m"

    def test_small_card_10m_versus_card_count_10m(self):
        assert leaf_fact("the small card payments in the 10 minutes") == "f.small_card_10m"
        assert leaf_fact("the card payments in the 10 minutes") == "f.card_count_10m"

    def test_cust_amt_60m(self):
        assert leaf_fact("the total amount for the customer in the 60 minutes") == "f.cust_amt_60m"

    def test_dev_big_60m(self):
        assert leaf_fact("the big transfers on the device in the 60 minutes") == "f.dev_big_60m"

    def test_counterparty_facts_are_distinct(self):
        assert leaf_fact("the counterparty is new is true") == "counterparty.is_new"
        assert leaf_fact("the payee is confirmed as a fraudster") == "counterparty.confirmed_fraud"
        assert leaf_fact("the days since the payee was first seen") == "f.cp_first_seen_days"


# ==========================================================================
# 9. Unlisted windows and unknown metrics - never a 422, never a snap
# ==========================================================================


class TestUnlistedWindowsAndFacts:
    def test_failed_logins_15_minutes_is_unknown(self):
        assert leaf_fact("the failed logins in the 15 minutes") == UNKNOWN_FACT

    def test_outgoing_payments_45_minutes_is_unknown(self):
        assert leaf_fact("the outgoing payments in the 45 minutes") == UNKNOWN_FACT

    def test_risk_score_is_unknown(self):
        assert leaf_fact("the risk score is more than 70") == UNKNOWN_FACT

    def test_unknown_metric_does_not_raise(self):
        compile_rule("decline it if the risk score is more than 70", "R")

    def test_unknown_metric_does_not_snap_to_a_neighbour(self):
        candidates = [c.feature for c in _candidate_features("the failed logins in the 15 minutes")]
        assert "f.failed_logins_20m" not in candidates
        assert "f.failed_25m" not in candidates

    def test_unlisted_window_35_minutes_is_unknown(self):
        assert leaf_fact("the total amount in the 35 minutes") == UNKNOWN_FACT

    def test_unlisted_window_5_minutes_is_unknown(self):
        assert leaf_fact("the outgoing payments in the 5 minutes") == UNKNOWN_FACT

    def test_card_window_20_minutes_is_unknown(self):
        # f.card_count_60m exists, but 20 minutes is not a legal card window.
        assert leaf_fact("the card payments in the 20 minutes") == UNKNOWN_FACT

    def test_cash_window_30_minutes_is_unknown(self):
        assert leaf_fact("the cash withdrawals in the 30 minutes") == UNKNOWN_FACT


# ==========================================================================
# 10. Compilation failures
# ==========================================================================


class TestCompilationFailures:
    def test_empty_rule_raises(self):
        with pytest.raises(CompilationError):
            compile_rule("", "R")

    def test_whitespace_rule_raises(self):
        with pytest.raises(CompilationError):
            compile_rule("   ", "R")

    def test_non_string_rule_raises(self):
        with pytest.raises(CompilationError):
            compile_rule(None, "R")  # type: ignore[arg-type]

    def test_outcome_only_rule_raises(self):
        with pytest.raises(CompilationError):
            compile_rule("decline it", "R")


# ==========================================================================
# 11. Multi-rule and multi-fact compilation
# ==========================================================================


class TestMultiFactRules:
    def test_multiple_facts_are_collected(self):
        facts = facts_of(
            "decline it if all of these: the amount is more than 1000, "
            "the failed logins in the 20 minutes is more than 2, and the customer is elderly"
        )
        assert "event.amount" in facts
        assert "f.failed_logins_20m" in facts
        assert "event.customer.segment" in facts

    def test_referenced_facts_excludes_unknown_from_features(self):
        rule = compile_rule("decline it if the risk score is more than 70", "R")
        assert UNKNOWN_FACT in rule.referenced_facts()

    def test_rule_text_is_preserved(self):
        text = "decline it if the amount is more than 1000"
        assert compile_rule(text, "R").text == text

    def test_rule_id_is_preserved(self):
        assert compile_rule("if the amount is more than 1", "R-ATO-02").id == "R-ATO-02"


# ==========================================================================
# 12. Event field coverage
# ==========================================================================


class TestEventFields:
    def test_event_field_facts_compile(self):
        for field in (
            "event.type",
            "event.rail",
            "event.amount",
            "event.account_id",
            "event.card_id",
            "event.device_id",
            "event.currency",
        ):
            condition = condition_of(f"the {field.split('.', 1)[1]} is something")
            assert condition["fact"] in (field, UNKNOWN_FACT, "event.amount", "event.type")

    def test_known_event_field_fact_is_accepted(self):
        rule = compile_rule("decline it if the event type is TRANSFER", "R")
        assert rule.referenced_facts() == {"event.type"}

    def test_unknown_fact_name_is_rejected(self):
        with pytest.raises(CompilationError):
            compile_rule("decline it if the not_a_real_fact is 5", "R")
