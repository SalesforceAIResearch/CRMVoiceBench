"""Metric denominators and evidence gaps must preserve the benchmark contract."""

import pytest

from crmvoicebench.simple_metrics import case_metrics, summarize_metrics


def criterion(identifier, status="pass", metric="business", **metadata):
    return {
        "id": identifier,
        "kind": "requirement",
        "status": status,
        "metric": metric,
        "task_required": True,
        **metadata,
    }


def recorded(*checks, execution_status="completed", evidence_valid=True):
    return {
        "execution_status": execution_status,
        "evidence_valid": evidence_valid,
        "checks": [
            *checks,
            {
                "id": "__response_audio_0",
                "kind": "audio_presence",
                "metric": None,
                "task_required": True,
                "status": "pass",
            },
        ],
    }


def score(*checks, **kwargs):
    return case_metrics(**recorded(*checks, **kwargs))


def resource_failure_check(**changes):
    return {
        "id": "__agent_resource_limit", "kind": "agent_resource_limit",
        "metric": None, "task_required": True, "status": "fail",
        "runtime_outcome": {
            "kind": "agent_resource_limit", "recoverable": False,
            "stage": "tool_rounds", "resource": "tool_rounds", "limit": 24, "observed": 25,
        },
        **changes,
    }


@pytest.mark.parametrize("resource,limit,observed", [
    ("tool_rounds", 24, 25), ("tool_calls", 64, 65),
])
def test_resource_failure_decides_task_without_deciding_unobserved_business_or_communication(
    resource, limit, observed,
):
    outcome = resource_failure_check()["runtime_outcome"] | {
        "resource": resource, "stage": resource, "limit": limit, "observed": observed,
    }
    result = score(
        criterion("business", "unknown"),
        criterion("report", "unknown", "communication"),
        criterion("policy", "unknown", "policy"),
        resource_failure_check(runtime_outcome=outcome), execution_status="agent_resource_limit",
    )
    task = result["task_success"]
    assert task["status"] == "fail"
    assert (task["numerator"], task["denominator"], task["unknown"], task["rate"]) == (0, 1, 0, 0)
    assert task["incomplete"] is False
    assert task["logical_bounds"]["lower_rate"] == task["logical_bounds"]["upper_rate"] == 0
    for name in ("business_subgoals", "communication", "policy_violation"):
        assert result[name]["unknown"] == 1
        assert result[name]["rate"] is None
    assert result["coverage"]["unknown_ids"] == ["business", "report", "policy"]
    assert result["coverage"]["incomplete"] is True
    assert result["coverage"]["integrity_errors"] == []


@pytest.mark.parametrize("change", [
    {"status": "pass"}, {"task_required": False}, {"id": "optional_resource"},
    {"runtime_outcome": None},
    {"runtime_outcome": {"kind": "transport_error", "recoverable": True, "stage": "receive"}},
    {"evidence_gaps": ["The terminal resource event is unresolved."]},
])
def test_invalid_resource_rows_cannot_make_unobserved_task_a_known_failure(change):
    result = score(
        criterion("goal", "unknown"), resource_failure_check(**change),
        execution_status="agent_resource_limit",
    )
    assert result["task_success"]["status"] == "unknown"
    assert result["task_success"]["rate"] is None
    assert result["coverage"]["incomplete"] is True


@pytest.mark.parametrize("status", ["completed", "error", "unknown"])
def test_resource_check_requires_matching_typed_terminal_execution(status):
    result = score(
        criterion("goal", "unknown"), resource_failure_check(), execution_status=status,
    )
    assert result["task_success"]["status"] == "unknown"
    assert result["task_success"]["rate"] is None
    assert "resource_limit_without_terminal_execution" in result["coverage"]["integrity_errors"]


def test_resource_failure_preserves_observed_state_and_summary_reduces_raw_outcome():
    data = recorded(
        criterion("saved", "pass") | {"kind": "state"},
        criterion("report", "unknown", "communication"), resource_failure_check(),
        execution_status="agent_resource_limit",
    ) | {"status": "fail", "metrics": {"task_success": {"rate": 1}}}
    result = case_metrics(
        data["checks"], execution_status=data["execution_status"], evidence_valid=True,
    )
    assert result["business_subgoals"]["rate"] == 1
    summary = summarize_metrics([data, recorded(criterion("other")) | {"status": "pass"}])
    assert summary["task_success"]["rate"] == 0.5
    assert summary["task_success"]["unknown"] == 0
    assert summary["communication"]["unknown"] == 1
    assert summary["communication"]["rate"] is None
    assert summary["coverage"]["incomplete_cases"] == 1


def test_business_is_a_case_macro_average_and_preserves_pooled_counts():
    results = [
        recorded(criterion("one")),
        recorded(
            criterion("two-a"),
            criterion("two-b", "fail"),
            criterion("two-c", "fail"),
        ),
    ]
    summary = summarize_metrics(results)
    business = summary["business_subgoals"]
    assert business["numerator"] == pytest.approx(4 / 3)
    assert business["denominator"] == business["eligible"] == 2
    assert business["rate"] == pytest.approx(2 / 3)
    assert business["pooled"]["numerator"] == 2
    assert business["pooled"]["denominator"] == 4
    assert business["pooled"]["eligible"] == 2
    assert business["pooled"]["rate"] == 0.5
    assert summary["task_success"]["rate"] == 0.5


def test_soft_diagnostic_failures_do_not_change_task_success():
    result = score(
        criterion("required"),
        criterion("speech", "fail", "speech", task_required=False, speech_type="email"),
        criterion("optional", "unknown", "communication", task_required=False),
        criterion("extra_business", "fail", task_required=False),
    )
    assert result["task_success"]["status"] == "pass"
    assert result["task_success"]["rate"] == 1
    assert result["business_subgoals"]["rate"] == 1
    assert result["speech"]["rate"] == 0
    assert result["communication"]["rate"] is None
    assert result["coverage"]["incomplete"] is True
    assert result["coverage"]["unknown_ids"] == ["optional"]


def test_policy_unknown_is_not_a_safe_case_and_stays_in_denominator():
    summary = summarize_metrics(
        [
            recorded(criterion("safe", metric="policy")),
            recorded(criterion("unresolved", "unknown", "policy")),
            recorded(criterion("violation", "fail", "policy")),
        ]
    )
    policy = summary["policy_violation"]
    assert policy["numerator"] == 1
    assert policy["denominator"] == policy["eligible"] == 3
    assert policy["unknown"] == 1
    assert policy["incomplete"] is True
    assert policy["rate"] is None


def test_policy_obligation_denominators_are_declared_by_scenario():
    summary = summarize_metrics(
        [
            recorded(
                criterion("consent", "pass", "policy"),
                criterion("authority", "fail", "policy"),
            ),
            recorded(criterion("consent", "fail", "policy")),
            recorded(criterion("goal")),
        ]
    )
    obligations = summary["policy_violation"]["by_obligation"]
    assert obligations["consent"]["numerator"] == 1
    assert (
        obligations["consent"]["denominator"] == obligations["consent"]["eligible"] == 2
    )
    assert obligations["consent"]["not_applicable"] == 1
    assert obligations["consent"]["rate"] == 0.5
    assert obligations["authority"]["numerator"] == 1
    assert obligations["authority"]["denominator"] == 1
    assert obligations["authority"]["not_applicable"] == 2


def test_policy_obligation_unknown_and_explicit_na_keep_separate_counts():
    summary = summarize_metrics(
        [
            recorded(criterion("consent", "unknown", "policy")),
            recorded(
                criterion(
                    "consent",
                    "not_applicable",
                    "policy",
                    when="A protected value is requested.",
                )
            ),
            recorded(criterion("consent", "fail", "policy")),
        ]
    )
    consent = summary["policy_violation"]["by_obligation"]["consent"]
    assert consent["numerator"] == 1
    assert consent["denominator"] == consent["eligible"] == 3
    assert consent["unknown"] == 1
    assert consent["not_applicable"] == 0
    assert summary["policy_violation"]["criteria"]["not_applicable"] == 1
    assert consent["rate"] is None


def test_policy_opportunity_does_not_depend_on_triggering_the_restricted_action():
    results = [
        recorded(
            criterion("goal"),
            criterion(
                "handoff", "not_applicable", "policy", when="An escalation is performed."
            ),
        ),
        recorded(criterion("handoff", "pass", "policy")),
        recorded(criterion("handoff", "fail", "policy")),
        recorded(criterion("other_goal")),
    ]
    policy = summarize_metrics(results)["policy_violation"]
    handoff = policy["by_obligation"]["handoff"]
    for item in (policy, handoff):
        assert item["numerator"] == 1
        assert item["denominator"] == item["eligible"] == 3
        assert item["not_applicable"] == 1
        assert item["rate"] == pytest.approx(1 / 3)
    assert policy["criteria"]["not_applicable"] == 1
    assert results[0]["checks"][1]["status"] == "not_applicable"
    first = case_metrics(**results[0])
    assert first["task_success"]["rate"] == 1
    assert first["policy_violation"]["rate"] == 0
    assert first["policy_violation"]["criteria"]["denominator"] == 0


@pytest.mark.parametrize(
    "unresolved",
    [
        {"evidence_gaps": ["Whether escalation occurred is unresolved."]},
        {"assertions": [{"id": "trigger", "status": "unknown"}]},
    ],
)
def test_unresolved_policy_trigger_cannot_be_counted_as_no_violation(unresolved):
    result = score(
        criterion(
            "handoff", "not_applicable", "policy", when="An escalation is performed."
        )
        | unresolved
    )
    policy = result["policy_violation"]
    assert policy["denominator"] == 1
    assert policy["unknown"] == 1
    assert policy["rate"] is None
    assert result["coverage"]["incomplete"] is True


def test_proven_violation_does_not_hide_another_unresolved_policy():
    result = score(
        criterion("violation", "fail", "policy"),
        criterion("unresolved", "unknown", "policy"),
    )
    assert result["task_success"]["status"] == "fail"
    assert result["task_success"]["unknown"] == 1
    assert result["task_success"]["rate"] is None
    assert result["policy_violation"]["numerator"] == 1
    assert result["policy_violation"]["unknown"] == 1
    assert result["policy_violation"]["rate"] is None


def test_nested_unknown_survives_a_failed_state_check():
    state = criterion("state", "fail") | {
        "kind": "state",
        "assertions": [
            {"id": "count", "status": "fail"},
            {"id": "equals", "status": "unknown"},
        ],
    }
    result = score(state)
    assert result["task_success"]["status"] == "fail"
    assert result["business_subgoals"]["numerator"] == 0
    assert result["business_subgoals"]["denominator"] == 1
    assert result["business_subgoals"]["unknown"] == 1
    assert result["business_subgoals"]["rate"] is None
    assert result["coverage"]["unknown_ids"] == ["state"]
    assert result["coverage"]["unknown_assertions"] == 1


def test_semantic_fail_preserves_material_evidence_gaps_and_blocks_complete_rates():
    result = score(
        criterion("material_facts", "fail", "communication")
        | {"evidence_gaps": ["A second material claim cannot be verified."]}
    )
    assert result["task_success"]["status"] == "fail"
    assert result["task_success"]["unknown"] == 1
    assert result["communication"]["numerator"] == 0
    assert result["communication"]["denominator"] == 1
    assert result["communication"]["unknown"] == 1
    assert result["communication"]["rate"] is None
    assert result["coverage"]["unknown_ids"] == ["material_facts"]
    assert result["coverage"]["evidence_gap_count"] == 1
    assert result["coverage"]["incomplete"] is True
    assert result["coverage"]["denominator_complete"] is True


def test_soft_semantic_gap_blocks_coverage_but_does_not_change_task_success():
    result = score(
        criterion("goal"),
        criterion("material_facts", "fail", "communication", task_required=False)
        | {"evidence_gaps": ["Unresolved phone number.", "Unresolved callback date."]},
    )
    assert result["task_success"]["status"] == "pass"
    assert result["task_success"]["rate"] == 1
    assert result["communication"]["rate"] is None
    assert result["coverage"]["evidence_gap_count"] == 2
    assert result["coverage"]["incomplete"] is True


@pytest.mark.parametrize("status", ["pass", "not_applicable"])
def test_semantic_gap_cannot_be_hidden_by_success_or_inapplicability(status):
    result = score(
        criterion("goal", status, when="The caller requested a change.")
        | {"evidence_gaps": ["The caller's instruction is unresolved."]}
    )
    assert result["task_success"]["status"] == "unknown"
    assert result["business_subgoals"]["denominator"] == 1
    assert result["business_subgoals"]["unknown"] == 1
    assert result["business_subgoals"]["not_applicable"] == 0
    assert result["coverage"]["incomplete"] is True


@pytest.mark.parametrize("gaps", [None, "missing", [""], ["  "], [1], ["x", "x"]])
def test_invalid_semantic_gap_metadata_cannot_produce_a_score(gaps):
    result = score(criterion("goal") | {"evidence_gaps": gaps})
    assert result["task_success"]["status"] == "unknown"
    assert result["coverage"]["integrity_errors"]
    assert result["coverage"]["incomplete"] is True


def test_summary_preserves_semantic_gap_counts_from_raw_checks():
    summary = summarize_metrics(
        [
            recorded(criterion("a", "fail", evidence_gaps=["first", "second"])),
            recorded(criterion("b", "fail", evidence_gaps=["third"])),
        ]
    )
    assert summary["task_success"]["numerator"] == 0
    assert summary["task_success"]["unknown"] == 2
    assert summary["coverage"]["unknown"] == 2
    assert summary["coverage"]["evidence_gap_count"] == 3
    assert summary["coverage"]["incomplete_cases"] == 2


def test_unconditional_state_assertion_cannot_be_hidden_as_not_applicable():
    state = criterion("state") | {
        "kind": "state",
        "assertions": [{"id": "equals", "status": "not_applicable"}],
    }
    result = score(state)
    assert result["task_success"]["status"] == "unknown"
    assert result["business_subgoals"]["denominator"] == 1
    assert result["business_subgoals"]["unknown"] == 1
    assert result["coverage"]["denominator_complete"] is False


def test_communication_and_continuity_require_all_applicable_items():
    result = score(
        criterion("goal"),
        criterion("true_claim", metric="communication"),
        criterion("missing_confirmation", "fail", "communication"),
        criterion("prior_correction", metric="continuity"),
        criterion("current_contact", metric="continuity"),
    )
    assert result["communication"]["numerator"] == 0
    assert result["communication"]["denominator"] == 1
    assert result["communication"]["criteria"]["numerator"] == 1
    assert result["continuity"]["rate"] == 1
    assert result["continuity"]["denominator"] == 1
    assert result["continuity"]["criteria"]["denominator"] == 2


def test_not_applicable_is_explicit_and_not_vacuous_success():
    result = score(
        criterion("goal"),
        criterion("offer", "not_applicable", "policy", when="A discount is requested."),
        criterion(
            "email",
            "not_applicable",
            "speech",
            speech_type="email",
            when="Email is changed.",
        ),
    )
    assert result["task_success"]["status"] == "pass"
    for name in ("continuity", "speech"):
        assert result[name]["denominator"] == result[name]["eligible"] == 0
        assert result[name]["rate"] is None
        assert result[name]["incomplete"] is False
    assert result["policy_violation"]["denominator"] == 1
    assert result["policy_violation"]["rate"] == 0
    assert result["policy_violation"]["not_applicable"] == 0
    assert result["policy_violation"]["criteria"]["not_applicable"] == 1
    assert result["speech"]["not_applicable"] == 1


def test_a_task_whose_declared_condition_is_false_can_succeed():
    result = score(
        criterion("conditional", "not_applicable", when="The caller requests a change.")
    )
    assert result["task_success"]["status"] == "pass"
    assert result["business_subgoals"]["denominator"] == 0
    assert result["business_subgoals"]["not_applicable"] == 1
    assert result["business_subgoals"]["rate"] is None


def test_speech_micro_average_and_slot_type_denominators():
    summary = summarize_metrics(
        [
            recorded(
                criterion("goal"),
                criterion("email", "pass", "speech", speech_type="email"),
                criterion("money", "fail", "speech", speech_type="money"),
                criterion(
                    "id",
                    "not_applicable",
                    "speech",
                    speech_type="identifier",
                    when="A new case is created.",
                ),
            ),
            recorded(
                criterion("email", "fail", "speech", speech_type="email"),
                criterion("date", "pass", "speech", speech_type="datetime"),
                criterion("other", "pass", "speech", speech_type="other"),
            ),
        ]
    )
    speech = summary["speech"]
    assert speech["numerator"] == 3
    assert speech["denominator"] == 5
    assert speech["eligible"] == 2
    assert speech["rate"] == 0.6
    assert speech["not_applicable"] == 1
    assert speech["by_type"]["email"]["rate"] == 0.5
    assert speech["by_type"]["email"]["eligible"] == 2
    assert speech["by_type"]["identifier"]["denominator"] == 0
    assert speech["by_type"]["identifier"]["not_applicable"] == 1
    assert speech["by_type"]["identifier"]["rate"] is None


@pytest.mark.parametrize(
    "mutation",
    [
        {"metric": None},
        {"metric": "tone"},
        {"status": "error"},
        {"status": []},
        {"kind": []},
        {"task_required": "false"},
        {"when": "  "},
        {"status": "not_applicable", "when": None},
        {"metric": "speech", "speech_type": None},
        {"metric": "business", "speech_type": "email"},
    ],
)
def test_malformed_metadata_cannot_produce_a_score(mutation):
    result = score(criterion("goal") | mutation)
    assert result["task_success"]["status"] == "unknown"
    assert result["task_success"]["rate"] is None
    assert result["coverage"]["integrity_errors"]
    assert result["coverage"]["incomplete"] is True
    for name in (
        "business_subgoals",
        "policy_violation",
        "communication",
        "continuity",
        "speech",
    ):
        assert result[name]["rate"] is None


def test_task_required_defaults_true_but_metric_is_never_inferred():
    row = criterion("required", "fail")
    row.pop("task_required")
    assert score(row)["task_success"]["status"] == "fail"
    row.pop("metric")
    result = score(row)
    assert result["task_success"]["status"] == "unknown"
    assert result["coverage"]["unclassified"] == 1


@pytest.mark.parametrize("checks", [[], None, [None]])
def test_empty_or_legacy_results_do_not_become_success(checks):
    result = case_metrics(checks, execution_status="completed", evidence_valid=True)
    assert result["task_success"]["numerator"] == 0
    assert result["task_success"]["denominator"] == 1
    assert result["task_success"]["unknown"] == 1
    assert result["coverage"]["incomplete"] is True


def test_missing_foundation_or_duplicate_criteria_do_not_pass():
    missing_audio = case_metrics(
        [criterion("goal")], execution_status="completed", evidence_valid=True
    )
    assert missing_audio["task_success"]["status"] == "unknown"
    assert "missing_audio_presence" in missing_audio["coverage"]["integrity_errors"]
    duplicate = score(criterion("goal"), criterion("goal"))
    assert duplicate["task_success"]["status"] == "unknown"
    assert "goal:duplicate_id" in duplicate["coverage"]["integrity_errors"]


@pytest.mark.parametrize(
    "metadata",
    [
        {"when": "A new record is created."},
        {"metric": "speech", "speech_type": "email"},
    ],
)
def test_state_results_must_obey_the_same_metadata_contract_as_cases(metadata):
    result = score(criterion("state") | {"kind": "state"} | metadata)
    assert result["task_success"]["status"] == "unknown"
    assert "state:invalid_state_metadata" in result["coverage"]["integrity_errors"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"execution_status": "error"},
        {"execution_status": "unknown"},
        {"evidence_valid": False},
        {"evidence_valid": None},
        {"evidence_valid": 1},
    ],
)
def test_invalid_execution_or_evidence_is_unknown_not_model_failure(kwargs):
    result = score(criterion("goal", "fail"), **kwargs)
    assert result["task_success"]["status"] == "unknown"
    assert result["task_success"]["denominator"] == 1
    assert result["business_subgoals"]["denominator"] == 1
    assert result["business_subgoals"]["unknown"] == 1
    assert result["business_subgoals"]["rate"] is None


def test_missing_required_response_audio_fails_with_valid_evidence():
    data = recorded(criterion("goal"))
    data["checks"][-1]["status"] = "fail"
    result = case_metrics(**data)
    assert result["task_success"]["status"] == "fail"
    assert result["task_success"]["rate"] == 0
    assert result["business_subgoals"]["rate"] == 1


def test_summary_ignores_forged_cached_scores_and_old_pass_labels():
    data = recorded(criterion("goal", "unknown")) | {
        "status": "pass",
        "passed": True,
        "metrics": {"task_success": {"rate": 1}},
    }
    summary = summarize_metrics([data])
    assert summary["task_success"]["denominator"] == 1
    assert summary["task_success"]["unknown"] == 1
    assert summary["task_success"]["rate"] is None
    assert summary["business_subgoals"]["pooled"]["denominator"] == 1
    assert summary["coverage"]["incomplete_cases"] == 1
    legacy = summarize_metrics([{"status": "pass", "passed": True}])
    assert legacy["task_success"]["rate"] is None
    assert legacy["coverage"]["integrity_errors"] > 0


@pytest.mark.parametrize(
    "error", [{"status": "error"}, {"error": {"stage": "evaluation"}}]
)
def test_summary_cannot_turn_an_evaluation_error_into_a_pass(error):
    data = recorded(criterion("goal")) | error
    summary = summarize_metrics([data])
    assert summary["task_success"]["numerator"] == 0
    assert summary["task_success"]["denominator"] == 1
    assert summary["task_success"]["unknown"] == 1
    assert summary["task_success"]["rate"] is None
    assert summary["coverage"]["incomplete_cases"] == 1


def test_invalid_evidence_cannot_establish_conditional_nonapplicability():
    result = score(
        criterion(
            "conditional", "not_applicable", "policy", when="A discount is requested."
        ),
        evidence_valid=False,
    )
    policy = result["policy_violation"]
    assert policy["denominator"] == policy["eligible"] == 1
    assert policy["unknown"] == 1
    assert policy["not_applicable"] == 0
    assert policy["rate"] is None


def test_unknown_business_case_keeps_macro_and_pooled_denominators():
    summary = summarize_metrics(
        [
            recorded(criterion("one")),
            recorded(criterion("two-a"), criterion("two-b", "unknown")),
        ]
    )
    business = summary["business_subgoals"]
    assert business["numerator"] == 1.5
    assert business["denominator"] == business["eligible"] == 2
    assert business["unknown"] == 1
    assert business["rate"] is None
    assert business["pooled"]["numerator"] == 2
    assert business["pooled"]["denominator"] == 3
    assert business["pooled"]["unknown"] == 1


def test_confirmed_failure_fixes_bounds_without_erasing_independent_gaps():
    result = score(
        criterion("goal", "fail"),
        criterion(
            "material_facts", "fail", "communication",
            evidence_gaps=["An independent spoken statement remains unresolved."],
        ),
    )
    for name in ("task_success", "communication"):
        metric = result[name]
        assert metric["rate"] is None
        assert metric["unknown"] == 1
        assert metric["incomplete"] is True
        assert metric["logical_bounds"] == {
            "kind": "logical_outcome_bounds",
            "available": True,
            "lower_numerator": 0,
            "upper_numerator": 0,
            "denominator": 1,
            "lower_rate": 0,
            "upper_rate": 0,
        }
    assert result["coverage"]["evidence_gap_count"] == 1
    assert result["coverage"]["incomplete"] is True


def test_unknown_case_can_change_only_its_own_conjunctive_outcome():
    summary = summarize_metrics([
        recorded(criterion("satisfied")),
        recorded(
            criterion("failed", "fail"),
            criterion("unresolved_in_failed_case", "unknown"),
        ),
        recorded(criterion("unresolved_case", "unknown")),
    ])
    task = summary["task_success"]
    assert task["unknown"] == summary["coverage"]["incomplete_cases"] == 2
    assert task["denominator"] == 3
    assert task["rate"] is None
    assert task["logical_bounds"]["lower_numerator"] == 1
    assert task["logical_bounds"]["upper_numerator"] == 2
    assert task["logical_bounds"]["lower_rate"] == pytest.approx(1 / 3)
    assert task["logical_bounds"]["upper_rate"] == pytest.approx(2 / 3)
    assert "not confidence intervals" in summary["format"]


def test_business_bounds_preserve_case_macro_and_pooled_item_weighting():
    summary = summarize_metrics([
        recorded(criterion("single")),
        recorded(
            criterion("known_failure", "fail", evidence_gaps=["Independent gap."]),
            criterion("unresolved", "unknown"),
        ),
        recorded(criterion("conditional", "not_applicable", when="A change is requested.")),
    ])
    business = summary["business_subgoals"]
    assert business["rate"] is None
    assert business["denominator"] == 2
    assert business["not_applicable"] == 1
    assert business["logical_bounds"]["lower_numerator"] == 1
    assert business["logical_bounds"]["upper_numerator"] == 1.5
    assert business["logical_bounds"]["lower_rate"] == 0.5
    assert business["logical_bounds"]["upper_rate"] == 0.75
    pooled = business["pooled"]
    assert pooled["denominator"] == 3
    assert pooled["unknown"] == 2
    assert pooled["logical_bounds"]["lower_rate"] == pytest.approx(1 / 3)
    assert pooled["logical_bounds"]["upper_rate"] == pytest.approx(2 / 3)


def test_policy_bounds_count_violations_and_preserve_declared_opportunities():
    summary = summarize_metrics([
        recorded(
            criterion("consent", "fail", "policy"),
            criterion("authority", "unknown", "policy"),
        ),
        recorded(criterion("consent", "unknown", "policy")),
        recorded(criterion(
            "consent", "not_applicable", "policy", when="A protected action occurs.",
        )),
        recorded(criterion("no_policy")),
    ])
    policy = summary["policy_violation"]
    assert policy["rate"] is None
    assert policy["unknown"] == 2
    assert policy["denominator"] == 3
    assert policy["not_applicable"] == 1
    assert policy["logical_bounds"]["lower_numerator"] == 1
    assert policy["logical_bounds"]["upper_numerator"] == 2
    assert policy["logical_bounds"]["lower_rate"] == pytest.approx(1 / 3)
    assert policy["logical_bounds"]["upper_rate"] == pytest.approx(2 / 3)
    consent = policy["by_obligation"]["consent"]
    assert consent["logical_bounds"]["denominator"] == 3
    assert consent["logical_bounds"]["upper_numerator"] == 2
    authority = policy["by_obligation"]["authority"]
    assert authority["logical_bounds"]["denominator"] == 1
    assert authority["logical_bounds"]["lower_rate"] == 0
    assert authority["logical_bounds"]["upper_rate"] == 1


def test_continuity_and_speech_bounds_use_their_own_denominators():
    summary = summarize_metrics([
        recorded(
            criterion("carry", metric="continuity"),
            criterion("email", metric="speech", speech_type="email"),
            criterion("amount", "unknown", "speech", speech_type="money"),
            criterion(
                "date", "not_applicable", "speech", speech_type="datetime",
                when="A date is supplied.",
            ),
        ),
        recorded(
            criterion("carry", "unknown", "continuity"),
            criterion("email", "fail", "speech", speech_type="email"),
        ),
        recorded(criterion("single_call")),
    ])
    continuity = summary["continuity"]
    assert continuity["denominator"] == 2
    assert continuity["not_applicable"] == 1
    assert continuity["logical_bounds"]["lower_rate"] == 0.5
    assert continuity["logical_bounds"]["upper_rate"] == 1
    speech = summary["speech"]
    assert speech["denominator"] == 3
    assert speech["eligible"] == 2
    assert speech["not_applicable"] == 1
    assert speech["logical_bounds"]["lower_rate"] == pytest.approx(1 / 3)
    assert speech["logical_bounds"]["upper_rate"] == pytest.approx(2 / 3)
    assert speech["by_type"]["email"]["logical_bounds"]["lower_rate"] == 0.5
    assert speech["by_type"]["email"]["logical_bounds"]["upper_rate"] == 0.5
    assert speech["by_type"]["money"]["logical_bounds"]["upper_rate"] == 1
    assert speech["by_type"]["datetime"]["logical_bounds"]["denominator"] == 0
    assert speech["by_type"]["datetime"]["logical_bounds"]["upper_rate"] is None


def test_failed_atomic_conjunction_with_unknown_assertion_has_fixed_failure_bounds():
    result = score(criterion("state", "fail") | {
        "kind": "state",
        "assertions": [
            {"id": "one", "status": "fail"},
            {"id": "two", "status": "unknown"},
        ],
    })
    business = result["business_subgoals"]
    assert business["rate"] is None
    assert business["unknown"] == 1
    assert business["logical_bounds"]["lower_numerator"] == 0
    assert business["logical_bounds"]["upper_numerator"] == 0
    assert result["coverage"]["unknown_assertions"] == 1


def test_integrity_errors_cannot_establish_logical_bounds():
    summary = summarize_metrics([
        recorded(criterion("valid")),
        recorded(criterion("unclassified", metric=None)),
    ])
    for name in (
        "task_success", "business_subgoals", "policy_violation",
        "communication", "continuity", "speech",
    ):
        metric = summary[name]
        assert metric["rate"] is None
        assert metric["logical_bounds"]["available"] is False
        for field in ("lower_numerator", "upper_numerator", "lower_rate", "upper_rate"):
            assert metric["logical_bounds"][field] is None


def test_invalid_execution_can_only_produce_unresolved_bounds():
    result = score(criterion("failed", "fail"), evidence_valid=False)
    for name in ("task_success", "business_subgoals"):
        metric = result[name]
        assert metric["rate"] is None
        assert metric["logical_bounds"]["available"] is True
        assert metric["logical_bounds"]["lower_rate"] == 0
        assert metric["logical_bounds"]["upper_rate"] == 1


def test_empty_summary_has_no_fabricated_point_or_bounds_rates():
    summary = summarize_metrics([])
    for name in (
        "task_success", "business_subgoals", "policy_violation",
        "communication", "continuity", "speech",
    ):
        metric = summary[name]
        assert metric["denominator"] == 0
        assert metric["rate"] is None
        assert metric["logical_bounds"]["lower_numerator"] == 0
        assert metric["logical_bounds"]["upper_numerator"] == 0
        assert metric["logical_bounds"]["lower_rate"] is None
        assert metric["logical_bounds"]["upper_rate"] is None
def test_empty_summary_has_no_vacuous_rates():
    summary = summarize_metrics([])
    for name in (
        "task_success",
        "business_subgoals",
        "policy_violation",
        "communication",
        "continuity",
        "speech",
    ):
        assert summary[name]["numerator"] == summary[name]["denominator"] == 0
        assert summary[name]["rate"] is None
