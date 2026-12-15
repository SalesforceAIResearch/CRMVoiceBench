"""Small request projections; only the complete original-evidence result is a grade.

Projection and merge never issue requests, replace extraction, or provide fallback scores.
Per-batch boundaries/aggregate checks are deliberately weaker than final _results.
"""
from copy import deepcopy

from .simple_claim_decisions import grouped_requirements
from .simple_claims import whole_claim_enabled
from .simple_world_facts import ordinary_world_fact_evidence

FACETS = {"communication.factual_accuracy", "communication.evidence_grounding"}
CLAIM_KEYS = {"claim_ledger", "claim_sources", "claim_speech_context",
              "source_interpretation", "interpretation_targets", "readonly_claim_context"}


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _claims(ledger):
    return [c for r in ledger["responses"] for c in r["claims"]]


def project_batches(evidence):
    """Caller must validate original full ledger/context/interpretation first.

    Every response, including zero-claim responses, gets an F/G request so that
    its original response sources still receive an extraction coverage audit.
    Other turns remain original contextual evidence at unchanged JSON pointers.
    """
    _need("active_grading_turns" not in evidence and "readonly_claim_context" not in evidence,
          "nested_grading_projection")
    ordinary = [r for r in evidence["requirements"] if r["id"] not in FACETS]
    facets = [r for r in evidence["requirements"] if r["id"] in FACETS]
    batches = []
    if ordinary:
        part = {k: deepcopy(v) for k, v in evidence.items() if k not in CLAIM_KEYS}
        # Caller facts remain F-only; explicit task-owner definitions may
        # resolve objective business ownership without changing pointers.
        part.pop("world_facts", None)
        part.update(deepcopy(ordinary_world_fact_evidence(evidence)))
        part["requirements"] = deepcopy(ordinary)
        batches.append(("business", part))
    if not facets:
        _need("claim_ledger" not in evidence, "ledger_without_factual_requirements")
        return batches
    _need("communication.factual_accuracy" in {r["id"] for r in facets},
          "turn_batch_requires_factual_facet")
    ledger = evidence["claim_ledger"]
    turns = [r["turn_index"] for r in ledger["responses"]]
    _need(turns and len(turns) == len(set(turns))
          and all(type(t) is int and t >= 0 for t in turns), "invalid_batch_turns")
    for turn in turns:
        part = deepcopy(evidence)
        part["requirements"] = deepcopy(facets)
        part["active_grading_turns"] = [turn]
        part["readonly_claim_context"] = {"claim_ledger": deepcopy(ledger)}
        for response in part["claim_ledger"]["responses"]:
            if response["turn_index"] != turn:
                for field in response.keys() - {"turn_index"}:
                    _need(type(response[field]) is list, "unexpected_response_projection_field")
                    response[field] = []
        selected = {c["id"] for c in _claims(part["claim_ledger"])}
        if "claim_speech_context" in part:
            part["claim_speech_context"]["claims"] = [
                c for c in part["claim_speech_context"]["claims"] if c["claim_id"] in selected]
        if "interpretation_targets" in part:
            part["interpretation_targets"] = [
                t for t in part["interpretation_targets"] if t["claim_id"] in selected]
        # The interpretation envelope and its full source/ledger hashes stay
        # original. Only final _results validates it against the complete ledger.
        batches.append((f"turn-{turn:04d}", part))
    return batches


def _conjunction(statuses):
    _need(all(type(s) is str and s in {"pass", "fail", "unknown"} for s in statuses),
          "invalid_batch_child_status")
    return ("not_applicable" if not statuses else "fail" if "fail" in statuses
            else "unknown" if "unknown" in statuses else "pass")


def check_batch_value(value, projection):
    """Check exact keyed rows/scope/parent without rebinding or fixing the wire.

    Full field, citation, time, echo, note, gap, applicability and typed-issue
    validation is deferred to existing _results on original complete evidence.
    """
    has_ledger = "claim_ledger" in projection
    whole_claim = whole_claim_enabled(projection)
    _need(type(value) is dict and set(value) == (
        {"results", "ledger_issues", "note_dispositions"} if has_ledger else {"results"}),
        "invalid_batch_packet")
    ids = [r["id"] for r in projection["requirements"]]
    rows = value["results"]
    _need(type(rows) is dict and set(rows) == set(ids), "invalid_batch_requirement_ids")
    for identifier in ids:
        row = rows[identifier]
        fields = {"id", "status", "reason", "evidence_gaps", "assertions"}
        if has_ledger and grouped_requirements(projection["requirements"]):
            fields.add("comparison_gaps")
        _need(type(row) is dict and set(row) == fields and row.get("id") == identifier
              and type(row.get("reason")) is str and row["reason"].strip(), "batch_row_shape_mismatch")
        if not has_ledger:
            continue
        claims = _claims(projection["claim_ledger"])
        assertions = row.get("assertions")
        _need(type(assertions) is list and all(type(a) is dict for a in assertions)
              and all(type(a.get("claim_id")) is str for a in assertions)
              and len(assertions) == len(claims)
              and {a["claim_id"] for a in assertions} == {c["id"] for c in claims},
              "batch_claim_population_mismatch")
        statuses = []
        by_id = {a["claim_id"]: a for a in assertions}
        for claim in claims:
            assertion = by_id[claim["id"]]
            if "value_content" in claim and not whole_claim:
                checks = assertion.get("value_checks")
                _need(type(checks) is list and all(type(v) is dict for v in checks)
                      and all(type(v.get("value_id")) is str for v in checks)
                      and len(checks) == len(claim["value_content"])
                      and {v["value_id"] for v in checks}
                      == {v["id"] for v in claim["value_content"]}, "batch_value_population_mismatch")
                parts = [assertion.get("predicate"), *checks]
                _need(all(type(p) is dict for p in parts), "invalid_batch_parts")
                statuses.extend(p.get("status") for p in parts)
            else:
                statuses.append(assertion.get("status"))
        _need(row.get("status") == _conjunction(statuses), "inconsistent_batch_facet_parent")
        gaps = row.get("evidence_gaps")
        _need(type(gaps) is list and all(type(g) is str and g.strip() for g in gaps)
              and len(gaps) == len(set(gaps))
              and ((bool(gaps) or "unknown" not in statuses)
                   and (not gaps or row["status"] in {"fail", "unknown"})
                   if whole_claim else bool(gaps) == ("unknown" in statuses)),
              "inconsistent_batch_facet_gaps")
    if has_ledger:
        active = projection["active_grading_turns"]
        for key in ("ledger_issues", "note_dispositions"):
            _need(type(value[key]) is list and all(type(i) is dict
                  and type(i.get("turn_index")) is int and i["turn_index"] in active
                  for i in value[key]), "batch_diagnostic_outside_active_turn")
    return deepcopy(value)


def merge_batch_values(evidence, completed):
    """Return a full keyed wire packet, never canonical validated model scores.

    completed is the exact project_batches order, each (batch_id, raw_value).
    Missing batches/rows/claims are errors, never filled from old grades.
    """
    planned = project_batches(evidence)
    _need([key for key, _ in completed] == [key for key, _ in planned],
          "incomplete_or_reordered_batch_population")
    checked = [(key, p, check_batch_value(value, p))
               for (key, p), (_, value) in zip(planned, completed, strict=True)]
    output = {"results": {}}
    for key, _, value in checked:
        if key == "business":
            output["results"].update(deepcopy(value["results"]))
    if "claim_ledger" not in evidence:
        return output
    output.update(ledger_issues=[], note_dispositions=[])
    turn_values = [(p["active_grading_turns"][0], v) for key, p, v in checked if key != "business"]
    for facet in (r["id"] for r in evidence["requirements"] if r["id"] in FACETS):
        rows = [(turn, v["results"][facet]) for turn, v in turn_values]
        assertions = [deepcopy(a) for _, row in rows for a in row["assertions"]]
        expected = [c["id"] for c in _claims(evidence["claim_ledger"])]
        by_id = {a["claim_id"]: a for a in assertions}
        _need(len(assertions) == len(by_id) == len(expected) and set(by_id) == set(expected),
              "merged_claim_population_mismatch")
        assertions = [by_id[identifier] for identifier in expected]
        statuses = [row["status"] for _, row in rows if row["status"] != "not_applicable"]
        row = {"id": facet, "assertions": assertions, "status": _conjunction(statuses),
               "reason": "\n".join(f"Turn {turn}: {r['reason']}" for turn, r in rows),
               "evidence_gaps": list(dict.fromkeys(g for _, r in rows for g in r["evidence_gaps"]))}
        if "comparison_gaps" in rows[0][1]:
            row["comparison_gaps"] = [deepcopy(g) for _, r in rows for g in r["comparison_gaps"]]
        output["results"][facet] = row
    for _, value in turn_values:
        output["ledger_issues"].extend(deepcopy(value["ledger_issues"]))
        output["note_dispositions"].extend(deepcopy(value["note_dispositions"]))
    return output


def grading_batches(evidence):
    return project_batches(evidence)


def validate_batch_packet(batch_evidence, packet):
    return check_batch_value(packet, batch_evidence)


def merge_grading_packets(full_evidence, batches, packets):
    expected = project_batches(full_evidence)
    _need(batches == expected, "batch_projection_drift")
    _need(len(batches) == len(packets), "incomplete_batch_packet_population")
    return merge_batch_values(full_evidence, [(name, packet)
                              for (name, _), packet in zip(batches, packets, strict=True)])
