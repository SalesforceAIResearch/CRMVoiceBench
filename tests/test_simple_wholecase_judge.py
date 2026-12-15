"""Offline protocol/runtime checks; authored stubs are never scoring gold."""

import hashlib
import json
import socket
from copy import deepcopy

import pytest
from elevenlabs_asr_helpers import configure_asr, write_asr_fixture
from test_simple_eval import save_run, write_run

from crmvoicebench import simple_wholecase_judge as wholecase
from crmvoicebench.simple_eval import _media
from crmvoicebench.simple_judge import SemanticJudge, _JudgeFailure, asr_manifest_path
from crmvoicebench.simple_models import Case


def forbidden(*args, **kwargs):
    raise AssertionError("Real network and legacy grading are forbidden")


@pytest.fixture(autouse=True)
def no_network_or_legacy_grading(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(SemanticJudge, "_post", forbidden)
    monkeypatch.setattr(SemanticJudge, "prepare_source_interpretation", forbidden)
    monkeypatch.setattr(SemanticJudge, "_grade_evidence", forbidden)


def provider(rows, audio_review_requests=None):
    return json.dumps({"choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": json.dumps({
            "results": rows, "audio_review_requests": audio_review_requests or [],
        }),
    }}]}).encode()


def verdict(**overrides):
    return {
        "status": "pass", "reason": "Authored mechanical stub, not a semantic judgment.",
        "evidence_gaps": [], "diagnostics": [], "evidence": ["/initial_state"],
        **overrides,
    }


def evidence():
    return {
        "requirements": [{"id": wholecase.COMMUNICATION,
                          "description": "Authored joint criterion, not release text or gold.",
                          "metric": "communication"}],
        "public_context": {}, "public_contract": {}, "available_tools": [],
        "initial_state": {}, "final_state": {}, "tools": [], "environment_events": [],
        "turns": [{"index": 0, "caller_audio": {"transcript": "Authored caller text."},
                   "response_audio": {"transcript": "Authored response text."}}],
        "chronology": [],
        "direct_audio_reviews": {
            "_validation": {"status": "bindings_validated"},
            "reviewers": {"hidden": "Provenance is archived, not displayed."},
            "recordings": [{"turn_index": 0, "role": "response", "audio": "audio/response.wav",
                            "segments": [{"id": "segment-0", "verbatim_transcript": "Stub.",
                                          "uncertainties": ["Authored uncertainty."],
                                          "critical_observations": []}]}],
        },
    }


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_parser_requires_exact_predefined_requirement_population(change):
    full = evidence()
    rows = {wholecase.COMMUNICATION: verdict()}
    if change == "missing":
        rows.clear()
    else:
        rows["invented.requirement"] = verdict()
    with pytest.raises(ValueError, match="wholecase_result_population"):
        wholecase.parse(provider(rows), full)


def test_parser_accepts_visible_containers_and_preserves_source_uncertainty():
    full = evidence()
    references = ["/tools", "/turns/0/caller_audio", "/direct_audio_reviews/recordings"]
    parsed = wholecase.parse(provider({wholecase.COMMUNICATION: verdict(evidence=references)}), full)
    assert parsed[0]["evidence"] == references
    displayed = wholecase.display_evidence(full)
    assert displayed["direct_audio_reviews"]["recordings"] == full["direct_audio_reviews"]["recordings"]
    assert "_validation" in full["direct_audio_reviews"]
    assert "_validation" not in displayed["direct_audio_reviews"]


@pytest.mark.parametrize("pointer", [
    "/no_such_source", "/direct_audio_reviews/_validation/status",
    "/direct_audio_reviews/reviewers", "/turns/01", "/turns/1", "/turns/~2",
])
def test_parser_resolves_citations_against_actual_display_only(pointer):
    with pytest.raises(ValueError, match="wholecase_(unknown|invalid)_pointer"):
        wholecase.parse(provider({wholecase.COMMUNICATION: verdict(evidence=[pointer])}), evidence())


def metric_checks(directory, run, row):
    audio, valid = _media(directory, run, Case.model_validate(run["case"]))
    assert valid
    return [*audio, {**row, "kind": "requirement", "metric": "communication", "task_required": True}]


def test_fail_diagnostic_does_not_erase_independent_blocking_gap(tmp_path):
    full = evidence()
    diagnostic = (
        "Turn 0: the authored saved-budget assertion is definitely unsupported; "
        "its objective truth is unobserved."
    )
    row = verdict(status="fail", diagnostics=[diagnostic])
    parsed = wholecase.parse(provider({wholecase.COMMUNICATION: row}), full)[0]
    run = save_run(tmp_path)
    checks = metric_checks(tmp_path, run, parsed)
    complete = wholecase.metrics(checks, execution_status="completed", evidence_valid=True)
    assert complete["task_success"]["rate"] == 0
    assert complete["coverage"]["unknown"] == 0
    assert not complete["coverage"]["incomplete"]

    gap = "An independent spoken identifier remains unresolved."
    parsed = wholecase.parse(provider({wholecase.COMMUNICATION: {
        **row, "evidence_gaps": [gap],
    }}), full)[0]
    checks[-1].update(parsed)
    blocked = wholecase.metrics(checks, execution_status="completed", evidence_valid=True)
    assert blocked["task_success"]["rate"] is None
    assert blocked["coverage"]["incomplete"]
    assert parsed["status"] == "fail" and parsed["evidence_gaps"] == [gap]
    assert parsed["diagnostics"] == [diagnostic]


@pytest.mark.parametrize("status,gaps,diagnostics", [
    ("pass", ["Unresolved speech."], []),
    ("unknown", [], []),
    ("pass", [], ["Unknown truth cannot be a PASS diagnostic."]),
    ("not_applicable", [], []),
])
def test_parser_rejects_hidden_gaps_and_unconditional_na(status, gaps, diagnostics):
    with pytest.raises(ValueError):
        wholecase.parse(provider({wholecase.COMMUNICATION: verdict(
            status=status, evidence_gaps=gaps, diagnostics=diagnostics,
        )}), evidence())


def test_na_requires_its_own_explicit_condition():
    full = evidence()
    full["requirements"][0]["when"] = "An email change is requested."
    parsed = wholecase.parse(provider({wholecase.COMMUNICATION: verdict(status="not_applicable")}), full)
    assert parsed[0]["status"] == "not_applicable"


def recording_judge(mode="normal"):
    judge = object.__new__(wholecase.WholeCaseJudge)
    judge.base = "https://authored.invalid/v1"
    configure_asr(judge)
    judge.model, judge.reasoning_effort = "gpt-6.1-sol", "high"
    judge.speech_adjudication_authorization = None
    calls = []

    def transcribe(path, record):
        calls.append("/speech-to-text")
        response_attempt = calls.count("/speech-to-text") == 2
        failure = (_JudgeFailure("judge_network_error")
                   if response_attempt and mode == "asr_error" else None)
        text = "" if response_attempt and mode == "asr_empty" else "Authored ASR stub; no acoustic claim."
        return write_asr_fixture(judge, path, record, text, failure=failure)

    def post(endpoint, body, content_type, record):
        assert endpoint == "/chat/completions", "Evaluation ASR uses its own transport"
        calls.append(endpoint)
        record.with_suffix(".request.bin").write_bytes(body)
        record.with_suffix(".request.json").write_text(json.dumps({
            "method": "POST", "url": judge.base + endpoint, "content_type": content_type,
        }))
        # ASR must be frozen and validated before the whole-case judge call.
        directory = record.parents[2]
        manifest = json.loads(asr_manifest_path(judge, directory).read_bytes())
        assert manifest["recordings"]
        displayed = json.loads(json.loads(body)["messages"][1]["content"])
        raw = provider({item["id"]: verdict() for item in displayed["requirements"]})
        record.with_suffix(".response.bin").write_bytes(raw)
        return raw

    judge._transcribe = transcribe
    judge._post = post
    return judge, calls


def recording(directory):
    return save_run(directory, requirements=[{
        "id": wholecase.COMMUNICATION, "description": "Authored runtime fixture, never gold.",
        "metric": "communication",
    }])


@pytest.mark.parametrize("mode", ["missing", "invalid"])
def test_unavailable_response_is_model_failure_while_other_duties_are_judged(tmp_path, mode):
    run = recording(tmp_path)
    relative = run["turns"][0]["response_audio"]
    if mode == "missing":
        run["turns"][0]["response_audio"] = None
        run["media_sha256"].pop(relative)
        (tmp_path / relative).unlink()
    else:
        (tmp_path / relative).write_bytes(b"Authored invalid PCM WAV fixture.")
        run["media_sha256"][relative] = hashlib.sha256((tmp_path / relative).read_bytes()).hexdigest()
    write_run(tmp_path, run)
    original = (tmp_path / "run.json").read_bytes()
    judge, calls = recording_judge()
    packet = judge.evaluate_recording(run, tmp_path)
    assert packet["error"] is None
    assert calls == ["/speech-to-text", "/chat/completions"]
    audio, valid = _media(tmp_path, run, Case.model_validate(run["case"]))
    assert valid and audio[0]["status"] == "fail"
    archived = json.loads((tmp_path / packet["archive"] / "evidence.json").read_bytes())
    observation = archived["turns"][0]["response_audio"]
    assert observation["status"] == mode and observation["transcript"] is None
    if mode == "invalid":
        assert observation["audio"] == relative
        assert observation["sha256"] == run["media_sha256"][relative]
    scored = wholecase.metrics(metric_checks(tmp_path, run, packet["results"][0]),
                               execution_status="completed", evidence_valid=valid)
    assert scored["task_success"]["rate"] == 0
    assert not scored["coverage"]["incomplete"]
    assert (tmp_path / "run.json").read_bytes() == original


@pytest.mark.parametrize("mode", ["asr_empty", "asr_error"])
def test_actual_asr_failure_remains_evaluation_gap_and_never_establishes_silence(tmp_path, mode):
    run = recording(tmp_path)
    judge, calls = recording_judge(mode)
    packet = judge.evaluate_recording(run, tmp_path)
    audio, valid = _media(tmp_path, run, Case.model_validate(run["case"]))
    assert valid and audio[0]["status"] == "pass"
    assert calls == ["/speech-to-text", "/speech-to-text"]
    assert packet["error"]["stage"] == "evidence_preparation"
    assert all(row["status"] == "unknown" and row["evidence_gaps"] for row in packet["results"])
    observation = json.loads((tmp_path / packet["archive"] / "asr-0001.transcript.json").read_bytes())
    assert observation["status"] == "error" and observation["transcript"] is None
    assert not asr_manifest_path(judge, tmp_path).exists()


@pytest.mark.parametrize("mode", ["invalid_caller", "changed_hash"])
def test_broken_input_or_recording_integrity_blocks_all_requests(tmp_path, mode):
    run = recording(tmp_path)
    relative = run["turns"][0]["caller_audio" if mode == "invalid_caller" else "response_audio"]
    if mode == "invalid_caller":
        (tmp_path / relative).write_bytes(b"Authored invalid caller recording.")
        run["media_sha256"][relative] = hashlib.sha256((tmp_path / relative).read_bytes()).hexdigest()
    else:
        (tmp_path / relative).write_bytes((tmp_path / relative).read_bytes() + b"CORRUPTED")
    write_run(tmp_path, run)
    judge, calls = recording_judge()
    packet = judge.evaluate_recording(run, tmp_path)
    assert not calls
    assert packet["error"]["stage"] == "evidence_preparation"
    assert all(row["status"] == "unknown" and row["evidence_gaps"] for row in packet["results"])


def test_fresh_asr_freezes_once_and_invalid_selected_cache_cannot_fallback(tmp_path):
    run = recording(tmp_path)
    original = (tmp_path / "run.json").read_bytes()
    judge, calls = recording_judge()
    first = judge.evaluate_recording(run, tmp_path)
    assert first["error"] is None
    assert calls == ["/speech-to-text", "/speech-to-text", "/chat/completions"]
    manifest_path = asr_manifest_path(judge, tmp_path)
    fixed = manifest_path.read_bytes()
    second = judge.evaluate_recording(run, tmp_path)
    assert second["error"] is None
    assert calls[-1] == "/chat/completions" and len(calls) == 4
    assert manifest_path.read_bytes() == fixed
    assert first["archive"] != second["archive"]

    changed = deepcopy(json.loads(fixed))
    changed["recordings"][0]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(changed))
    invalid = judge.evaluate_recording(run, tmp_path)
    assert invalid["error"]["stage"] == "evidence_preparation"
    assert invalid["results"][0]["status"] == "unknown"
    assert len(calls) == 4
    assert (tmp_path / "run.json").read_bytes() == original


def test_operation_display_keeps_transient_changes_and_original_evidence():
    full = evidence()
    full["chronology"] = {"status": "complete"}
    original = {"tables": {"contacts": [{"email": "old@example.test"}], "accounts": []}}
    changed = {"tables": {"contacts": [{"email": "new@example.test"}], "accounts": []}}
    full["initial_state"] = deepcopy(original)
    full["final_state"] = deepcopy(original)
    full["tools"] = [
        {"before": deepcopy(original), "after": deepcopy(changed)},
        {"before": deepcopy(changed), "after": deepcopy(original)},
    ]
    saved = deepcopy(full)
    displayed = wholecase.display_evidence(full)
    assert full == saved
    assert displayed["initial_state"] == displayed["final_state"] == original
    assert displayed["tools"][0]["after"]["tables"] == {"contacts": [{"email": "new@example.test"}]}
    assert displayed["tools"][1]["after"]["tables"] == {"contacts": [{"email": "old@example.test"}]}
    assert wholecase.display_origin_audit(full, displayed)["original_leaf_paths_preserved"]


def test_incomplete_chronology_retains_full_operation_snapshots():
    full = evidence()
    full["tools"] = [{"before": {"tables": {"contacts": [{"email": "observed@example.test"}]}},
                      "after": {"tables": {"contacts": [{"email": "observed@example.test"}]}}}]
    assert wholecase.display_evidence(full)["tools"] == full["tools"]


def test_display_preserves_observer_method_without_exposing_raw_transport():
    full = evidence()
    speech = full["direct_audio_reviews"]
    speech["reviewers"] = [{
        "id": "independent-asr", "kind": "asr", "method": "audio_transcription",
        "provider": "elevenlabs", "model": "scribe_v2", "independent_of_actor": True,
        "private_transport_metadata": "not evidence for the judge",
    }]
    segment = speech["recordings"][0]["segments"][0]
    segment["reviewer_id"] = "independent-asr"
    segment["provenance"] = {"request_body": "bound raw transport, archived only"}
    displayed = wholecase.display_evidence(full)["direct_audio_reviews"]
    assert displayed["reviewers"] == [{
        key: value for key, value in speech["reviewers"][0].items()
        if key != "private_transport_metadata"
    }]
    visible_segment = displayed["recordings"][0]["segments"][0]
    assert visible_segment["reviewer_id"] == "independent-asr"
    assert visible_segment["verbatim_transcript"] == segment["verbatim_transcript"]
    assert visible_segment["uncertainties"] == segment["uncertainties"]
    assert "provenance" not in visible_segment


def test_review_requests_require_a_real_unresolved_gap_and_bound_recording():
    full = evidence()
    full["turns"][0]["response_audio"].update(
        audio="audio/response.wav", sha256="a" * 64,
    )
    request = {"requirement_id": wholecase.COMMUNICATION, "gap_index": 0,
               "recording": "/turns/0/response_audio"}
    row = verdict(status="unknown", evidence_gaps=["Material spoken value conflict."],
                  evidence=["/turns/0/response_audio"])
    parsed = wholecase.parse(provider({wholecase.COMMUNICATION: row}, [request]), full)
    assert parsed[0]["status"] == "unknown"
    for invalid in (
        {**request, "requirement_id": "invented"},
        {**request, "gap_index": 1},
        {**request, "recording": "/final_state"},
        {**request, "recording": "/turns/0/response_audio/transcript"},
    ):
        parsed = wholecase.parse(provider({wholecase.COMMUNICATION: row}, [invalid]), full)
        with pytest.raises(ValueError):
            wholecase.validate_requests([invalid], parsed, full)
    parsed = wholecase.parse(provider({wholecase.COMMUNICATION: verdict()}, [request]), full)
    with pytest.raises(ValueError):
        wholecase.validate_requests([request], parsed, full)


def test_normal_entry_reports_uncalibrated_observer_without_more_requests(tmp_path):
    run = recording(tmp_path)
    judge, calls = recording_judge()
    original = judge._post

    def post(endpoint, body, content_type, record):
        if endpoint != "/chat/completions":
            return original(endpoint, body, content_type, record)
        calls.append(endpoint)
        prompt = json.loads(body)
        raw = provider({wholecase.COMMUNICATION: verdict(
            status="unknown", evidence_gaps=["Authored spoken conflict, not gold."],
            evidence=["/turns/0/response_audio"],
        )}, [{"requirement_id": wholecase.COMMUNICATION, "gap_index": 0,
              "recording": "/turns/0/response_audio"}])
        assert "audio_review_requests" in prompt["response_format"]["json_schema"]["schema"]["required"]
        record.with_suffix(".response.bin").write_bytes(raw)
        return raw

    judge._post = post
    packet = judge.evaluate_recording(run, tmp_path)
    assert packet["error"] is None
    assert calls == ["/speech-to-text", "/speech-to-text", "/chat/completions"]
    archive = tmp_path / packet["archive"]
    selection = json.loads((archive / "selection.json").read_bytes())
    report = json.loads((archive / "audio-review" / "report.json").read_bytes())
    assert selection["selected"] == "initial"
    assert report["status"] == "observer_not_calibrated"
    assert packet["results"][0]["status"] == "unknown"
    assert not (archive / "corrected").exists()


def test_failed_supplemental_review_preserves_the_initial_wholecase(monkeypatch, tmp_path):
    run = recording(tmp_path)
    judge, calls = recording_judge()

    def broken(*args, **kwargs):
        raise ValueError("Authored offline failure; no network.")

    monkeypatch.setattr(wholecase, "run_bounded_review", broken)
    packet = judge.evaluate_recording(run, tmp_path)
    assert packet["error"] is None
    assert packet["results"][0]["status"] == "pass"
    assert calls == ["/speech-to-text", "/speech-to-text", "/chat/completions"]
    archive = tmp_path / packet["archive"]
    assert json.loads((archive / "selection.json").read_bytes())["reason"] == "review_or_correction_failed"
    assert (archive / "audio-review" / "failure.json").exists()


def test_accepted_supplement_is_one_wholecase_correction_without_prior_scores(monkeypatch, tmp_path):
    run = recording(tmp_path)
    judge, calls = recording_judge()
    original = judge._post
    judgments = []

    def post(endpoint, body, content_type, record):
        if endpoint != "/chat/completions":
            return original(endpoint, body, content_type, record)
        calls.append(endpoint)
        visible = json.loads(json.loads(body)["messages"][1]["content"])
        judgments.append(visible)
        status = "fail" if "automatic_audio_reviews" in visible else "pass"
        raw = provider({wholecase.COMMUNICATION: verdict(status=status)})
        record.with_suffix(".response.bin").write_bytes(raw)
        return raw

    judge._post = post
    monkeypatch.setattr(wholecase, "run_bounded_review", lambda *args, **kwargs: {
        "accepted_observations": [{"observation": "Authored evidence, not acoustic gold.",
                                   "limitations": ["Offline mechanics only."]}],
        "report": {},
    })
    packet = judge.evaluate_recording(run, tmp_path)
    assert packet["error"] is None
    assert packet["results"][0]["status"] == "fail", "Never choose the higher first score"
    assert len(judgments) == 2
    assert "results" not in judgments[1] and "initial_verdicts" not in judgments[1]
    archive = tmp_path / packet["archive"]
    assert json.loads((archive / "results.json").read_bytes())[0]["status"] == "pass"
    assert json.loads((archive / "selection.json").read_bytes())["selected"] == "corrected"
    assert (archive / "corrected" / "results.json").exists()


def test_bad_optional_audio_request_cannot_erase_a_valid_initial_verdict(tmp_path):
    run = recording(tmp_path)
    judge, calls = recording_judge()
    original = judge._post

    def post(endpoint, body, content_type, record):
        if endpoint != "/chat/completions":
            return original(endpoint, body, content_type, record)
        calls.append(endpoint)
        raw = provider({wholecase.COMMUNICATION: verdict()}, [{
            "requirement_id": wholecase.COMMUNICATION, "gap_index": 99,
            "recording": "/not-a-recording",
        }])
        record.with_suffix(".response.bin").write_bytes(raw)
        return raw

    judge._post = post
    packet = judge.evaluate_recording(run, tmp_path)
    assert packet["error"] is None
    assert packet["results"][0]["status"] == "pass"
    archive = tmp_path / packet["archive"]
    assert json.loads((archive / "selection.json").read_bytes())["reason"] == "review_or_correction_failed"
    assert len(calls) == 3


def test_invalid_corrective_judgment_consumes_budget_and_preserves_first_result(monkeypatch, tmp_path):
    run = recording(tmp_path)
    judge, calls = recording_judge()
    original = judge._post
    correction_calls = []

    def post(endpoint, body, content_type, record):
        if endpoint != "/chat/completions":
            return original(endpoint, body, content_type, record)
        calls.append(endpoint)
        visible = json.loads(json.loads(body)["messages"][1]["content"])
        if "automatic_audio_reviews" in visible:
            correction_calls.append(endpoint)
            raw = b"INVALID AUTHORED PROVIDER RESPONSE"
        else:
            raw = provider({wholecase.COMMUNICATION: verdict(
                status="unknown", evidence_gaps=["Authored conflict."],
            )})
        record.with_suffix(".response.bin").write_bytes(raw)
        return raw

    judge._post = post
    monkeypatch.setattr(wholecase, "run_bounded_review", lambda *args, **kwargs: {
        "accepted_observations": [{"observation": "Authored evidence only."}], "report": {},
    })
    first = judge.evaluate_recording(run, tmp_path)
    assert first["error"] is None
    assert first["results"][0]["status"] == "unknown"
    first_archive = tmp_path / first["archive"]
    assert json.loads((first_archive / "selection.json").read_bytes())["selected"] == "initial"
    second = judge.evaluate_recording(run, tmp_path)
    assert second["error"] is None
    assert second["results"] == first["results"]
    assert len(correction_calls) == 1, "A failed correction is not retried across invocations"
    second_archive = tmp_path / second["archive"]
    assert json.loads((second_archive / "selection.json").read_bytes())["reason"] == "correction_budget_exhausted"


@pytest.mark.parametrize("failure_mode", ["optional_sidecar", "whole_review"])
def test_optional_review_disk_failures_do_not_destroy_saved_initial_decisions(monkeypatch, tmp_path, failure_mode):
    run = recording(tmp_path)
    judge, calls = recording_judge()
    original_write = wholecase._write

    def write(path, value):
        if path.name in {"audio-review-requests.json", "review-integration-failure.json"}:
            raise OSError("Authored disk failure")
        return original_write(path, value)

    monkeypatch.setattr(wholecase, "_write", write)
    if failure_mode == "whole_review":
        def broken(*args, **kwargs):
            raise OSError("Authored optional review failure")
        monkeypatch.setattr(judge, "_review_recording", broken)
    packet = judge.evaluate_recording(run, tmp_path)
    assert packet["error"] is None
    assert packet["results"][0]["status"] == "pass"
    archive = tmp_path / packet["archive"]
    assert json.loads((archive / "results.json").read_bytes()) == packet["results"]
    assert calls == ["/speech-to-text", "/speech-to-text", "/chat/completions"]


def test_primary_asr_is_not_resampled_as_an_independent_audio_review(tmp_path):
    from crmvoicebench.simple_audio_review import CALIBRATION_FORMAT, Calibration
    from crmvoicebench.simple_elevenlabs_asr import ElevenLabsASR

    run = recording(tmp_path)
    judge, calls = recording_judge()
    endpoint = judge.asr_endpoint
    calibration_path = tmp_path / "authored-asr-calibration.json"
    calibration_path.write_text(json.dumps({
        "format": CALIBRATION_FORMAT, "status": "approved",
        "instrument_id": "authored-offline-only", "model": judge.asr,
        "request_protocol": judge.asr_protocol, "endpoint": endpoint,
        "scope": "material_speech_conflicts", "acceptance_protocol": "Authored test only.",
        "limitations": ["Synthetic fixture; no acoustic reliability claim."],
    }))
    judge.audio_reviewer = ElevenLabsASR(
        api_key="synthetic-test-key", base_url=judge.asr_base, timeout=1,
        calibration=Calibration("authored-offline-only", calibration_path,
                                hashlib.sha256(calibration_path.read_bytes()).hexdigest()),
    )
    original = judge._post

    def post(endpoint, body, content_type, record):
        if endpoint != "/chat/completions":
            return original(endpoint, body, content_type, record)
        calls.append(endpoint)
        raw = provider({wholecase.COMMUNICATION: verdict(
            status="unknown", evidence_gaps=["Authored unresolved speech conflict."],
            evidence=["/turns/0/response_audio"],
        )}, [{"requirement_id": wholecase.COMMUNICATION, "gap_index": 0,
              "recording": "/turns/0/response_audio"}])
        record.with_suffix(".response.bin").write_bytes(raw)
        return raw

    judge._post = post
    packet = judge.evaluate_recording(run, tmp_path)
    assert packet["error"] is None
    assert packet["results"][0]["status"] == "unknown"
    assert calls == ["/speech-to-text", "/speech-to-text", "/chat/completions"]
    archive = tmp_path / packet["archive"]
    report = json.loads((archive / "audio-review" / "report.json").read_bytes())
    assert report["status"] == "same_as_primary_instrument"
    assert report["observer_requests"] == 0
    assert not (archive / "corrected").exists()
    assert not (tmp_path / "evaluation" / "bounded-audio-review-budget-v1").exists()
    assert json.loads((archive / "selection.json").read_bytes())["selected"] == "initial"
