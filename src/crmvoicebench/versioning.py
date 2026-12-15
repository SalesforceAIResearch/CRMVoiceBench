from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from datetime import UTC, date, datetime
from enum import Enum
from json.encoder import encode_basestring_ascii
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel

from crmvoicebench.types import (
    FrozenDict,
    RawNonFiniteFloat,
    RawOversizedInteger,
    encode_oversized_integer,
)

BENCHMARK_VERSION: Final = "0.1.0"
EVALUATOR_VERSION: Final = "0.2.0"
SCHEMA_VERSION: Final = "1.0.0"
RUN_ARTIFACT_VERSION_V1: Final = "run_artifact_v1"
RUN_ARTIFACT_VERSION_V2: Final = "run_artifact_v2"
RUN_ARTIFACT_VERSION_V3: Final = "run_artifact_v3"
SCENARIO_SPEC_VERSION_V1: Final = "scenario_spec_v1"
SCENARIO_SPEC_VERSION_V2: Final = "scenario_spec_v2"
SCENARIO_SPEC_VERSION_V3: Final = "scenario_spec_v3"
TRAJECTORY_ARTIFACT_VERSION_V1: Final = "trajectory_artifact_v1"
TRAJECTORY_ARTIFACT_VERSION_V2: Final = "trajectory_artifact_v2"
TRAJECTORY_ARTIFACT_VERSION: Final = TRAJECTORY_ARTIFACT_VERSION_V2
TRAJECTORY_ARTIFACT_VERSION_V3: Final = "trajectory_artifact_v3"
VOICE_PROTOCOL_VERSION_V3: Final = "voice_protocol_v3"
STREAM_PROTOCOL_VERSION_V3: Final = "crmvoicebench_stream_v3"
EXTERNAL_TOOL_PROTOCOL_VERSION_V3: Final = "crmvoicebench_external_tool_v3"
EVALUATION_MATRIX_VERSION_V3: Final = "crmvoicebench_evaluation_matrix_v3"

type JsonScalar = None | bool | int | float | str
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class ArtifactVersions:
    benchmark_version: str
    evaluator_version: str
    schema_version: str


CURRENT_VERSIONS: Final = ArtifactVersions(
    benchmark_version=BENCHMARK_VERSION,
    evaluator_version=EVALUATOR_VERSION,
    schema_version=SCHEMA_VERSION,
)


def normalize_json_payload(value: object) -> JsonValue:
    if isinstance(value, RawNonFiniteFloat):
        return {
            "__crmvoicebench_internal_node__": "nonfinite_float",
            "value": value.value,
        }
    if isinstance(value, RawOversizedInteger):
        return {
            "__crmvoicebench_internal_node__": "oversized_integer",
            "sign": value.sign,
            "bit_length": value.bit_length,
            "byte_length": value.byte_length,
            "magnitude_sha256": value.magnitude_sha256,
            "status": value.status,
        }
    if isinstance(value, BaseModel):
        return normalize_json_payload(value.model_dump(mode="python", warnings="error"))
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: normalize_json_payload(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Enum):
        return normalize_json_payload(value.value)
    if isinstance(value, datetime):
        if value.utcoffset() is not None:
            return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float values are not supported")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("JSON object keys must be strings")
            normalized[key] = normalize_json_payload(item)
        return normalized
    if isinstance(value, (list, tuple)):
        return [normalize_json_payload(item) for item in value]
    if isinstance(value, (set, frozenset)):
        normalized_items = [normalize_json_payload(item) for item in value]
        return sorted(normalized_items, key=_canonical_json_text)
    if isinstance(value, Path):
        return value.as_posix()
    msg = f"unsupported JSON payload type: {type(value).__name__}"
    raise TypeError(msg)


def asserted_value_matches(actual: object, expected: object) -> bool:
    """Compare declared scenario state against observed world state.

    Scalars keep plain equality, so no existing comparison changes. A
    collection or an instant is compared through the payload normalizer
    instead: a snapshot stores a JSON list column as a tuple and a datetime
    column without its offset, neither of which equals the list or the aware
    datetime a spec declares.
    """

    # JSON scenario assertions represent instants as ISO text. Interpret that
    # text only opposite a real datetime column; ordinary text remains exact.
    if isinstance(actual, datetime) and isinstance(expected, str):
        try:
            expected = datetime.fromisoformat(expected)
        except ValueError:
            return False
    elif isinstance(expected, datetime) and isinstance(actual, str):
        try:
            actual = datetime.fromisoformat(actual)
        except ValueError:
            return False
    if _is_scalar(actual) and _is_scalar(expected):
        return actual == expected
    return _canonical_json_text(
        normalize_json_payload(_utc_naive(actual))
    ) == _canonical_json_text(normalize_json_payload(_utc_naive(expected)))


def _is_scalar(value: object) -> bool:
    return value is None or isinstance(value, (bool, int, float, str))


def _utc_naive(value: object) -> object:
    """Restate every instant as the UTC wall clock a snapshot column stores."""

    if isinstance(value, datetime):
        if value.utcoffset() is None:
            return value
        return value.astimezone(UTC).replace(tzinfo=None)
    if isinstance(value, Mapping):
        return {key: _utc_naive(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_utc_naive(item) for item in value]
    return value


def canonical_json_bytes(payload: object) -> bytes:
    canonical = _typed_canonical_node(payload)
    return json.dumps(
        canonical,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def content_sha256(payload: object) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def public_json_sha256(payload: object) -> str:
    return hashlib.sha256(
        _canonical_json_text(normalize_json_payload(payload)).encode("utf-8")
    ).hexdigest()


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_json_text(payload: JsonValue) -> str:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _typed_canonical_node(value: object, *, depth: int = 0) -> JsonValue:
    if depth >= 64:
        raise ValueError("typed canonical payload exceeds maximum depth")
    type_name = f"{type(value).__module__}.{type(value).__qualname__}"
    if isinstance(value, RawNonFiniteFloat):
        return {
            "domain": "internal_nonfinite_float",
            "type": type_name,
            "value": value.value,
        }
    if isinstance(value, RawOversizedInteger):
        return {
            "bit_length_hex": hex(value.bit_length),
            "byte_length_hex": hex(value.byte_length),
            "domain": "internal_oversized_integer",
            "magnitude_sha256": value.magnitude_sha256,
            "sign": value.sign,
            "status": value.status,
            "type": type_name,
        }
    if isinstance(value, BaseModel):
        model_fields = type(value).model_fields
        field_names = sorted(model_fields)
        operation_fields_v1 = {
            "crmvoicebench.native_speech_pipeline_v12.NativeSpeechScorerIdentityV12": {
                "public_case_alias_format_policy",
            },
            "crmvoicebench.research_legacy_speech.LegacySpeechIdentity": {
                "public_case_alias_format_policy",
            },
            "crmvoicebench.research_voice.ResearchVoiceConfiguration": {
                "evaluator_policy", "native_evaluator_v12",
            },
            "crmvoicebench.semantic_scoring_v3.SpeechBehaviorScoreV3": {
                "current_assertion_support", "evaluator_policy",
                "evaluator_identity_sha256", "evaluator_artifact_sha256",
            },
            "crmvoicebench.semantic_scoring_v3.FrozenSpeechScorerIdentityV3": {
                "semantic_text_normalization",
                "entity_text_normalization",
                "entity_surface_matching",
                "communication_value_normalization",
            },
            "crmvoicebench.speech_inference_archive_v3.ScorerInferenceObservationV3": {
                "semantic_text_normalization"
            },
            "crmvoicebench.audio_assets_v3.CallerAudioReferenceV3": {
                "typed_entity_surfaces_v1",
                "spoken_entity_matching_v3",
            },
            "crmvoicebench.v3_audio_validation.AutomatedAudioArtifactContractV3": {
                "typed_entity_surfaces_v1",
                "spoken_entity_matching_v3",
            },
            "crmvoicebench.audio_host_dependencies_v3.ElevenLabsMediaServiceProfileV3": {
                "budget_operation_id"
            },
            "crmvoicebench_sdk.scenarios_v3.PublicPolicyV3": {
                "quote_discount_approval_v1"
            },
            "crmvoicebench.candidate_v3.CompiledExecutionPolicyV3": {
                "quote_discount_approval_v1"
            },
            "crmvoicebench_sdk.scenarios_v3.EvaluatorViewV3": {
                "ordinary_source_measurements_v2",
                "ordinary_source_runtime_v2",
                "source_branch_runtime_v1",
            },
            "crmvoicebench.artifacts_v3.EpisodeEvidenceV3": {
                "ordinary_source_proof_v2",
                "source_branch_proof_v1",
            },
            "crmvoicebench.scoring_v3.EpisodeHardGateScoreV3": {
                "source_hard_gate_outcomes_v2",
                "source_branch_hard_gate_outcomes_v1",
            },
            "crmvoicebench.host_dependencies_v3.StandardHostManifestV3": {
                "scorer_provider",
                "ordinary_source_selections_v2",
                "ordinary_source_selection_index_v2",
                "source_branch_selections_v1",
                "source_branch_selection_index_v1",
            },
            "crmvoicebench.results_v3.ResultSourceV3": {
                "ordinary_static_selections_v2",
                "source_branch_static_selections_v1",
            },
            "crmvoicebench_sdk.scenarios_v3.AgentSessionContextV3": {
                "operation_retry_contract_v1",
                "operation_scope_v1",
                "source_origin_observations_v2",
                "external_origin_recovery_contract_v1",
                "external_origin_recovery_scope_v1",
                "external_origin_observations_v1",
            },
            "crmvoicebench_sdk.scenarios_v3.ScenarioSpecV3": {
                "operation_retry_contract_v1",
                "external_origin_recovery_contract_v1",
            },
            "crmvoicebench.streaming_protocol_v3.SessionStartPayload": {
                "operation_retry_host_binding_v1",
                "external_origin_recovery_host_binding_v1",
            },
            "crmvoicebench.streaming_protocol_v3.ToolCallPayload": {
                "retry_receipt_v1",
                "external_origin_capability_v1",
            },
            "crmvoicebench.streaming_protocol_v3.ToolResultPayload": {
                "operation_receipt_v1",
                "operation_request_v1",
                "external_origin_capability_v1",
                "external_origin_request_v1",
                "external_origin_recovery_decision_v1",
            },
            "crmvoicebench.streaming_protocol_v3.ErrorPayload": {
                "operation_retry_rejection_v1",
                "external_origin_recovery_rejection_v1",
            },
            "crmvoicebench.voice_session_broker.BrokerToolRequest": {
                "external_origin_capability_v1"
            },
            "crmvoicebench.execution_v3.ToolCallV3": {
                "retry_receipt_v1",
                "external_origin_capability_v1",
            },
            "crmvoicebench.candidate_v3.CompiledProgramWorldV3": {
                "source_initial_authority_v1",
                "operation_retry_executor_v1",
                "source_origin_plan_v2",
                "external_origin_recovery_plan_v1",
            },
            "crmvoicebench.history_archive_v37.HistoryArchiveManifestV37": {
                "external_origin_recovery_evidence_v1"
            },
            "crmvoicebench.candidate_v3.ProgramSpecV3": {
                "source_initial_authority_v1",
                "source_origin_v2",
                "external_origin_recovery_v1",
            },
        }.get(type_name, set())
        field_names = [
            name
            for name in field_names
            if name not in operation_fields_v1 or getattr(value, name, None) is not None
        ]
        # Optional account-quota extensions must preserve earlier network
        # policy/socket identities when the extension is absent. Present
        # quota evidence remains covered by the typed hash.
        quota_extension = {
            "crmvoicebench.billing_enforcement_v3.ExecutableRequestLimitV3": "elevenlabs_quota",
            "crmvoicebench.billing_enforcement_v3.NetworkSocketReservationV3": "quota_admission",
        }.get(type_name)
        if quota_extension and getattr(value, quota_extension, None) is None:
            field_names = [name for name in field_names if name != quota_extension]
        if (
            type_name == "crmvoicebench.billing_enforcement_v3.ExecutableRequestLimitV3"
            and getattr(value, "funded_endpoint", None) is None
        ):
            field_names = [name for name in field_names if name != "funded_endpoint"]
        if type_name == "crmvoicebench.types.WorldSnapshot":
            # Preserve persisted V1/V2 and legacy V3 model hashes exactly. A
            # present V3 sidecar remains part of both model and JSON domains.
            field_names = [
                name
                for name in field_names
                if name
                not in {
                    "read_storage_v3",
                    "approval_authority_v3",
                    "caller_authority_v3",
                    "quote_discount_approval_v1",
                }
                or getattr(value, name, None) is not None
            ]
        if (
            type_name == "crmvoicebench.artifacts_v3.EpisodeEvidenceV3"
            and getattr(value, "history_evidence_v36", None) is None
        ):
            field_names = [
                name for name in field_names if name != "history_evidence_v36"
            ]
        if (
            type_name == "crmvoicebench.artifacts_v3.EpisodeEvidenceV3"
            and getattr(value, "history_evidence_v37", None) is None
        ):
            field_names = [
                name for name in field_names if name != "history_evidence_v37"
            ]
        if (
            type_name == "crmvoicebench.artifacts_v3.EpisodeEvidenceV3"
            and getattr(value, "caller_authority_events_v3", None) is None
        ):
            field_names = [
                name for name in field_names if name != "caller_authority_events_v3"
            ]
        if (
            type_name
            in {
                "crmvoicebench.candidate_v3.ProgramSpecV3",
                "crmvoicebench.candidate_v3.CompiledProgramWorldV3",
            }
            and getattr(value, "caller_authority", None) is None
        ):
            field_names = [name for name in field_names if name != "caller_authority"]
        if (
            type(value).__module__ == "crmvoicebench.voice_protocol"
            and type(value).__qualname__ == "PublicObservation"
            and getattr(value, "provenance", None) is None
            and not getattr(value, "contract_id", "")
            and not getattr(value, "contract_sha256", "")
            and not getattr(value, "contract_source_sha256", "")
            and getattr(value, "episode_sequence", None) is None
        ):
            field_names = [
                name
                for name in field_names
                if name
                not in {
                    "contract_id",
                    "contract_sha256",
                    "contract_source_sha256",
                    "episode_sequence",
                    "provenance",
                }
            ]
        return {
            "domain": "pydantic_model",
            "fields": [
                {
                    "domain": "field",
                    "name": name,
                    "value": _typed_canonical_node(
                        getattr(value, name),
                        depth=depth + 1,
                    ),
                }
                for name in field_names
            ],
            "type": type_name,
        }
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "domain": "dataclass",
            "fields": [
                {
                    "domain": "field",
                    "name": field.name,
                    "value": _typed_canonical_node(
                        getattr(value, field.name),
                        depth=depth + 1,
                    ),
                }
                for field in fields(value)
            ],
            "type": type_name,
        }
    if isinstance(value, Enum):
        return {
            "domain": "enum",
            "type": type_name,
            "value": _typed_canonical_node(
                value.value,
                depth=depth + 1,
            ),
        }
    if isinstance(value, datetime):
        normalized = (
            value.astimezone(UTC).isoformat().replace("+00:00", "Z")
            if value.utcoffset() is not None
            else value.isoformat()
        )
        return {
            "domain": "datetime",
            "type": type_name,
            "value": normalized,
        }
    if isinstance(value, date):
        return {
            "domain": "date",
            "type": type_name,
            "value": value.isoformat(),
        }
    if value is None:
        return {"domain": "null"}
    if isinstance(value, bool):
        return {
            "domain": "bool",
            "value": "true" if value else "false",
        }
    if isinstance(value, int):
        bit_length = value.bit_length()
        if bit_length > 16_384:
            encoded = encode_oversized_integer(value)
            return {
                "bit_length_hex": hex(encoded.bit_length),
                "byte_length_hex": hex(encoded.byte_length),
                "domain": "bounded_integer",
                "magnitude_sha256": encoded.magnitude_sha256,
                "sign": encoded.sign,
                "status": encoded.status,
            }
        return {
            "bit_length_hex": hex(bit_length),
            "domain": "integer",
            "magnitude_hex": hex(abs(value)),
            "sign": ("zero" if value == 0 else "negative" if value < 0 else "positive"),
        }
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float values are not supported")
        return {
            "domain": "float",
            "value_hex": value.hex(),
        }
    if isinstance(value, str):
        return {"domain": "string", "value": value}
    if isinstance(value, bytes):
        return {"domain": "bytes", "value_hex": value.hex()}
    if isinstance(value, Path):
        return {"domain": "path", "value": value.as_posix()}
    if isinstance(value, FrozenDict):
        return _typed_mapping_node(
            value,
            domain="frozen_mapping",
            depth=depth,
        )
    if isinstance(value, Mapping):
        return _typed_mapping_node(
            value,
            domain="mapping",
            depth=depth,
        )
    if isinstance(value, Sequence):
        return {
            "domain": "sequence",
            "items": [_typed_canonical_node(item, depth=depth + 1) for item in value],
            "type": type_name,
        }
    if isinstance(value, (set, frozenset)):
        items = [_typed_canonical_node(item, depth=depth + 1) for item in value]
        return {
            "domain": "set",
            "items": sorted(
                items,
                key=lambda item: json.dumps(
                    item,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            ),
            "type": type_name,
        }
    raise TypeError(f"unsupported canonical payload type: {type_name}")


def _typed_mapping_node(
    value: Mapping[Any, Any],
    *,
    domain: str,
    depth: int,
) -> JsonValue:
    entries: list[tuple[str, dict[str, JsonValue]]] = []
    for key, item in value.items():
        key_node = _typed_canonical_node(key, depth=depth + 1)
        entry = {
            "domain": "entry",
            "key": key_node,
            "value": _typed_canonical_node(item, depth=depth + 1),
        }
        entries.append(
            (
                # Preserve the general encoder's exact ASCII sort key while
                # avoiding a fresh JSONEncoder for every ordinary field name.
                '{"domain":"string","value":' + encode_basestring_ascii(key) + '}'
                if type(key) is str
                else json.dumps(
                    key_node, sort_keys=True, separators=(",", ":"),
                ),
                entry,
            )
        )
    return {
        "domain": domain,
        "entries": [entry for _, entry in sorted(entries, key=lambda item: item[0])],
    }


__all__ = [
    "BENCHMARK_VERSION",
    "CURRENT_VERSIONS",
    "EVALUATOR_VERSION",
    "RUN_ARTIFACT_VERSION_V1",
    "RUN_ARTIFACT_VERSION_V2",
    "SCENARIO_SPEC_VERSION_V1",
    "SCENARIO_SPEC_VERSION_V2",
    "SCHEMA_VERSION",
    "TRAJECTORY_ARTIFACT_VERSION",
    "TRAJECTORY_ARTIFACT_VERSION_V1",
    "TRAJECTORY_ARTIFACT_VERSION_V2",
    "ArtifactVersions",
    "asserted_value_matches",
    "canonical_json_bytes",
    "content_sha256",
    "file_sha256",
    "normalize_json_payload",
    "public_json_sha256",
]
