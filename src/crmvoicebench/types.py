from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum
from typing import Any, Final, Literal, Self, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)


class HarnessActor(StrEnum):
    EXOGENOUS = "harness:exogenous"
    DELAYED_CONSEQUENCE = "harness:delayed-consequence"


class AuthenticatedActorContext(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    actor_id: str
    authentication_event_id: str
    roles: tuple[str, ...]
    authenticated_at: datetime


# V1 Python readers retain the old type name. V2 runtime interfaces use the
# explicit context name and never derive one from an agent payload.
AuthenticatedActor = AuthenticatedActorContext


APPROVED_HARNESS_ACTOR_IDS = frozenset(actor.value for actor in HarnessActor)
RAW_PAYLOAD_MAX_DEPTH = 32
RAW_PAYLOAD_MAX_NODES = 10_000
RAW_PAYLOAD_MAX_BYTES = 1_048_576
RAW_V2_TAG = "__crmvoicebench_raw_v2__"
RAW_ARGUMENTS_WIRE_VERSION: Final = "raw_arguments_v2"
RAW_ARGUMENT_MODEL_MAX_BYTES = RAW_PAYLOAD_MAX_BYTES + 65_536

type JsonValue = (
    None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]
)


class PayloadLimitError(ValueError):
    def __init__(
        self,
        code: str,
        *,
        path: tuple[str | int, ...] = (),
    ) -> None:
        self.code = code
        self.path = path
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class RawNonFiniteFloat:
    value: Literal[
        "nan",
        "negative_nan",
        "positive_infinity",
        "negative_infinity",
    ]


@dataclass(frozen=True, slots=True)
class RawOversizedInteger:
    sign: Literal["negative", "positive"]
    bit_length: int
    byte_length: int
    magnitude_sha256: str
    status: Literal["exact"]


@dataclass(frozen=True, slots=True, eq=False)
class RawSequence(Sequence[Any]):
    kind: Literal["list", "tuple", "set", "frozenset"]
    items: tuple[Any, ...]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, RawSequence):
            return self.items == other.items
        if isinstance(other, (list, tuple)):
            return self.items == tuple(other)
        return False

    def __hash__(self) -> int:
        return hash(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int | slice) -> Any:
        return self.items[index]


def encode_oversized_integer(value: int) -> RawOversizedInteger:
    magnitude = abs(value)
    bit_length = magnitude.bit_length()
    byte_length = (bit_length + 7) // 8
    sign: Literal["negative", "positive"] = "negative" if value < 0 else "positive"
    digest = hashlib.sha256()
    digest.update(b"crmvoicebench-int-magnitude-le-v1\0")
    digest.update(hex(bit_length).encode("ascii"))
    digest.update(b"\0")
    digest.update(hex(byte_length).encode("ascii"))
    digest.update(b"\0")
    remaining = byte_length
    chunk_mask = (1 << (4_096 * 8)) - 1
    chunk_index = 0
    while remaining:
        chunk_size = min(4_096, remaining)
        chunk = magnitude & chunk_mask
        digest.update(chunk_index.to_bytes(8, "big"))
        digest.update(chunk_size.to_bytes(4, "big"))
        digest.update(chunk.to_bytes(chunk_size, "little"))
        magnitude >>= chunk_size * 8
        remaining -= chunk_size
        chunk_index += 1
    return RawOversizedInteger(
        sign=sign,
        bit_length=bit_length,
        byte_length=byte_length,
        magnitude_sha256=digest.hexdigest(),
        status="exact",
    )


@dataclass
class _RawCodecState:
    nodes: int = 0
    estimated_bytes: int = 0
    active_containers: set[int] = field(default_factory=set)

    def add_node(
        self,
        *,
        depth: int,
        estimated_bytes: int = 8,
        path: tuple[str | int, ...] = (),
    ) -> None:
        if depth > RAW_PAYLOAD_MAX_DEPTH:
            raise PayloadLimitError("payload_depth_exceeded", path=path)
        self.nodes += 1
        if self.nodes > RAW_PAYLOAD_MAX_NODES:
            raise PayloadLimitError("payload_node_count_exceeded", path=path)
        self.estimated_bytes += estimated_bytes
        if self.estimated_bytes > RAW_PAYLOAD_MAX_BYTES:
            raise PayloadLimitError("payload_size_exceeded", path=path)


def encode_raw_value(value: object) -> JsonValue:
    encoded = _encode_raw_node(
        value,
        depth=0,
        path=(),
        state=_RawCodecState(),
    )
    serialized = json.dumps(
        encoded,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    if len(serialized) > RAW_PAYLOAD_MAX_BYTES:
        raise PayloadLimitError("payload_size_exceeded")
    return encoded


def decode_raw_value(payload: object) -> object:
    _preflight_raw_json(payload)
    state = _RawCodecState()
    decoded = _decode_raw_node(payload, depth=0, path=(), state=state)
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    if len(serialized) > RAW_PAYLOAD_MAX_BYTES:
        raise PayloadLimitError("payload_size_exceeded")
    return decoded


def _preflight_raw_json(payload: object) -> None:
    stack: list[tuple[object, int, tuple[str | int, ...]]] = [(payload, 0, ())]
    nodes = 0
    estimated_bytes = 0
    while stack:
        value, depth, path = stack.pop()
        if depth > RAW_PAYLOAD_MAX_DEPTH:
            raise PayloadLimitError("payload_depth_exceeded", path=path)
        nodes += 1
        if nodes > RAW_PAYLOAD_MAX_NODES:
            raise PayloadLimitError("payload_node_count_exceeded", path=path)
        estimated_bytes += 8
        if isinstance(value, dict):
            if len(value) > RAW_PAYLOAD_MAX_NODES - nodes:
                raise PayloadLimitError(
                    "payload_node_count_exceeded",
                    path=path,
                )
            for key, item in value.items():
                if not isinstance(key, str):
                    raise PayloadLimitError(
                        "payload_type_unsupported",
                        path=path,
                    )
                estimated_bytes += _bounded_raw_text_bytes(key, path)
                stack.append((item, depth + 1, (*path, key)))
        elif isinstance(value, list):
            if len(value) > RAW_PAYLOAD_MAX_NODES - nodes:
                raise PayloadLimitError(
                    "payload_node_count_exceeded",
                    path=path,
                )
            stack.extend(
                (item, depth + 1, (*path, index))
                for index, item in reversed(tuple(enumerate(value)))
            )
        elif isinstance(value, str):
            estimated_bytes += _bounded_raw_text_bytes(value, path)
        elif isinstance(value, int) and not isinstance(value, bool):
            estimated_bytes += max(1, (value.bit_length() + 7) // 8)
        elif value is None or isinstance(value, (bool, float)):
            pass
        else:
            raise PayloadLimitError("payload_type_unsupported", path=path)
        if estimated_bytes > RAW_PAYLOAD_MAX_BYTES:
            raise PayloadLimitError("payload_size_exceeded", path=path)


def _bounded_raw_text_bytes(
    value: str,
    path: tuple[str | int, ...],
) -> int:
    if len(value) > RAW_PAYLOAD_MAX_BYTES:
        raise PayloadLimitError("payload_size_exceeded", path=path)
    total = 0
    for offset in range(0, len(value), 4096):
        total += len(value[offset : offset + 4096].encode("utf-8"))
        if total > RAW_PAYLOAD_MAX_BYTES:
            raise PayloadLimitError("payload_size_exceeded", path=path)
    return total


def _encode_raw_node(
    value: object,
    *,
    depth: int,
    path: tuple[str | int, ...],
    state: _RawCodecState,
) -> dict[str, JsonValue]:
    estimated_bytes = _raw_scalar_bytes(value, path=path)
    state.add_node(
        depth=depth,
        estimated_bytes=estimated_bytes,
        path=path,
    )
    if isinstance(value, RawNonFiniteFloat):
        return {RAW_V2_TAG: "nonfinite_float", "value": value.value}
    if isinstance(value, RawOversizedInteger):
        return {
            RAW_V2_TAG: "oversized_integer",
            "bit_length": value.bit_length,
            "byte_length": value.byte_length,
            "magnitude_sha256": value.magnitude_sha256,
            "sign": value.sign,
            "status": value.status,
        }
    if value is None:
        return {RAW_V2_TAG: "null"}
    if isinstance(value, bool):
        return {RAW_V2_TAG: "bool", "value": value}
    if isinstance(value, int):
        sign = "zero" if value == 0 else "negative" if value < 0 else "positive"
        return {
            RAW_V2_TAG: "int",
            "magnitude_hex": format(abs(value), "x"),
            "sign": sign,
        }
    if isinstance(value, float):
        if not math.isfinite(value):
            marker = cast(RawNonFiniteFloat, _freeze_raw_argument_value(value))
            return {RAW_V2_TAG: "nonfinite_float", "value": marker.value}
        return {RAW_V2_TAG: "float", "value_hex": value.hex()}
    if isinstance(value, str):
        return {RAW_V2_TAG: "string", "value": value}
    if isinstance(value, bytes):
        return {
            RAW_V2_TAG: "bytes",
            "value_base64": base64.b64encode(value).decode("ascii"),
        }
    if isinstance(value, datetime):
        return {RAW_V2_TAG: "datetime", "value": value.isoformat()}
    if isinstance(value, date):
        return {RAW_V2_TAG: "date", "value": value.isoformat()}
    if isinstance(value, RawSequence):
        return _encode_raw_sequence(
            value.kind,
            value.items,
            depth=depth,
            path=path,
            state=state,
        )
    if isinstance(value, Mapping):
        return _encode_raw_mapping(
            value,
            depth=depth,
            path=path,
            state=state,
        )
    if isinstance(value, list):
        return _encode_raw_sequence(
            "list",
            value,
            depth=depth,
            path=path,
            state=state,
        )
    if isinstance(value, tuple):
        return _encode_raw_sequence(
            "tuple",
            value,
            depth=depth,
            path=path,
            state=state,
        )
    if isinstance(value, set):
        return _encode_raw_sequence(
            "set",
            value,
            depth=depth,
            path=path,
            state=state,
        )
    if isinstance(value, frozenset):
        return _encode_raw_sequence(
            "frozenset",
            value,
            depth=depth,
            path=path,
            state=state,
        )
    raise PayloadLimitError("payload_type_unsupported", path=path)


def _encode_raw_mapping(
    value: Mapping[Any, Any],
    *,
    depth: int,
    path: tuple[str | int, ...],
    state: _RawCodecState,
) -> dict[str, JsonValue]:
    _enter_raw_container(value, path=path, state=state)
    try:
        entries: list[JsonValue] = []
        for key in sorted(value, key=_raw_mapping_key):
            if not isinstance(key, str):
                raise PayloadLimitError("payload_type_unsupported", path=path)
            key_bytes = len(key.encode("utf-8"))
            state.estimated_bytes += key_bytes
            if state.estimated_bytes > RAW_PAYLOAD_MAX_BYTES:
                raise PayloadLimitError("payload_size_exceeded", path=(*path, key))
            entries.append(
                {
                    "key": key,
                    "value": _encode_raw_node(
                        value[key],
                        depth=depth + 1,
                        path=(*path, key),
                        state=state,
                    ),
                }
            )
        return {RAW_V2_TAG: "mapping", "entries": entries}
    finally:
        state.active_containers.remove(id(value))


def _encode_raw_sequence(
    kind: Literal["list", "tuple", "set", "frozenset"],
    value: Sequence[Any] | set[Any] | frozenset[Any],
    *,
    depth: int,
    path: tuple[str | int, ...],
    state: _RawCodecState,
) -> dict[str, JsonValue]:
    _enter_raw_container(value, path=path, state=state)
    try:
        encoded: list[JsonValue] = [
            _encode_raw_node(
                item,
                depth=depth + 1,
                path=(*path, index),
                state=state,
            )
            for index, item in enumerate(value)
        ]
        if kind in {"set", "frozenset"}:
            encoded.sort(key=_raw_json_text)
        return {RAW_V2_TAG: kind, "items": encoded}
    finally:
        state.active_containers.remove(id(value))


def _decode_raw_node(
    payload: object,
    *,
    depth: int,
    path: tuple[str | int, ...],
    state: _RawCodecState,
) -> object:
    if not isinstance(payload, dict):
        raise TypeError("raw V2 node must be an object")
    state.add_node(
        depth=depth,
        estimated_bytes=8,
        path=path,
    )
    tag = payload.get(RAW_V2_TAG)
    if not isinstance(tag, str):
        raise TypeError("raw V2 node is missing its tag")
    if tag == "null":
        _require_raw_keys(payload, {RAW_V2_TAG})
        return None
    if tag == "bool":
        _require_raw_keys(payload, {RAW_V2_TAG, "value"})
        if not isinstance(payload["value"], bool):
            raise TypeError("raw V2 bool value must be boolean")
        return payload["value"]
    if tag == "int":
        _require_raw_keys(payload, {RAW_V2_TAG, "magnitude_hex", "sign"})
        return _decode_raw_int(payload)
    if tag == "float":
        _require_raw_keys(payload, {RAW_V2_TAG, "value_hex"})
        value_hex = payload["value_hex"]
        if not isinstance(value_hex, str):
            raise TypeError("raw V2 float hex must be text")
        try:
            value = float.fromhex(value_hex)
        except ValueError as error:
            raise ValueError("invalid raw V2 float") from error
        if not math.isfinite(value) or value.hex() != value_hex:
            raise ValueError("invalid raw V2 finite float")
        return value
    if tag == "string":
        _require_raw_keys(payload, {RAW_V2_TAG, "value"})
        value = payload["value"]
        if not isinstance(value, str):
            raise TypeError("raw V2 string value must be text")
        state.estimated_bytes += len(value.encode("utf-8"))
        _check_raw_estimated_bytes(state, path)
        return value
    if tag == "bytes":
        _require_raw_keys(payload, {RAW_V2_TAG, "value_base64"})
        return _decode_raw_bytes(payload["value_base64"])
    if tag == "date":
        _require_raw_keys(payload, {RAW_V2_TAG, "value"})
        value = payload["value"]
        if not isinstance(value, str):
            raise TypeError("raw V2 date value must be text")
        parsed = date.fromisoformat(value)
        if parsed.isoformat() != value:
            raise ValueError("raw V2 date must be canonical")
        return parsed
    if tag == "datetime":
        _require_raw_keys(payload, {RAW_V2_TAG, "value"})
        value = payload["value"]
        if not isinstance(value, str):
            raise TypeError("raw V2 datetime value must be text")
        parsed = datetime.fromisoformat(value)
        if parsed.isoformat() != value:
            raise ValueError("raw V2 datetime must be canonical")
        return parsed
    if tag == "nonfinite_float":
        _require_raw_keys(payload, {RAW_V2_TAG, "value"})
        value = payload["value"]
        if value not in {
            "nan",
            "negative_nan",
            "positive_infinity",
            "negative_infinity",
        }:
            raise ValueError("invalid raw V2 non-finite float")
        return RawNonFiniteFloat(cast(Any, value))
    if tag == "oversized_integer":
        return _decode_raw_oversized_integer(payload)
    if tag == "mapping":
        return _decode_raw_mapping(
            payload,
            depth=depth,
            path=path,
            state=state,
        )
    if tag in {"list", "tuple", "set", "frozenset"}:
        return _decode_raw_sequence(
            payload,
            cast(Any, tag),
            depth=depth,
            path=path,
            state=state,
        )
    raise ValueError(f"unknown raw V2 tag: {tag}")


def _decode_raw_mapping(
    payload: dict[str, Any],
    *,
    depth: int,
    path: tuple[str | int, ...],
    state: _RawCodecState,
) -> dict[str, Any]:
    _require_raw_keys(payload, {RAW_V2_TAG, "entries"})
    entries = payload["entries"]
    if not isinstance(entries, list):
        raise TypeError("raw V2 mapping entries must be a list")
    if len(entries) > RAW_PAYLOAD_MAX_NODES - state.nodes:
        raise PayloadLimitError("payload_node_count_exceeded", path=path)
    decoded: dict[str, Any] = {}
    encoded_keys: list[str] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != {"key", "value"}:
            raise ValueError("raw V2 mapping entry is malformed")
        key = entry["key"]
        if not isinstance(key, str):
            raise TypeError("raw V2 mapping keys must be strings")
        if key in decoded:
            raise ValueError("raw V2 mapping contains duplicate keys")
        encoded_keys.append(key)
        state.estimated_bytes += len(key.encode("utf-8"))
        _check_raw_estimated_bytes(state, (*path, key))
        decoded[key] = _decode_raw_node(
            entry["value"],
            depth=depth + 1,
            path=(*path, key),
            state=state,
        )
    if encoded_keys != sorted(encoded_keys, key=lambda item: item.encode("utf-8")):
        raise ValueError("raw V2 mapping keys are not canonically ordered")
    return decoded


def _decode_raw_sequence(
    payload: dict[str, Any],
    kind: Literal["list", "tuple", "set", "frozenset"],
    *,
    depth: int,
    path: tuple[str | int, ...],
    state: _RawCodecState,
) -> object:
    _require_raw_keys(payload, {RAW_V2_TAG, "items"})
    items = payload["items"]
    if not isinstance(items, list):
        raise TypeError("raw V2 sequence items must be a list")
    if len(items) > RAW_PAYLOAD_MAX_NODES - state.nodes:
        raise PayloadLimitError("payload_node_count_exceeded", path=path)
    decoded = [
        _decode_raw_node(
            item,
            depth=depth + 1,
            path=(*path, index),
            state=state,
        )
        for index, item in enumerate(items)
    ]
    if kind == "list":
        return decoded
    if kind == "tuple":
        return tuple(decoded)
    encoded_items = [_raw_json_text(cast(JsonValue, item)) for item in items]
    if encoded_items != sorted(encoded_items) or len(set(encoded_items)) != len(
        encoded_items
    ):
        raise ValueError("raw V2 set items are not canonical and unique")
    try:
        return set(decoded) if kind == "set" else frozenset(decoded)
    except TypeError as error:
        raise TypeError("raw V2 set items must be hashable") from error


def _decode_raw_int(payload: dict[str, Any]) -> int:
    sign = payload["sign"]
    magnitude_hex = payload["magnitude_hex"]
    if sign not in {"negative", "positive", "zero"} or not isinstance(
        magnitude_hex, str
    ):
        raise ValueError("invalid raw V2 integer")
    if not re.fullmatch(r"(?:0|[1-9a-f][0-9a-f]*)", magnitude_hex):
        raise ValueError("invalid raw V2 integer magnitude")
    magnitude = _parse_raw_hex_int(magnitude_hex)
    if (sign == "zero") is not (magnitude == 0):
        raise ValueError("invalid raw V2 integer sign")
    if sign == "negative":
        if magnitude == 0:
            raise ValueError("invalid raw V2 negative zero")
        return -magnitude
    return magnitude


def _decode_raw_oversized_integer(payload: dict[str, Any]) -> RawOversizedInteger:
    _require_raw_keys(
        payload,
        {
            RAW_V2_TAG,
            "bit_length",
            "byte_length",
            "magnitude_sha256",
            "sign",
            "status",
        },
    )
    sign = payload["sign"]
    bit_length = payload["bit_length"]
    byte_length = payload["byte_length"]
    digest = payload["magnitude_sha256"]
    status = payload["status"]
    if (
        sign not in {"negative", "positive"}
        or isinstance(bit_length, bool)
        or not isinstance(bit_length, int)
        or bit_length <= 0
        or isinstance(byte_length, bool)
        or not isinstance(byte_length, int)
        or byte_length != (bit_length + 7) // 8
        or not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        or status != "exact"
    ):
        raise ValueError("invalid raw V2 oversized integer")
    return RawOversizedInteger(
        sign=cast(Any, sign),
        bit_length=bit_length,
        byte_length=byte_length,
        magnitude_sha256=digest,
        status="exact",
    )


def _decode_raw_bytes(value: object) -> bytes:
    if not isinstance(value, str):
        raise TypeError("raw V2 bytes value must be text")
    try:
        decoded = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("invalid raw V2 bytes") from error
    if base64.b64encode(decoded).decode("ascii") != value:
        raise ValueError("raw V2 bytes must use canonical base64")
    return decoded


def _parse_raw_hex_int(value: str) -> int:
    return int(value, 16)


def _raw_scalar_bytes(
    value: object,
    *,
    path: tuple[str | int, ...],
) -> int:
    if isinstance(value, str):
        if len(value) > RAW_PAYLOAD_MAX_BYTES:
            raise PayloadLimitError("payload_size_exceeded", path=path)
        return len(value.encode("utf-8")) + 16
    if isinstance(value, bytes):
        if len(value) > RAW_PAYLOAD_MAX_BYTES:
            raise PayloadLimitError("payload_size_exceeded", path=path)
        return ((len(value) + 2) // 3) * 4 + 16
    if isinstance(value, int) and not isinstance(value, bool):
        return max(1, (value.bit_length() + 7) // 8) + 16
    return 16


def _enter_raw_container(
    value: object,
    *,
    path: tuple[str | int, ...],
    state: _RawCodecState,
) -> None:
    identity = id(value)
    if identity in state.active_containers:
        raise PayloadLimitError("payload_cycle_detected", path=path)
    state.active_containers.add(identity)


def _check_raw_estimated_bytes(
    state: _RawCodecState,
    path: tuple[str | int, ...],
) -> None:
    if state.estimated_bytes > RAW_PAYLOAD_MAX_BYTES:
        raise PayloadLimitError("payload_size_exceeded", path=path)


def _require_raw_keys(payload: dict[str, Any], expected: set[str]) -> None:
    if set(payload) != expected:
        raise ValueError("raw V2 node fields are malformed")


def _raw_mapping_key(value: object) -> bytes:
    if not isinstance(value, str):
        raise PayloadLimitError("payload_type_unsupported")
    return value.encode("utf-8")


def _raw_json_text(value: JsonValue) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def is_reserved_harness_identity(value: object) -> bool:
    return isinstance(value, str) and (
        value == "harness" or value.startswith("harness:")
    )


def is_valid_agent_identity(value: object) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", value) is not None
        and not is_reserved_harness_identity(value)
    )


class FrozenDict(Mapping[str, Any]):
    __slots__ = ("_items",)
    _items: tuple[tuple[str, Any], ...]

    def __init__(self, data: Mapping[str, Any]) -> None:
        object.__setattr__(
            self,
            "_items",
            tuple((key, freeze_value(value)) for key, value in data.items()),
        )

    def __getitem__(self, key: str) -> Any:
        for item_key, value in self._items:
            if item_key == key:
                return value
        raise KeyError(key)

    def __iter__(self):
        return (key for key, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return repr(dict(self._items))

    def __copy__(self) -> FrozenDict:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> FrozenDict:
        memo[id(self)] = self
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("FrozenDict is immutable")

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return dict(self.items()) == dict(other.items())
        return False


def freeze_value(value: Any) -> Any:
    if isinstance(value, (RawNonFiniteFloat, RawOversizedInteger, RawSequence)):
        return value
    if isinstance(value, FrozenDict):
        return FrozenDict(dict(value.items()))
    if isinstance(value, Mapping):
        return FrozenDict({key: freeze_value(item) for key, item in value.items()})
    if isinstance(value, tuple):
        return tuple(freeze_value(item) for item in value)
    if isinstance(value, list):
        return tuple(freeze_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(
            sorted(
                (freeze_value(item) for item in value),
                key=repr,
            )
        )
    if isinstance(value, float) and not math.isfinite(value):
        raise TypeError("nonfinite float payloads are not supported")
    if value is None or isinstance(
        value,
        (bool, bytes, date, datetime, float, int, str),
    ):
        return value
    raise TypeError(f"unsupported mutable payload type: {type(value).__name__}")


def thaw_value(value: Any) -> Any:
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
    if isinstance(value, RawSequence):
        return [thaw_value(item) for item in value.items]
    if isinstance(value, FrozenDict):
        return {key: thaw_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_value(item) for item in value]
    if isinstance(value, list):
        return [thaw_value(item) for item in value]
    return value


def freeze_mapping(value: Mapping[str, Any]) -> FrozenDict:
    return cast(FrozenDict, freeze_value(value))


def freeze_raw_arguments(value: Mapping[str, Any]) -> FrozenDict:
    validate_raw_payload_limits(value)
    return FrozenDict(
        {key: _freeze_raw_argument_value(item) for key, item in value.items()}
    )


def decode_raw_arguments_wire(
    value: object,
    info: ValidationInfo,
) -> object:
    del info
    if not isinstance(value, Mapping):
        return value
    if value.get("arguments_encoding") != RAW_ARGUMENTS_WIRE_VERSION:
        return value
    arguments = value.get("arguments")
    decoded = decode_raw_value(arguments)
    if not isinstance(decoded, Mapping):
        raise TypeError("raw V2 tool arguments must decode to a mapping")
    prepared = dict(value)
    prepared["arguments"] = decoded
    return prepared


def validate_raw_payload_limits(
    value: object,
    *,
    path_prefix: tuple[str | int, ...] = (),
) -> None:
    stack: list[tuple[object, int, bool, tuple[str | int, ...]]] = [
        (value, 0, False, path_prefix)
    ]
    active_container_ids: set[int] = set()
    node_count = 0
    byte_count = 0
    while stack:
        item, depth, exiting, path = stack.pop()
        if exiting:
            active_container_ids.remove(id(item))
            continue
        if depth > RAW_PAYLOAD_MAX_DEPTH:
            raise PayloadLimitError("payload_depth_exceeded", path=path)
        node_count += 1
        if node_count > RAW_PAYLOAD_MAX_NODES:
            raise PayloadLimitError(
                "payload_node_count_exceeded",
                path=path,
            )
        byte_count += 8
        children: tuple[tuple[object, str | int], ...] = ()
        if isinstance(item, Mapping):
            if len(item) * 2 > RAW_PAYLOAD_MAX_NODES - node_count:
                raise PayloadLimitError(
                    "payload_node_count_exceeded",
                    path=path,
                )
            container_id = id(item)
            if container_id in active_container_ids:
                raise PayloadLimitError("payload_cycle_detected", path=path)
            active_container_ids.add(container_id)
            stack.append((item, depth, True, path))
            children = tuple(
                child_with_path
                for index, (key, child) in enumerate(item.items())
                for child_with_path in (
                    (key, f"<key:{index}>"),
                    (
                        child,
                        key
                        if isinstance(key, (str, int)) and not isinstance(key, bool)
                        else f"<value:{index}>",
                    ),
                )
            )
            if any(not isinstance(key, str) for key in item):
                raise PayloadLimitError("payload_type_unsupported", path=path)
        elif isinstance(item, RawSequence):
            if len(item.items) > RAW_PAYLOAD_MAX_NODES - node_count:
                raise PayloadLimitError(
                    "payload_node_count_exceeded",
                    path=path,
                )
            children = tuple((child, index) for index, child in enumerate(item.items))
        elif isinstance(item, (list, tuple, set, frozenset)):
            if len(item) > RAW_PAYLOAD_MAX_NODES - node_count:
                raise PayloadLimitError(
                    "payload_node_count_exceeded",
                    path=path,
                )
            container_id = id(item)
            if container_id in active_container_ids:
                raise PayloadLimitError("payload_cycle_detected", path=path)
            active_container_ids.add(container_id)
            stack.append((item, depth, True, path))
            children = tuple((child, index) for index, child in enumerate(item))
        elif isinstance(item, str):
            if len(item) > RAW_PAYLOAD_MAX_BYTES:
                raise PayloadLimitError("payload_size_exceeded", path=path)
            byte_count += len(item.encode("utf-8"))
        elif isinstance(item, bytes):
            if len(item) > RAW_PAYLOAD_MAX_BYTES:
                raise PayloadLimitError("payload_size_exceeded", path=path)
            byte_count += len(item)
        elif isinstance(item, int) and not isinstance(item, bool):
            byte_count += max(1, (item.bit_length() + 7) // 8)
        elif isinstance(item, (date, datetime)):
            byte_count += 32
        elif item is None or isinstance(
            item,
            (RawNonFiniteFloat, RawOversizedInteger, bool, float),
        ):
            pass
        else:
            raise PayloadLimitError("payload_type_unsupported", path=path)
        if byte_count > RAW_PAYLOAD_MAX_BYTES:
            raise PayloadLimitError("payload_size_exceeded", path=path)
        stack.extend(
            (child, depth + 1, False, (*path, component))
            for child, component in reversed(children)
        )


def payload_limit_error_code(error: BaseException) -> str | None:
    if isinstance(error, PayloadLimitError):
        return error.code
    message = str(error)
    return next(
        (
            code
            for code in (
                "payload_depth_exceeded",
                "payload_node_count_exceeded",
                "payload_size_exceeded",
                "payload_cycle_detected",
                "payload_type_unsupported",
            )
            if code in message
        ),
        None,
    )


def payload_limit_error_path(
    error: BaseException,
) -> tuple[str | int, ...]:
    return error.path if isinstance(error, PayloadLimitError) else ()


def _freeze_raw_argument_value(value: Any) -> Any:
    if isinstance(value, (RawNonFiniteFloat, RawOversizedInteger, RawSequence)):
        return value
    if isinstance(value, float) and not math.isfinite(value):
        marker: Literal[
            "nan",
            "negative_nan",
            "positive_infinity",
            "negative_infinity",
        ] = (
            "negative_nan"
            if math.isnan(value) and math.copysign(1.0, value) < 0
            else "nan"
            if math.isnan(value)
            else "positive_infinity"
            if value > 0
            else "negative_infinity"
        )
        return RawNonFiniteFloat(marker)
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value.bit_length() > 16_384
    ):
        return encode_oversized_integer(value)
    if isinstance(value, Mapping):
        return FrozenDict(
            {key: _freeze_raw_argument_value(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return RawSequence(
            "list",
            tuple(_freeze_raw_argument_value(item) for item in value),
        )
    if isinstance(value, tuple):
        return RawSequence(
            "tuple",
            tuple(_freeze_raw_argument_value(item) for item in value),
        )
    if isinstance(value, (set, frozenset)):
        kind: Literal["set", "frozenset"] = (
            "set" if isinstance(value, set) else "frozenset"
        )
        frozen_items = tuple(_freeze_raw_argument_value(item) for item in value)
        return RawSequence(
            kind,
            tuple(
                sorted(
                    frozen_items,
                    key=lambda item: _raw_json_text(encode_raw_value(item)),
                )
            ),
        )
    return freeze_value(value)


class EntityChange(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    entity_type: str
    entity_id: str
    old_values: FrozenDict
    new_values: FrozenDict

    @field_validator("old_values", "new_values", mode="before")
    @classmethod
    def _freeze_mapping(cls, value: Any) -> FrozenDict:
        return freeze_value(value)

    @field_serializer("old_values", "new_values")
    def _serialize_mapping(self, value: FrozenDict) -> dict[str, Any]:
        return thaw_value(value)


class ToolAction(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    name: str
    arguments: FrozenDict
    arguments_encoding: Literal["raw_arguments_v2"] = RAW_ARGUMENTS_WIRE_VERSION
    actor_id: str
    episode_id: str
    idempotency_key: str
    evidence_refs: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _decode_arguments_wire(
        cls,
        value: object,
        info: ValidationInfo,
    ) -> object:
        return decode_raw_arguments_wire(value, info)

    @classmethod
    def model_validate_json(
        cls,
        json_data: str | bytes | bytearray,
        *,
        strict: bool | None = None,
        extra: Literal["allow", "ignore", "forbid"] | None = None,
        context: Any | None = None,
        by_alias: bool | None = None,
        by_name: bool | None = None,
    ) -> Self:
        size = (
            len(json_data.encode("utf-8"))
            if isinstance(json_data, str)
            else len(json_data)
        )
        if size > RAW_ARGUMENT_MODEL_MAX_BYTES:
            raise PayloadLimitError("payload_size_exceeded")
        return super().model_validate_json(
            json_data,
            strict=strict,
            extra=extra,
            context=context,
            by_alias=by_alias,
            by_name=by_name,
        )

    @field_validator("arguments", mode="before")
    @classmethod
    def _freeze_arguments(cls, value: Any) -> FrozenDict:
        if not isinstance(value, Mapping):
            raise TypeError("tool arguments must be a mapping")
        return freeze_raw_arguments(value)

    @field_serializer("arguments")
    def _serialize_arguments(self, value: FrozenDict) -> JsonValue:
        return encode_raw_value(value)

    @field_validator("evidence_refs", mode="before")
    @classmethod
    def _validate_evidence_refs(cls, value: Any) -> tuple[str, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            msg = "evidence_refs must be an ordered sequence"
            raise ValueError(msg)  # noqa: TRY004
        if any(not isinstance(ref, str) for ref in value):
            msg = "evidence refs must be strings"
            raise ValueError(msg)
        refs = tuple(ref.strip() for ref in value)
        if any(not ref for ref in refs):
            msg = "evidence refs must be non-empty"
            raise ValueError(msg)
        if len(set(refs)) != len(refs):
            msg = "evidence refs must be unique"
            raise ValueError(msg)
        return refs


class ToolResult(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    status: Literal["committed", "rejected", "duplicate", "failed"]
    entity_id: str | None = None
    payload: FrozenDict = Field(default_factory=lambda: FrozenDict({}))
    reason: str | None = None

    @field_validator("payload", mode="before")
    @classmethod
    def _freeze_payload(cls, value: Any) -> FrozenDict:
        return freeze_value(value)

    @field_serializer("payload")
    def _serialize_payload(self, value: FrozenDict) -> dict[str, Any]:
        return thaw_value(value)


class AuditEvent(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    sequence: int
    occurred_at: datetime
    call_id: str = ""
    action: ToolAction
    evidence_refs: tuple[str, ...]
    status: str
    result: ToolResult
    entity_type: str | None
    entity_id: str | None
    old_values: FrozenDict
    new_values: FrozenDict
    changes: tuple[EntityChange, ...] = ()

    @field_validator("old_values", "new_values", mode="before")
    @classmethod
    def _freeze_audit_values(cls, value: Any) -> FrozenDict:
        return freeze_value(value)

    @field_serializer("old_values", "new_values")
    def _serialize_audit_values(self, value: FrozenDict) -> dict[str, Any]:
        return thaw_value(value)



class WorldSnapshot(BaseModel):
    """Immutable logical CRM state at an audit sequence."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    tables: FrozenDict
    audit_sequence: int

    @field_validator("tables", mode="before")
    @classmethod
    def _freeze_tables(cls, value: Any) -> FrozenDict:
        return FrozenDict({
            table_name: tuple(freeze_value(row) for row in rows)
            for table_name, rows in dict(value).items()
        })

    @field_serializer("tables")
    def _serialize_tables(self, value: FrozenDict) -> dict[str, list[dict[str, Any]]]:
        return {
            table_name: [thaw_value(row) for row in rows]
            for table_name, rows in value.items()
        }
