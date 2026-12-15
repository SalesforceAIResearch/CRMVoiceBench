"""Typed native-agent stopping outcomes and hash-bound historical classification.

Only explicitly declared outcomes establish recoverability. Provider exception
text, URLs and WebSocket close reasons never enter this metadata. Loading a
historical sidecar is read-only and checks its original run and every cited file.
"""

from __future__ import annotations

import builtins
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from websockets import exceptions as ws_errors

_TRANSPORT_STAGES = frozenset({"connect", "send", "receive", "close", "deadline", "unknown"})
_SAFE_ERROR_CLASSES: dict[type[BaseException], str] = {
    getattr(builtins, name): name
    for name in (
        "OSError", "ConnectionError", "ConnectionAbortedError", "ConnectionRefusedError",
        "ConnectionResetError", "BrokenPipeError", "TimeoutError", "EOFError",
        "RuntimeError", "ValueError", "TypeError", "AssertionError",
    )
}
for _name in (
    "ConnectionClosed", "ConnectionClosedError", "ConnectionClosedOK", "InvalidHandshake",
    "InvalidStatus", "InvalidMessage", "InvalidHeader", "InvalidHeaderFormat",
    "InvalidHeaderValue", "InvalidOrigin", "InvalidUpgrade", "NegotiationError",
    "DuplicateParameter", "InvalidParameterName", "InvalidParameterValue",
    "SecurityError", "ProxyError", "InvalidProxy", "InvalidProxyMessage", "InvalidProxyStatus",
    "ProtocolError", "PayloadTooBig", "ConcurrencyError",
):
    _cls = getattr(ws_errors, _name, None)
    if isinstance(_cls, type) and issubclass(_cls, BaseException):
        _SAFE_ERROR_CLASSES[_cls] = _name
_SAFE_ERROR_NAMES = frozenset({*_SAFE_ERROR_CLASSES.values(), "UnclassifiedTransportError"})
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _exception_metadata(error: BaseException | None) -> dict[str, Any]:
    if error is None:
        return {}
    # Never serialize arbitrary class names or exception arguments: both can be
    # supplied by third-party code. Common original subclasses remain distinct.
    metadata: dict[str, Any] = {
        "original_error_type": _SAFE_ERROR_CLASSES.get(type(error), "UnclassifiedTransportError"),
    }
    if isinstance(error, ws_errors.ConnectionClosed):
        for close in (error.rcvd, error.sent):
            code = None if close is None else close.code
            if isinstance(code, int) and not isinstance(code, bool) and 1000 <= code <= 4999:
                metadata["close_code"] = int(code)
                break
    return metadata


def validate_runtime_outcome(value: Any) -> dict[str, Any]:
    """Return a safe independent copy or reject an unknown/inconsistent outcome."""
    def invalid() -> None:
        raise ValueError("Invalid runtime outcome classification")

    if not isinstance(value, dict):
        invalid()
    kind = value.get("kind")
    if kind == "agent_resource_limit":
        if (
            set(value) != {"kind", "recoverable", "stage", "resource", "limit", "observed"}
            or value.get("recoverable") is not False
            or value.get("stage") != value.get("resource")
            or not isinstance(value.get("resource"), str)
            or value["resource"] not in {"tool_rounds", "tool_calls", "output_tokens"}
            or type(value.get("limit")) is not int
            or type(value.get("observed")) is not int
            or value["limit"] <= 0
            or value["observed"] < value["limit"]
        ):
            invalid()
    elif kind == "transport_error":
        if (
            not {"kind", "recoverable", "stage"} <= set(value)
            or not set(value) <= {"kind", "recoverable", "stage", "original_error_type", "close_code"}
            or value.get("recoverable") is not True
            or not isinstance(value.get("stage"), str)
            or value["stage"] not in _TRANSPORT_STAGES
            or ("original_error_type" in value and (
                not isinstance(value["original_error_type"], str)
                or value["original_error_type"] not in _SAFE_ERROR_NAMES
            ))
            or ("close_code" in value and (
                type(value["close_code"]) is not int or not 1000 <= value["close_code"] <= 4999
            ))
        ):
            invalid()
    elif kind == "process_interrupted":
        if (
            set(value) != {"kind", "recoverable", "stage"}
            or value.get("recoverable") is not True
            or value.get("stage") != "process"
        ):
            invalid()
    else:
        invalid()
    return dict(value)


class AgentRuntimeError(RuntimeError):
    """An explicit measurement outcome, independent of exception message text."""

    def __init__(self, message: str, outcome: dict[str, Any]) -> None:
        self._outcome = validate_runtime_outcome(outcome)
        super().__init__(message)

    @property
    def outcome(self) -> dict[str, Any]:
        return self.to_dict()

    @property
    def kind(self) -> str:
        return str(self._outcome["kind"])

    @property
    def recoverable(self) -> bool:
        return bool(self._outcome["recoverable"])

    def to_dict(self) -> dict[str, Any]:
        return dict(self._outcome)


class AgentResourceLimitError(AgentRuntimeError):
    def __init__(self, *, limit: int, observed: int, resource: str = "tool_rounds") -> None:
        outcome = {
            "kind": "agent_resource_limit", "recoverable": False, "stage": resource,
            "resource": resource, "limit": limit, "observed": observed,
        }
        message = "Agent exhausted its configured output token budget" if resource == "output_tokens" else (
            "Agent exhausted its configured tool budget")
        super().__init__(message, outcome)


class AgentTransportError(AgentRuntimeError):
    def __init__(self, *, stage: str, original_error: BaseException | None = None) -> None:
        if stage not in _TRANSPORT_STAGES or stage == "unknown":
            raise ValueError("New transport failures require a known stage")
        outcome = {
            "kind": "transport_error", "recoverable": True, "stage": stage,
            **_exception_metadata(original_error),
        }
        # All strings are local constants; no provider text or URLs enter str().
        messages = {
            "connect": "Agent WebSocket connection failed; gateway may not support the endpoint; no automatic retry",
            "send": "Agent WebSocket send failed; no automatic retry",
            "receive": "Agent WebSocket receive failed; no automatic retry",
            "close": "Agent WebSocket close failed",
            "deadline": "Agent WebSocket timed out; no automatic retry",
        }
        super().__init__(messages.get(stage, "Agent transport failed"), outcome)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_runtime_outcome(directory: str | Path, run: dict[str, Any]) -> dict[str, Any] | None:
    """Read explicit run metadata or a strictly bound historical sidecar.

    A generic RuntimeError, provider message or absent artifact never implies
    recoverability. Invalid sidecars fail closed even when inline metadata exists.
    """
    inline = None
    if "runtime_outcome" in run:
        inline = validate_runtime_outcome(run["runtime_outcome"])
    root = Path(directory).resolve()
    sidecar = root / "runtime-outcome.json"
    if inline is not None and run.get("status") != "error":
        raise ValueError("Runtime outcome requires an interrupted execution")
    if not sidecar.exists() and not sidecar.is_symlink():
        return inline
    try:
        if run.get("status") != "error":
            raise ValueError
        if not sidecar.resolve().is_relative_to(root):
            raise ValueError
        classification = json.loads(sidecar.read_bytes())
        if (
            not isinstance(classification, dict)
            or set(classification) != {"format", "run_sha256", "outcome", "evidence"}
            or classification["format"] != "crmvoicebench-runtime-outcome-v1"
            or not isinstance(classification["run_sha256"], str)
            or not _SHA256.fullmatch(classification["run_sha256"])
        ):
            raise ValueError
        run_path = root / "run.json"
        if not run_path.resolve().is_relative_to(root):
            raise ValueError
        if _sha256(run_path) != classification["run_sha256"] or json.loads(run_path.read_bytes()) != run:
            raise ValueError
        outcome = validate_runtime_outcome(classification["outcome"])
        evidence = classification["evidence"]
        if not isinstance(evidence, list) or not evidence:
            raise ValueError
        seen: set[str] = set()
        for item in evidence:
            if (
                not isinstance(item, dict) or set(item) != {"path", "sha256"}
                or not isinstance(item["path"], str) or not item["path"]
                or not isinstance(item["sha256"], str) or not _SHA256.fullmatch(item["sha256"])
            ):
                raise ValueError
            rel = Path(item["path"])
            path = (root / rel).resolve()
            if (
                rel.is_absolute() or ".." in rel.parts or not path.is_relative_to(root)
                or not path.is_file() or str(path) in seen or _sha256(path) != item["sha256"]
            ):
                raise ValueError
            seen.add(str(path))
        if inline is not None and inline != outcome:
            raise ValueError
        return outcome
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        raise ValueError("Invalid or unbound runtime outcome sidecar") from None
