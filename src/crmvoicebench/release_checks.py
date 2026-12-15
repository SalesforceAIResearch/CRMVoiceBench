"""Read-only local readiness checks. Provider access is never probed here."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import sys
from pathlib import Path


def installation_report(cases: Path, *, require_api: bool = False) -> dict:
    checks: list[dict] = []
    checks.append({"name": "python", "status": "pass" if sys.version_info >= (3, 12) else "fail",
                   "version": platform.python_version()})
    checks.append({"name": "platform", "status": "pass" if os.name == "posix" else "fail",
                   "supported": "Linux or macOS"})
    for module, distribution in (("pydantic", "pydantic"), ("sqlalchemy", "sqlalchemy"),
                                 ("typer", "typer"), ("numpy", "numpy"), ("scipy", "scipy"),
                                 ("soundfile", "soundfile"), ("websockets", "websockets")):
        try:
            importlib.import_module(module)
            row = {"name": distribution, "status": "pass", "version": importlib.metadata.version(distribution)}
        except (ImportError, OSError, importlib.metadata.PackageNotFoundError):
            row = {"name": distribution, "status": "fail"}
        checks.append(row)
    try:
        from crmvoicebench.simple_run import load_cases

        selected = load_cases(cases)
        calls = sum(len(case.calls) for case, _ in selected)
        valid = len(selected) == 160 and calls == 212 and all(case.calls and not case.turns for case, _ in selected)
        checks.append({"name": "bundled_scenarios", "status": "pass" if valid else "fail",
                       "scenarios": len(selected), "calls": calls})
    except (ImportError, OSError, ValueError, TypeError):
        checks.append({"name": "bundled_scenarios", "status": "fail"})
    # Only booleans leave this function. Never print keys, endpoints or env values.
    api = {
        "agent_key": bool(os.environ.get("OPENAI_API_KEY")),
        "agent_model": bool(os.environ.get("OPENAI_MODEL")), 
        "caller_key": bool(os.environ.get("CALLER_API_KEY") or os.environ.get("OPENAI_API_KEY")),
        "caller_model": bool(os.environ.get("CALLER_MODEL")),
        "judge_key": bool(os.environ.get("OPENAI_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")),
        "elevenlabs_key": bool(os.environ.get("ELEVENLABS_API_KEY")),
    }
    ready = all(api.values())
    return {"format": "crmvoicebench-doctor-v1", "status": "pass" if all(row["status"] == "pass" for row in checks) and (ready or not require_api) else "fail",
            "checks": checks, "api_settings_present": api, "api_settings_complete": ready,
            "api_access_verified": False, "network_requests": 0,
            "note": "Local checks only. Model availability and provider credentials have not been tested."}
