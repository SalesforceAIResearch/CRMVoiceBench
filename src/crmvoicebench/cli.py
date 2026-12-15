"""The ordinary CLI: cases → voice agent + CRM → eval → results."""

from __future__ import annotations

import json
import os
import socket
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    no_args_is_help=True,
    help="Run voice agents against CRM cases and evaluate saved results.",
)

# Bundled scenarios make installed commands independent of the working directory.
DEFAULT_CASES = Path(__file__).resolve().parent / "data" / "interactive"


def _judge(reference: str):
    if reference == "none":
        return None
    if reference == "openai":
        from crmvoicebench.simple_wholecase_judge import create_judge

        return create_judge()
    from crmvoicebench.simple_run import load_factory

    return load_factory(reference)()


@app.command("list")
def list_cases(
    cases: Annotated[Path, typer.Option(help="Case JSON or directory of cases")] = DEFAULT_CASES,
) -> None:
    """List cases without calling a model."""
    from crmvoicebench.simple_run import load_cases

    try:
        selected = load_cases(cases)
    except (ValueError, OSError) as error:
        raise typer.BadParameter(
            f"cannot load cases ({type(error).__name__})"
        ) from None
    for case, _ in selected:
        typer.echo(
            f"{case.case_id}: {len(case.calls)} dynamic calls, {len(case.turns)} recorded turns, {len(case.checks)} state checks, {len(case.requirements)} language requirements"
        )


@app.command("run")
def run(
    cases: Annotated[Path, typer.Option(help="Case JSON or directory of cases")] = DEFAULT_CASES,
    agent: Annotated[
        str, typer.Option(help="openai, realtime, gemini-live, gemini-cascade, eleven-realtime, or module:create_agent")
    ] = "openai",
    judge: Annotated[
        str, typer.Option(help="openai, none, or module:create_judge")
    ] = "none",
    output: Annotated[Path, typer.Option(help="New output directory")] = Path(
        "results/run"
    ),
    jobs: Annotated[int, typer.Option(min=1, help="Cases to run concurrently")] = 1,
    caller: Annotated[str, typer.Option(help="Dynamic user module:create_caller")] = "crmvoicebench.simple_caller:create_caller",
    caller_tts: Annotated[str, typer.Option(help="User speech module:create_tts")] = "crmvoicebench.simple_tts:create_tts",
    max_turns: Annotated[int, typer.Option(min=1, max=100, help="Maximum agent turns per call")] = 12,
) -> None:
    """Run every case once, evaluate it, and save results.json."""
    from crmvoicebench.simple_eval import evaluate_run
    from crmvoicebench.simple_resume import (
        capture_agent_integration,
        capture_runtime_configuration,
        freeze_cases,
    )
    from crmvoicebench.simple_run import load_cases, load_factory, run_case, write_json

    if output.exists():
        raise typer.BadParameter("output exists; choose a new directory")
    try:
        selected = load_cases(cases)
        if any(not case.calls or case.turns for case, _ in selected):
            raise ValueError("new runs require dynamic caller scenarios without recorded turns")
        configuration = capture_runtime_configuration()
        integration = capture_agent_integration(agent, configuration)
        factory = load_factory(agent)
        caller_factory = load_factory(caller)
        tts_factory = load_factory(caller_tts)
        evaluator = _judge(judge)
    except (ValueError, TypeError, OSError, ImportError, AttributeError) as error:
        raise typer.BadParameter(
            f"invalid cases or adapter configuration ({type(error).__name__})"
        ) from None
    output = output.resolve()
    output.mkdir(parents=True)
    manifest = {
            "format": "crmvoicebench-simple-v1",
            "agent": agent,
            "judge": judge,
            "caller": caller,
            "caller_tts": caller_tts,
            "max_turns_per_call": max_turns,
            "dialogue_protocol": "dynamic-user-v1",
            "cases": [case.case_id for case, _ in selected],
            "execution_root": ".",
            "runtime_configuration": configuration,
            **({"agent_integration": integration} if integration is not None else {}),
            "case_sources": freeze_cases(output, selected),
            "run_state": "running",
            "process": {"host": socket.gethostname(), "pid": os.getpid()},
    }
    write_json(output / "manifest.json", manifest)

    def execute_case(item):
        case, source_directory = item
        directory = output / case.case_id
        run_case(
            case, source_directory, directory, agent_factory=factory, agent_name=agent,
            caller_factory=caller_factory, tts_factory=tts_factory, max_turns=max_turns
        )
        result = evaluate_run(directory, judge=evaluator)
        result.setdefault("case_id", case.case_id)
        return result

    results = []

    def record_result(result):
        results.append(result)
        positions = {case.case_id: index for index, (case, _) in enumerate(selected)}
        results.sort(key=lambda row: positions[row["case_id"]])
        # Update after each case. Later failures cannot erase earlier results.
        write_json(output / "results.json", _summary(results))
        typer.echo(f"{result['case_id']}: {result['status']}")

    try:
        if jobs == 1:
            for item in selected:
                record_result(execute_case(item))
        else:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                futures = [pool.submit(execute_case, item) for item in selected]
                for future in as_completed(futures):
                    record_result(future.result())
    except BaseException:
        manifest["run_state"] = "interrupted"
        write_json(output / "manifest.json", manifest)
        raise
    manifest["run_state"] = "finished"
    write_json(output / "manifest.json", manifest)
    typer.echo(f"Results: {output / 'results.json'}")
    if any(
        row["status"] in {"unknown", "error"} or row.get("unknown_checks")
        or row.get("metrics", {}).get("coverage", {}).get("incomplete", True)
        for row in results
    ):
        raise typer.Exit(1)


@app.command("resume")
def resume(
    source: Annotated[Path, typer.Option("--from", exists=True, file_okay=False,
                                       help="Saved batch to resume without changing its artifacts")],
    output: Annotated[Path, typer.Option(help="New directory for complete replacement attempts")],
    case_id: Annotated[list[str] | None, typer.Option("--case-id", help="Explicit eligible case scope; repeat as needed")] = None,
    jobs: Annotated[int, typer.Option(min=1, help="Concurrent whole-case restarts")] = 1,
    plan_only: Annotated[bool, typer.Option(help="Inspect eligible cases offline without creating output or providers")] = False,
) -> None:
    """Restart missing or explicitly recoverable cases from their original initial CRM."""
    from crmvoicebench.simple_resume import (
        ResumeValidationError,
        plan_resume,
        resume_batch,
    )

    try:
        if plan_only:
            plan = plan_resume(source, case_ids=case_id or [])
            typer.echo(json.dumps({key: value for key, value in plan.items()
                                   if key not in {"definitions", "source_manifest", "configuration"}},
                                  ensure_ascii=False, indent=2))
            return
        result = resume_batch(source, output, case_ids=case_id or [], jobs=jobs)
    except (ValueError, TypeError, OSError, ImportError, AttributeError, KeyError) as error:
        detail = str(error) if isinstance(error, ResumeValidationError) else type(error).__name__
        raise typer.BadParameter(f"cannot resume batch: {detail}") from None
    for row in result["cases"]:
        typer.echo(f"{row['case_id']}: {row['status']}")
    typer.echo(f"Results: {output.resolve() / 'results.json'}")
    if result["unknown"] or result["errors"] or result["metrics"]["coverage"]["incomplete"]:
        raise typer.Exit(1)


def _summary(results: list[dict]) -> dict:
    from crmvoicebench.simple_metrics import summarize_metrics

    protocol = "whole_case_requirement_judgment_v2"
    protocols = {row.get("judgment", {}).get("protocol") for row in results}
    if protocol in protocols and protocols != {protocol}:
        raise ValueError("cannot combine whole-case and legacy scoring protocols")
    return {
        "format": "crmvoicebench-simple-summary-v1",
        **({"judgment_protocol": protocol} if protocol in protocols else {}),
        "cases_total": len(results),
        "passed": sum(row["status"] == "pass" for row in results),
        "failed": sum(row["status"] == "fail" for row in results),
        "unknown": sum(row["status"] == "unknown" for row in results),
        "cases_with_unknown_checks": sum(bool(row.get("unknown_checks")) for row in results),
        "errors": sum(row["status"] == "error" for row in results),
        "metrics": summarize_metrics(results),
        "cases": results,
    }


@app.command("report")
def report_results(
    results: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    output: Annotated[Path | None, typer.Option(help="Optional new JSON report; existing files are preserved")] = None,
) -> None:
    """Report saved verdicts and metric ranges offline; make no model calls."""
    try:
        def reject_constant(_value):
            raise ValueError("nonfinite result JSON")

        saved = json.loads(results.read_bytes(), parse_constant=reject_constant)
        if not isinstance(saved, dict):
            raise TypeError("invalid result document")
        if saved.get("format") == "crmvoicebench-simple-result-v1":
            cases = [saved]
        elif saved.get("format") == "crmvoicebench-simple-summary-v1":
            cases = saved["cases"]
        else:
            raise ValueError("unsupported result document")
        if not isinstance(cases, list) or not cases or any(
            not isinstance(case, dict) or not isinstance(case.get("case_id"), str)
            or not case["case_id"].strip()
            or case.get("status") not in {"pass", "fail", "unknown", "error"}
            for case in cases
        ) or len({case["case_id"] for case in cases}) != len(cases):
            raise ValueError("invalid case inventory")
        summary = _summary(cases)
        if saved.get("demonstration_only") is True:
            summary.update(demonstration_only=True, benchmark_result=False)
        rendered = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if output is not None:
            if output.suffix.lower() != ".json":
                raise ValueError("report output must be JSON")
            # Exclusive creation also prevents replacing an input run, old result,
            # or an existing evidence file through an alias or concurrent writer.
            with output.open("x") as stream:
                stream.write(rendered)
    except (ValueError, OSError, TypeError, KeyError) as error:
        typer.echo(f"Report error ({type(error).__name__})", err=True)
        raise typer.Exit(1) from None
    typer.echo(rendered.rstrip())
    if summary["metrics"]["coverage"]["incomplete"]:
        raise typer.Exit(1)


@app.command("eval")
def evaluate(
    run_directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    judge: Annotated[
        str, typer.Option(help="openai, none, or module:create_judge")
    ] = "none",
    output: Annotated[
        Path | None, typer.Option(help="Optional new JSON result file")
    ] = None,
    jobs: Annotated[
        int, typer.Option(min=1, help="Cases to evaluate concurrently")
    ] = 1,
    cases: Annotated[
        Path | None,
        typer.Option(
            help="Revised case criteria; public inputs and caller audio must be unchanged"
        ),
    ] = None,
) -> None:
    """Evaluate saved audio and snapshots; never rerun the agent or CRM."""
    from crmvoicebench.simple_eval import evaluate_run, validate_result_output
    from crmvoicebench.simple_run import write_json

    try:
        evaluator = _judge(judge)
        revised = {}
        if cases is not None:
            from crmvoicebench.simple_run import load_cases

            for source in sorted(cases.glob("*.json")) if cases.is_dir() else [cases]:
                case, _ = load_cases(source)[0]
                if case.case_id in revised:
                    raise ValueError("duplicate revised case")
                revised[case.case_id] = source
        if (run_directory / "run.json").is_file():
            case_id = json.loads((run_directory / "run.json").read_bytes())["case"][
                "case_id"
            ]
            if cases is not None and set(revised) != {case_id}:
                raise ValueError("revised criteria inventory differs from saved run")
            result = evaluate_run(
                run_directory,
                judge=evaluator,
                output=output,
                criteria=revised.get(case_id),
            )
        else:
            manifest = json.loads((run_directory / "manifest.json").read_bytes())
            ids = manifest["cases"]
            if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
                raise ValueError("invalid case inventory")
            if cases is not None and set(revised) != set(ids):
                raise ValueError("revised criteria inventory differs from saved run")
            directories = [(run_directory / case_id).resolve() for case_id in ids]
            if any(
                directory.parent != run_directory.resolve() for directory in directories
            ):
                raise ValueError("invalid case path")
            target = output or run_directory / "results.json"
            validate_result_output(run_directory.resolve(), target)
            for directory in directories:
                validate_result_output(directory, target)

            def evaluate_case(directory):
                return evaluate_run(
                    directory, judge=evaluator, criteria=revised.get(directory.name)
                )

            if jobs == 1:
                results = [evaluate_case(directory) for directory in directories]
            else:
                with ThreadPoolExecutor(max_workers=jobs) as pool:
                    # map retains manifest order even when cases finish out of order.
                    results = list(pool.map(evaluate_case, directories))
            result = _summary(results)
            write_json(target, result)
    except (
        ValueError,
        OSError,
        ImportError,
        AttributeError,
        KeyError,
        TypeError,
    ) as error:
        typer.echo(f"Evaluation error ({type(error).__name__})", err=True)
        raise typer.Exit(1) from None
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    if (
        result.get("status") in {"unknown", "error"}
        or result.get("unknown_checks")
        or result.get("unknown", 0)
        or result.get("cases_with_unknown_checks", 0)
        or result.get("errors", 0)
        or result.get("metrics", {}).get("coverage", {}).get("incomplete", True)
    ):
        raise typer.Exit(1)


def main() -> None:
    app()


@app.command("doctor")
def doctor(
    require_api: Annotated[bool, typer.Option(help="Also require caller, judge, speech and agent API settings")] = False,
) -> None:
    """Check installation, bundled cases and API setting presence offline."""
    from crmvoicebench.release_checks import installation_report

    result = installation_report(DEFAULT_CASES, require_api=require_api)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pass":
        raise typer.Exit(1)


@app.command("smoke")
def smoke(
    output: Annotated[Path, typer.Option(help="New directory for offline demonstration artifacts")] = Path("runs/smoke"),
) -> None:
    """Exercise dynamic dialogue, real CRM writes and scoring without APIs."""
    from crmvoicebench.offline_demo import run_smoke

    try:
        result = run_smoke(output)
    except (ValueError, TypeError, OSError, ImportError) as error:
        raise typer.BadParameter(f"offline smoke failed ({type(error).__name__})") from None
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pass":
        raise typer.Exit(1)
