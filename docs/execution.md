# Execution, saved evidence and recovery

`crmvoicebench run` creates a new directory and refuses to overwrite an existing one. Every case has an isolated CRM and agent instance. Use `--jobs N` to run independent cases concurrently; turns inside a case preserve their order. Caller, agent, TTS, ASR and judge requests all consume API quota.

## Files

| Path inside a batch | Contents |
| --- | --- |
| `manifest.json` | Frozen inventory, runtime configuration and run state |
| `cases/` | The actual scenario definitions used for this batch |
| `<case-id>/run.json` | Interaction, tools, initial/final CRM state, status, timing and media hashes |
| `<case-id>/events.jsonl` | Incremental caller/tool/agent events |
| `<case-id>/audio/` | Actual caller and reply WAVs |
| `<case-id>/agent/` | Adapter output and provider evidence where supported |
| `<case-id>/result.json` | Evaluation decisions, metrics and evidence provenance |
| `results.json` | Aggregate results, applicable denominators and coverage |

Additional judge, transcription and source-binding artifacts are stored beside the case. Keep the whole run directory when transferring evidence. Generated runs contain task contents, recordings, model output and provider metadata and are ignored by Git by default. The manifest excludes API-key variables, but inspect custom adapter artifacts before sharing them.

## Recover an interrupted batch

```bash
crmvoicebench resume --from runs/full --output runs/recovery --plan-only
crmvoicebench resume --from runs/full --output runs/recovery --jobs 4
```

The offline plan lists eligible cases. Add repeated `--case-id CASE_ID` options to restrict the scope. Source case definitions and provider configuration are validated; provide the same credentials through your environment. Credentials are never loaded from an old manifest.

Recovery creates complete new attempts from the original case definitions and initial CRM state, preserves old attempts and records source provenance. It is intended for missing executions and proved recoverable network/process interruptions. A completed low score, tool-budget exhaustion or semantic uncertainty is not permission to rerun the agent for a better result. Do not replay a partial sequence of CRM mutations inside an interrupted stateful conversation.

Re-evaluating the same saved execution is a separate operation:

```bash
crmvoicebench eval runs/full --judge openai --output runs/rescored.json --jobs 4
crmvoicebench report runs/rescored.json
```

The agent and CRM are not rerun. Existing judgment evidence is preserved. A private criterion repair can use `--cases PATH` only when public inputs are unchanged; changing the caller, initial CRM or public rules requires a new execution of the affected cases.

## Exit codes

A fully measured `fail` is a valid outcome. Runs/reports with errors, unresolved criteria or incomplete metric coverage return exit 1. Configuration or command usage problems return a nonzero status with a concise error. Always inspect coverage and the actual case records; do not treat file existence as successful evaluation.
