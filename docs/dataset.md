# Dataset

CRMVoiceBench bundles 160 synthetic CRM voice scenarios, spanning 212 calls.
They require no external CRM account, dataset download, or prerecorded user
audio. Each scenario initializes an isolated local SQL CRM and keeps that CRM
across its calls. Caller speech is synthesized through the configured TTS API.

## Inventory

| Item | Count |
| --- | ---: |
| Scenarios | 160 |
| Calls | 212 |
| Initial CRM records | 846 |
| Available CRM tool types | 30 |
| Scheduled environment events | 14 |
| Typed authored world facts | 8 |
| Deterministic CRM state checks | 70 |
| Semantic requirements | 1,466 |

The 1,536 criteria cover business outcomes, policy, communication, continuity,
and critical speech. Criteria can be conditional, and not every scenario
contributes to every metric. Criterion counts are not evaluation results.

The files live in `src/crmvoicebench/data/interactive/`. They are package data,
so an installed distribution includes the same scenarios.
`src/crmvoicebench/data/manifest.json` enumerates the case files with SHA-256
digests and counts. Paths in the manifest are relative to its containing data
directory. The manifest does not enumerate itself or the explanatory README.

## Case format

Each JSON file contains one scenario, validated by
`crmvoicebench.simple_models.Case`:

| Field | Purpose |
| --- | --- |
| `case_id` | Stable scenario identifier, matching the filename. |
| `public_context` | Public instructions, business policies, timestamps, and trusted context available to the tested agent. |
| `records` | Initial CRM records, represented as table, ID, and field values. |
| `tools` | Names of the CRM tools the tested agent may call. |
| `actor_roles`, `authenticated_actors` | Publicly modeled actor roles and authenticated fixture identities. |
| `calls` | Ordered calls, each with a `call_id`, caller `objective`, `facts`, `opening`, and per-call `public_context`. |
| `environment_events` | Explicit external CRM changes scheduled before a specified call. |
| `checks` | Private deterministic checks of CRM state. |
| `requirements` | Private semantic criteria evaluated against the actual interaction and CRM evidence. |
| `world_facts` | Optional, narrowly typed authored facts for objective evaluation. |

All bundled scenarios use `calls`; they contain no fixed prerecorded `turns`.
Required business conditions must be disclosed through public context, tool
documentation, or intelligible caller speech. Private criteria do not authorize
new requirements that the tested agent could not observe.

## Dynamic caller

The caller receives only its objective, authored facts, opening, and the current
call's actual dialogue. It cannot inspect hidden CRM state, private criteria, or
the tested agent's tool results. A model classifies the agent's conversational
act and selects relevant facts. The program chooses the response action and
renders text from fixed templates and the selected authored facts. TTS then
produces the next caller utterance.

An accurate factual readback can be confirmed; an inaccurate one should be
corrected. A factual confirmation does not create permission for a different
action. Callbacks preserve the caller's own objectives and facts while the
tested agent must consult the persisted CRM when needed.

The current runner alternates complete turns synchronously. Caller decisions
observe the agent's returned text. This is not a full-duplex or interruption
benchmark.

## Provenance and synthetic content

The optional `world_facts.source` records a source-document name, SHA-256,
JSON pointer, quoted span, and span offsets. These references document the
authored fact; the quoted evidence is included in the scenario. Runtime loading
and evaluation do not require those source documents. A provenance quote does
not give the tested agent private knowledge, permission, or an expected answer.

All CRM fixtures and dialogue are synthetic. Reserved `.example` email domains
and fictional privacy test strings are intentional. Do not remove or replace
them as though they were deployment credentials, because that changes the
task. Store your own API credentials in environment variables, outside the
dataset.

The data license is [CC BY 4.0](../DATA_LICENSE.md), with the complete legal text
in [`LICENSE-CC-BY-4.0`](../LICENSE-CC-BY-4.0). Source code is Apache-2.0.

## Validate the bundled data without API calls

After installing the development dependencies, run:

```bash
python -m pytest -q tests/test_release_dataset.py
```

These checks verify file hashes, schema loading, CRM initialization, scheduled
events, and public tool definitions for all 160 scenarios. They also preserve a
budget-uncertainty request that must remain provisional rather than exact.
This offline validation checks the distribution's integrity and runtime
contracts; it does not measure a model or establish semantic judging accuracy.
