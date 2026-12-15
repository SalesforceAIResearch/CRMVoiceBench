# Interactive CRM scenarios

This directory contains **160 synthetic scenarios across 212 calls**. All cases
use dynamic user interaction. Each call starts with an authored request, and
subsequent caller turns respond to the tested agent's actual conversation.
Caller audio is synthesized when a case runs; no prerecorded audio is required.

Each JSON file is self-contained: it supplies the CRM fixtures, available tools,
public business rules, caller objectives and facts, scheduled environment
events, and private outcome criteria. See the
[dataset guide](../../../../docs/dataset.md) for the field descriptions and the
boundary between caller, tested agent, and evaluator.

[`../manifest.json`](../manifest.json) lists the exact case files, SHA-256
digests, byte counts, and call counts. Provenance references inside a scenario
describe authored source spans; the referenced source documents are not needed
at runtime.

The scenario data is licensed under
[CC BY 4.0](../../../../DATA_LICENSE.md). The software is licensed separately
under Apache-2.0.
