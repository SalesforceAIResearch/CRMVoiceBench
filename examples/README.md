# Examples

Run `crmvoicebench smoke --output runs/smoke` for a self-contained offline demonstration. The implementation is in `crmvoicebench.offline_demo`: a deterministic caller, control-tone generator and stub agent exercise a two-turn clarification and an actual CRM update. It does not perform speech recognition or synthesize speech.

For a real API example, follow the one-case command in the [README](../README.md). For custom models, start from the [adapter contract](../docs/adapters.md). This directory intentionally contains no generated conversations, credentials or saved experiment outputs.
