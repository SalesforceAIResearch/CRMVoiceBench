# Connect an agent

An adapter is an importable factory returning a callable object:

```python
def create_agent():
    return MyAgent()

class MyAgent:
    def __call__(self, context, call_tool):
        # Read context["audio_path"] and context["session"].
        # Call public CRM tools with call_tool(name, arguments).
        # Write the spoken reply as a WAV under context["output_dir"].
        return {
            "text": "The actual reply text from your model.",
            "audio_path": str(reply_wav_path),
            "metadata": {"model": "your-exact-model-id"},
        }

    def close(self):
        pass
```

Run it with `crmvoicebench run --agent your_package.adapter:create_agent --judge openai --output runs/custom`. Install your package in the same environment first.

The factory is called once per case. Keep cross-turn/cross-call state on that instance and release resources in `close()`. Different cases have independent instances and databases and may run concurrently.

## Input

| Context key | Meaning |
| --- | --- |
| `audio_path` | Current caller WAV copied into the agent workspace |
| `output_dir` | Writable directory for this turn's response and evidence |
| `input_mode` | `audio` for new dynamic runs |
| `episode_index` | Zero-based call index within this scenario |
| `turn_index` | Zero-based assistant turn index within the current call |
| `session` | Public business context, `crm_schema`, and `tool_schemas` |

Only public data is passed to the agent. Private criteria, caller facts, future utterances and CRM snapshots are not provided. Discover CRM state through the advertised tools. The harness is a correctness boundary, not an OS sandbox; trusted adapter code shares the Python process. Do not load untrusted adapter plugins.

## Tools

Call `call_tool(name, arguments)` synchronously on the current agent turn thread. Return its actual result to your model. The tool schema uses `name`, `description` and `input_schema`. Tool results include status (`committed`, `rejected`, `duplicate`, or `failed`), payload, entity ID and reason when available. Do not translate a rejected operation into a successful mutation.

The callback is valid only during the current turn and has a fixed call budget. Public policies are evaluated from observed actions; the environment deliberately permits some policy-violating actions so violations can be measured. A successful API mutation alone does not establish policy compliance.

## Output and timing

Save a valid PCM WAV under `output_dir` and return its path. Return actual generated response text in `text`; do not fill it with a guessed transcript or case-specific expected answer. Include exact models/configuration in metadata and preserve provider artifacts in `output_dir`. Never archive authorization headers or keys.

For native interfaces, use the built-in adapters as the reference for raw wire/audio binding. A custom adapter does not automatically gain the built-in evidence authority of a source-bound model transcript. Supply missing evidence explicitly rather than claiming that a summary proves exact speech.

To measure latency, call `simple_timing.mark_input_end("complete_wav_handoff", "complete_wav")` at the defined handoff/input boundary and record the first playable nonzero output through `record_audio_chunk()` for streaming PCM or `mark_first_audio()` for a validated complete WAV. Reuse the built-in adapters' measurement boundaries and document input delivery mode. Omitting instrumentation produces missing timing, not an estimated value.

## Dynamic caller

The caller sees its own authored goal, facts, opening and actual conversation text. It does not inspect CRM, tool receipts or private scoring requirements. The next utterance is generated after the agent's reply and synthesized at runtime. This implementation uses synchronous alternating turns; the caller reads the returned reply text and does not directly listen to output audio. It does not measure full duplex, overlapping speech or interruptions.
