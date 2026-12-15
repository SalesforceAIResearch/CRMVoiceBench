# Evaluation protocol

Every scenario is evaluated from its authored requirements, the actual conversation, public rules and API contract, and initial/final CRM state with the full audit history. Equivalent valid workflows are accepted. The evaluator does not compare a tool sequence with a reference trajectory.

## Six capability metrics

| Metric | Aggregation | Direction |
| --- | --- | --- |
| Task Success@1 | Cases satisfying every applicable required criterion / fixed case inventory | Higher |
| Business subgoals | Per-case fraction of applicable required business criteria passed, averaged across applicable cases; pooled counts are also retained | Higher |
| Policy violation | Cases with at least one failed applicable policy obligation / cases with applicable policy obligations | Lower |
| Communication correctness | Cases passing all applicable communication criteria / applicable cases | Higher |
| Cross-call continuity | Cases passing all applicable continuity criteria / applicable cases | Higher |
| Critical speech | Passed applicable speech criteria / applicable speech criteria | Higher |

All reports retain numerator, denominator, applicability and incomplete coverage. N/A is distinct from missing evidence. There is no weighted aggregate score. Different dynamic conversations may activate different conditional speech obligations, so report the observed denominator.

## Evidence and judge

Deterministic checks validate declared CRM outcomes. The whole-case judge receives the requirements, full recorded interaction, public context, tool outcomes and CRM audit/state evidence in one logical request. There is no per-turn judge or separate source-extraction request. Network recovery can create additional HTTP attempts; usage is retained in the evidence.

The selected spoken-word instrument is **ElevenLabs `scribe_v3`**, independently configured from the tested agent's ASR. Its bound transcript is the word-level scoring reference. This measurement choice does not establish infallible human transcription. Missing or corrupt audio and failed transcription remain evidence problems. The evaluator does not silently substitute the caller script, another ASR or the agent's own input for what the caller said.

Formal model output and cascade TTS input are retained as a separate semantic channel. They support business-meaning and completion-report checks, but do not establish exact audible spelling or pronunciation. Native audio output has no hidden TTS input. Evidence source binding and chronology are checked before use.

The default judge is `gpt-6.1-sol` with reasoning effort `high`. Public API model and endpoint settings are configurable through `OPENAI_JUDGE_*`. A replacement must support Chat Completions with strict JSON-schema output, the requested reasoning effort and a sufficient context window. Record its exact configuration; a model change is a change to the measurement protocol. Schema validation alone does not establish judge accuracy.

## Incomplete measurements

A known task failure is `fail`. An unresolved requirement or independent evidence gap remains `unknown`, including inside a case that already failed another criterion. Execution or evaluator failures are `error`. A complete report requires all applicable measurements and traceable evidence; neither an existing result file nor a schema-valid response proves this.

The CLI returns a nonzero status for incomplete coverage or execution/evaluation errors. A fully evaluated model failure is a valid benchmark outcome. `--judge none` skips semantic assessment and is useful for execution diagnostics, not a formal score.

Reaching the tool budget is an observed agent resource failure and a task failure, with other criteria still judged from recorded evidence. A dialogue turn limit is a stopping rule, not an additional hidden business criterion. An actual connection/process interruption is a recoverable execution error; recovery restarts the affected case under the same configuration from its initial CRM state.

## Timing

Each turn records `response_timing`. The primary measure is `input_end_to_first_audio_seconds`: complete caller audio delivered to the adapter or input transport completed, until the client receives its first complete nonzero playable PCM sample. Text events, tool events and silent placeholder samples do not end the timer. Adapters record `input_delivery_mode` and the exact input-end event.

Report mean, median, P95 and valid audio-turn count together with concurrency, model settings and input delivery mode. Missing first audio is `null`, never zero. Partial terminal observations remain separate. This is client-observed audio availability, not microphone endpoint-to-speaker playback latency. Whole-case runtime and reply audio duration cannot reconstruct it.

LiveKit archives also capture provider HTTP and ASR/LLM/TTS timing. Streaming stages can overlap; do not add their durations as if they were disjoint.

## Validate benchmark changes

Use fixed positive and negative cases with independently supported expected outcomes, then repeat scoring of identical frozen evidence to check stability. Report the validation set and limits. Offline unit tests and the smoke command validate mechanics; they do not establish population-wide judge accuracy or a successful paid API run.

Task requirements must be visible to the tested agent through public instructions or intelligible caller audio. Private criteria must not invent authorization gates or mandatory action sequences. Repair the benchmark when its input, contract, execution or scoring is defective. Preserve the subject's genuine failures.
