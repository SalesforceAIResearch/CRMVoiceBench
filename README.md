# CRMVoiceBench

CRMVoiceBench evaluates whether a voice agent can complete CRM work through conversation and tools. Each scenario starts from an isolated CRM database. A dynamic caller responds to the agent, and evaluation checks the actual interaction, CRM changes and public business rules.

**160 scenarios · 212 calls · 30 CRM tools · 6 capability metrics**

The release includes synthetic task definitions, the transactional CRM environment, agent adapters, evidence capture and the evaluator. Bring your own API credentials for model runs. No experiment results, credentials or prerecorded conversations are included.

## Install

Python **3.12+** on Linux or macOS is required. From this directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
crmvoicebench doctor
```

Alternatively, `uv sync --locked` installs the locked environment; prefix commands with `uv run`.

If SoundFile cannot load the audio library, install your OS package for `libsndfile` (`libsndfile1` on Debian/Ubuntu, `libsndfile` with Homebrew). Windows is not currently supported because evidence review uses POSIX file locking.

## Try the pipeline without API keys

```bash
crmvoicebench list
crmvoicebench smoke --output runs/smoke
crmvoicebench report runs/smoke/results.json
```

The smoke command generates control tones locally, runs a deterministic demonstration agent against the real CRM, and evaluates a small demonstration task. It checks installation, the dynamic loop, tool execution and saved results. It does not measure speech understanding or model quality. Use a new output directory for each attempt.

The 160 bundled scenarios are available after installation, from any working directory.

## Run a model

Copy the environment template and set your own keys and model IDs:

```bash
cp .env.example .env
# Edit .env before loading it.
set -a
source .env
set +a
```

The CLI reads environment variables; it does not automatically load `.env`. The agent, simulated caller and judge are separate roles. Their endpoints and models can be configured independently. The default adapter expects OpenAI-compatible ASR, chat/tool-calling and TTS APIs. Caller speech and evaluation transcription use ElevenLabs.

Run one scenario first:

```bash
crmvoicebench run \
  --cases src/crmvoicebench/data/interactive/SALES-01.json \
  --agent openai --judge openai \
  --jobs 1 --output runs/first-case
crmvoicebench report runs/first-case/results.json
```

Then run the full inventory:

```bash
crmvoicebench run --agent openai --judge openai --jobs 4 --output runs/full
```

These commands make paid API calls. Start with one case and increase concurrency to match your provider limits. `--judge none` records execution and deterministic checks, but leaves language requirements unassessed. It cannot produce a complete benchmark score.

The caller needs a chat API with JSON mode and a sufficiently capable model. Formal judging needs structured JSON-schema output, the configured reasoning effort, and enough context for the complete case. The historical judge default is `gpt-6.1-sol` with `high`; set `OPENAI_JUDGE_MODEL`, `OPENAI_JUDGE_BASE_URL` and, if needed, its separate key to a configuration your account supports. No private model endpoint is required by the package. A different judge changes the measurement configuration and must be reported.

See [configuration and adapters](docs/configuration.md) for LiveKit, native audio, Google and Anthropic setups, or [the adapter contract](docs/adapters.md) to connect your own agent.

## Evaluate or resume saved runs

Re-evaluate saved evidence without rerunning the agent:

```bash
crmvoicebench eval runs/full --judge openai --output runs/rescored.json --jobs 4
```

Inspect interrupted work and restart eligible cases in a new directory:

```bash
crmvoicebench resume --from runs/full --output runs/recovery --plan-only
crmvoicebench resume --from runs/full --output runs/recovery --jobs 4
```

Resume restarts an eligible case from its original CRM state and preserves the prior attempt. It does not replay partial CRM mutations or rerun completed business failures to select a better score. See [execution and outputs](docs/execution.md).

## Evaluation

Evaluation combines deterministic CRM checks with **one whole-case LLM judgment** using the requirements, complete interaction and actual CRM outcome. ElevenLabs `scribe_v3` is the selected spoken-word reference. Recorded model/TTS text is also preserved for business semantics; it does not prove exact pronunciation.

The six capability metrics are task success, business subgoals, policy violation, communication correctness, cross-call continuity and critical speech. They are reported separately, with applicable denominators and coverage. Response timing is measured from adapter handoff or input-transport end (as recorded for each adapter) to the first playable nonzero audio received by the client. It is not acoustic endpoint-to-speaker latency. Details: [evaluation](docs/evaluation.md).

A low agent score is a benchmark result. Fix unclear tasks, hidden rules, broken execution or unsupported scoring claims in the benchmark; do not silently tune the tested agent to improve that score. Unresolved evidence and execution errors remain visible and must not be presented as completed measurements.

## Layout

```text
src/crmvoicebench/           CLI, dynamic runtime, adapters, evaluator
  data/interactive/         160 synthetic scenario JSON files
  data/manifest.json         Dataset inventory and SHA-256 digests
  world/                    CRM tables, transactions and public tool schemas
docs/                       Setup, contracts and scoring definitions
examples/                   Small examples, with no saved runs
tests/                      Offline regression tests
```

Dataset schema, privacy fixtures and licensing: [dataset guide](docs/dataset.md). To run the offline tests, install `python -m pip install -e '.[dev]'`, then run `pytest`. See [CONTRIBUTING.md](CONTRIBUTING.md).

Code is licensed under [Apache-2.0](LICENSE). Authored synthetic task data is licensed under [CC BY 4.0](DATA_LICENSE.md). Generated recordings depend on the API provider terms and are not distributed with this release.
