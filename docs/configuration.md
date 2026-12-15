# Configuration and adapters

All credentials come from environment variables. The CLI never reads a repository credential file or automatically loads `.env`. Load your own `.env` explicitly as shown in the README. You can also inject these variables through your usual secret manager.

Model names are configuration values, not an availability guarantee. Choose exact IDs supported by your API account and region. The package neither includes access to private services nor falls back silently to a different model. All model runs, caller generation, speech synthesis, transcription and semantic judging may incur provider charges.

## Shared benchmark services

| Role | Required settings | Optional overrides |
| --- | --- | --- |
| Dynamic caller | `CALLER_MODEL`, `CALLER_API_KEY` or `OPENAI_API_KEY` | `CALLER_BASE_URL` (otherwise `OPENAI_BASE_URL`), `CALLER_REASONING_EFFORT`, `CALLER_MAX_COMPLETION_TOKENS` (32768) |
| Caller speech | `ELEVENLABS_API_KEY` | `ELEVENLABS_MODEL` (`eleven_flash_v2_5`), `ELEVENLABS_VOICE_ID`, `ELEVENLABS_BASE_URL` |
| Whole-case judge | `OPENAI_JUDGE_API_KEY` or `OPENAI_API_KEY` | `OPENAI_JUDGE_MODEL` (`gpt-6.1-sol`), `OPENAI_JUDGE_REASONING_EFFORT` (`high`), `OPENAI_JUDGE_BASE_URL`, `OPENAI_JUDGE_TIMEOUT_SECONDS` (300) |
| Evaluation ASR | `ELEVENLABS_API_KEY` | `ELEVENLABS_ASR_BASE_URL`; `ELEVENLABS_ASR_MODEL` must be `scribe_v3` |

The caller endpoint defaults to `https://api.openai.com/v1`. It needs Chat Completions JSON-object output and `max_completion_tokens`; omit `CALLER_REASONING_EFFORT` if that API does not support it. The judge needs strict JSON-schema output and the selected reasoning effort. Caller and judge are independent of the tested agent.

## Agent adapters

Pass the selector or factory path below as `--agent`. All adapters use the same public CRM contract and authored tasks.

| Agent | Selector / factory | Settings |
| --- | --- | --- |
| OpenAI-compatible synchronous cascade | `openai` | `OPENAI_API_KEY`, `OPENAI_MODEL`; optional `OPENAI_BASE_URL`, `OPENAI_ASR_MODEL`, `OPENAI_TTS_MODEL`, `OPENAI_TTS_VOICE` |
| OpenAI native Realtime | `realtime` | `OPENAI_API_KEY` or `OPENAI_REALTIME_API_KEY`; optional `OPENAI_REALTIME_BASE_URL`, `OPENAI_REALTIME_MODEL`, `OPENAI_REALTIME_VOICE`, `OPENAI_REALTIME_TIMEOUT_SECONDS` |
| OpenAI native Audio Chat | `crmvoicebench.simple_audio_chat:create_agent` | `OPENAI_API_KEY` or `OPENAI_AUDIO_CHAT_API_KEY`; optional `OPENAI_AUDIO_CHAT_BASE_URL`, `OPENAI_AUDIO_CHAT_MODEL`, `OPENAI_AUDIO_CHAT_VOICE`, `OPENAI_AUDIO_CHAT_MAX_COMPLETION_TOKENS` |
| Google native Live | `gemini-live` | Google ADC credentials, `GOOGLE_CLOUD_PROJECT`; optional `GEMINI_LIVE_PROJECT`, `GEMINI_LIVE_LOCATION`, `GEMINI_LIVE_MODEL`, `GEMINI_LIVE_VOICE` |
| ElevenLabs Realtime | `eleven-realtime` | `ELEVENLABS_API_KEY`; `ELEVEN_REALTIME_MODEL` (`eleven_realtime_v1_mini` or `eleven_realtime_v1_max`), optional `ELEVEN_REALTIME_VOICE` |
| LiveKit Google cascade | `crmvoicebench.simple_livekit_cascade:create_agent` | Google ADC credentials, `GOOGLE_CLOUD_PROJECT`, `GEMINI_CASCADE_ASR_MODEL`, `GEMINI_CASCADE_MODEL`, `GEMINI_CASCADE_TTS_MODEL`; optional `GEMINI_CASCADE_VOICE` |
| LiveKit OpenAI cascade | `crmvoicebench.simple_livekit_mixed:create_gpt_flagship_agent` | `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_ASR_MODEL`, `OPENAI_TTS_MODEL`; optional `OPENAI_BASE_URL`, `OPENAI_TTS_VOICE` |
| LiveKit Anthropic cascade | `crmvoicebench.simple_livekit_mixed:create_claude_light_agent` or `:create_claude_flagship_agent` | `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`, OpenAI speech settings; see below |

`gemini-cascade` is a synchronous Google adapter; use the explicit LiveKit factory when requesting the LiveKit implementation. Factory names identify configurable adapter presets, not a scored model or a guarantee of relative model strength. Set each module ID explicitly for a reproducible comparison.

The ordinary cascade defaults to `gpt-4o-transcribe` and `gpt-4o-mini-tts` with `alloy`. LiveKit OpenAI presets can use different ASR defaults; always specify `OPENAI_ASR_MODEL` when comparing them. Native speech interfaces receive caller audio directly, with no benchmark ASR/TTS inserted into the subject model path. Independent evaluation ASR still applies.

## LiveKit

```bash
python -m pip install -e '.[livekit]'
```

The adapters use LiveKit Agents locally as the streaming ASR/LLM/TTS coordinator. They do not require a LiveKit Cloud account, room or server. The benchmark supplies complete caller WAVs in alternating turns; streaming output is not a full-duplex experiment.

OpenAI cascade:

```bash
# Set OPENAI_MODEL, OPENAI_ASR_MODEL and OPENAI_TTS_MODEL in your environment.
crmvoicebench run \
  --cases src/crmvoicebench/data/interactive/SALES-01.json \
  --agent crmvoicebench.simple_livekit_mixed:create_gpt_flagship_agent \
  --judge openai --output runs/livekit-openai
```

This adapter uses the OpenAI Responses API for its LLM and OpenAI audio APIs for speech. A custom `OPENAI_BASE_URL` must support these endpoints, not just Chat Completions. `MIXED_CASCADE_TIMEOUT_SECONDS` controls the turn deadline. Provider retry behavior and budget are fixed by the adapter; do not raise budgets selectively after observing a failure.

For Anthropic, the default backend is the official Anthropic API:

```bash
export ANTHROPIC_BACKEND=api
# Set ANTHROPIC_API_KEY and ANTHROPIC_MODEL, plus OPENAI_* speech settings.
crmvoicebench run \
  --cases src/crmvoicebench/data/interactive/SALES-01.json \
  --agent crmvoicebench.simple_livekit_mixed:create_claude_light_agent \
  --judge openai --output runs/livekit-claude
```

`ANTHROPIC_BASE_URL` optionally changes the API base. `ANTHROPIC_LIGHT_MODEL` and `ANTHROPIC_FLAGSHIP_MODEL` override `ANTHROPIC_MODEL` for their respective factories. ASR and TTS use OpenAI, so Claude runs still need `OPENAI_API_KEY` and the selected speech model IDs.

An optional Google-hosted Anthropic backend is supported with `ANTHROPIC_BACKEND=vertex`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` and ADC credentials. Supply a model ID enabled for that project and location. It does not use `ANTHROPIC_API_KEY` in this mode.

## Google authentication

For native Google Live, install `python -m pip install -e '.[google]'`. LiveKit includes its Google dependencies. Configure Application Default Credentials using your Google Cloud tooling (for example, `gcloud auth application-default login`) or your deployment's workload/service-account credentials, and set `GOOGLE_CLOUD_PROJECT`. Credentials are read by `google.auth.default()`; no personal project or credential path is embedded in the package. Enable the requested API and model in your own project.

## Custom agents

See [the adapter contract](adapters.md). Expose a `module:create_agent` factory and install it into the benchmark environment. Judge extensions similarly use `module:create_judge`. Do not pass private requirements or caller facts to the tested agent.

Before an expensive batch, use `crmvoicebench doctor --require-api` to check that required variables are present. This command is offline and cannot verify model access, key validity, quota or provider behavior. Then run a single real scenario. Keep exact models, budgets, API settings, concurrency and measurement protocol with your results.
