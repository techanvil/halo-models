# halo-models

Runs the local model servers on a Strix Halo box (Ryzen AI Max+ 395, 128 GB, Framework Desktop):
an LLM on the GPU, speech-to-text and voice cloning on the NPU, and Kokoro text-to-speech on the
CPU. Each server is a systemd user service that `halo` starts from one config file,
[`models.toml`](models.toml).

This grew out of the R&D repo [`strix-halo-llm`](../strix-halo-llm), which keeps the benchmarks and
the history of why each choice was made. Apps (such as `halo-assistant`) talk to these servers only
over their HTTP APIs.

## Setup

```
pipx install uv                       # once
uv sync                               # creates .venv with the halo CLI and Kokoro's dependencies
ln -s "$PWD/.venv/bin/halo" ~/.local/bin/halo
```

Tab completion for zsh: link `completions/_halo` into a folder on your `fpath` (here
`~/.zsh-completion`, added in `.zshrc` before `compinit` or oh-my-zsh), then rebuild zsh's cache:

```
ln -s "$PWD/completions/_halo" ~/.zsh-completion/_halo
rm -f ~/.zcompdump*; exec zsh
```

Service and profile names come from `models.toml`; a new subcommand or flag must be added to `_halo`.

Model weights and engines live outside the repo in `~/.local/share/halo-models/` (~194 GB):
`gufo/` (Gufo v0.45.0 and its models), `llama.cpp/`, `models/` (Qwen4 GGUFs for llama.cpp, Kokoro)
and `voices/` (cloned voice recordings: personal data, never in git).

## Commands

```
halo up assistant          # start a profile or services, wait until each answers its health check
halo up asr kokoro
halo status                # every service: state, port, device, health; NPU contexts and GPU memory
halo switch flash-next     # replace the running LLM (they share :8080)
halo down                  # stop everything halo started (or: halo down asr)
halo restart tts-clone     # e.g. after adding a cloned voice
halo logs asr -f           # journalctl for one service
halo unit qwen4            # print the systemd unit a service gets
halo code                  # start the LLM if none is running, then OpenCode in the current folder
```

| Service | Port | Device | What |
|---|---|---|---|
| `qwen4` | 8080 | GPU | Qwen4 35B-A3B on Gufo, the default LLM (~32 GB) |
| `flash-next` | 8080 | GPU | Qwen3.8 Flash-Next on Gufo, slower, for hard problems (~86 GB) |
| `qwen4-llamacpp` | 8080 | GPU | Qwen4 on llama.cpp Vulkan, fallback engine with a web UI |
| `asr` | 8081 | NPU (1 context) | Qwen3-ASR 1.7B speech-to-text |
| `tts-clone` | 8084 | NPU (2 contexts) | Qwen3-TTS 1.7B Base, speaks in the voices in `voices/` |
| `kokoro` | 8085 | CPU | Kokoro-82M with British voices (`bm_george`, `bf_emma`, ...) |

Profiles: `coding` (qwen4), `voice` (asr, kokoro, tts-clone), `assistant` (qwen4, asr, kokoro).

`halo up` refuses to start something that would break a rule, before touching anything:
- **One LLM at a time.** They share port 8080; use `halo switch`.
- **The NPU fits three hardware contexts.** A fourth fails inside Gufo with `CREATE_HWCTX err=-22`. Voice cloning needs two: one, plus one more while it reads a new reference recording.
- **No port in use by a server halo didn't start,** such as an old `serve-*.sh` from `strix-halo-llm`.

Services are not enabled at boot, and they stop when you log out unless lingering is on
(`loginctl enable-linger`). Logs go to the user journal.

## APIs

`qwen4` listens on 0.0.0.0, so anything on the LAN can use it; everything else binds to 127.0.0.1.
None of them has an API key, and CORS allows all origins.

- **LLM**, `http://127.0.0.1:8080/v1`: OpenAI-compatible chat completions with tool calls; Gufo is also Anthropic-compatible.
  - Gufo only accepts the name it serves: `qwen4-35b-a3b` or `qwen3.8-flash-next`.
  - Thinking is set per request with `reasoning_effort`: `none` or `low` for voice, `low` for coding.
  - Prompt caching is automatic: keep the start of the prompt stable.
- **Speech-to-text**, `POST :8081/v1/audio/transcriptions`: model `qwen3-asr-1.7b`. Takes WAV, FLAC, MP3, Ogg, WebM or M4A. Live audio streams over `/v1/realtime`.
- **Cloned voices**, `POST :8084/v1/audio/speech`: `voice` is a name from `GET /v1/audio/voices`. `response_format` is `wav`, or `pcm` for streaming.
- **Kokoro**, `POST :8085/v1/audio/speech`: `{"input", "voice", "response_format": "wav"|"pcm", "speed"}`. The `pcm` format streams 16-bit 24 kHz mono audio, one sentence at a time, with first audio after about 0.15 s.

## Changing things

- **Add or change a model:** edit `models.toml`, then `halo restart <name>`. Every start rewrites the units from the config.
- **Add a cloned voice:** put `<name>.wav` (up to about 20 s, trimmed) and `<name>.txt` (its exact transcript) in `~/.local/share/halo-models/voices/`, then `halo restart tts-clone`. A transcript that doesn't match the audio makes Gufo produce noise. Only clone your own voice or that of someone who has agreed.
- **Update Gufo:** it releases every few days.
  1. Download the new `gufo-vX.Y.Z-linux-x86_64.tar.gz` and its `.sha256`, and check it with `sha256sum --check`.
  2. Extract it into `~/.local/share/halo-models/gufo/`.
  3. Point `[paths] gufo` at it.
  4. Restart the services.
- **Run the tests:** `uv run pytest` checks the config, the rules and the generated units. It doesn't need systemd or the models.

See [docs/notes.md](docs/notes.md) for the hardware limits and known problems.
