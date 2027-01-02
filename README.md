# halo-models

Runs the local model servers on a Strix Halo box (Ryzen AI Max+ 395, 128 GB, Framework Desktop):
an LLM, speech-to-text and voice cloning on the GPU, and Kokoro text-to-speech on the
CPU. Each server is a systemd user service that `halo` starts from one config file,
[`models.toml`](models.toml), plus `models.local.toml` for this machine's own models and settings.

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

Service and profile names come from the config files. `halo up` offers only what is stopped and
`halo down` only what is running; a partly running profile appears in both. A new subcommand or flag must be added to `_halo`.

Model weights and engines live outside the repo in `~/.local/share/halo-models/` (~159 GB):
`gufo/` (Gufo v0.45.0 and its models), `llama.cpp/`, `models/` (Qwen4 GGUFs for llama.cpp, Kokoro)
and `voices/` (cloned voice recordings: personal data, never in git).

## Commands

```
halo up assistant          # start a profile or services, wait until each answers its health check
halo up asr kokoro
halo status                # every service, running ones first: state, port, device, memory, health; NPU contexts and total GPU memory
halo status --sort memory  # largest first; or by name or port
halo switch qwen4-llamacpp # replace the running LLM (they share :8080)
halo down                  # stop everything halo started (or: halo down asr)
halo restart tts-clone     # e.g. after adding a cloned voice
halo voice                 # list the voices; `halo voice lfm3-male` changes the current one
halo voice create captain "An old Cornish sea captain"   # make a voice from a description (see below)
halo logs asr -f           # journalctl for one service
halo unit qwen4            # print the systemd unit a service gets
halo add owner/repo        # add a GGUF from Hugging Face (see below)
halo extension nemotron    # build a Gufo extension, for more model families
halo code                  # start the LLM if none is running, then OpenCode in the current folder
```

| Service | Port | Device | What |
|---|---|---|---|
| `qwen4` | 8080 | GPU | Qwen4 35B-A3B on Gufo, the default LLM (~32 GB) |
| `qwen4-llamacpp` | 8080 | GPU | Qwen4 on llama.cpp Vulkan, fallback engine with a web UI |
| `asr` | 8081 | GPU | Qwen3-ASR 1.7B speech-to-text (~7 GB) |
| `tts-clone` | 8084 | GPU | Qwen3-TTS 1.7B Base, speaks in the voices in `voices/` (~7 GB) |
| `kokoro` | 8085 | CPU | Kokoro-82M with British voices (`bm_george`, `bf_emma`, ...) |
| `tts-lfm3` | 8088 | GPU | LFM3-Audio 2B, a British female and male voice (~2.6 GB). Needs `halo extension lfm3` |
| `voices` | 8089 | CPU | One address for all the voices above; remembers the current one and starts the server it needs |
| `tts-design` | 8090 | GPU | VoxCPM2, makes voices from descriptions. Runs only during `halo voice create`. Needs `halo extension voxcpm` |

Profiles: `coding` (qwen4), `voice` (asr, kokoro, tts-clone), `assistant` (qwen4, asr, kokoro, voices).

`halo up` refuses to start something that would break a rule, before touching anything:
- **One LLM at a time.** They share port 8080; use `halo switch`.
- **The NPU fits three hardware contexts.** A fourth fails inside Gufo with `CREATE_HWCTX err=-22`. No service here uses the NPU now, so this only matters if you add one.
- **No port in use by a server halo didn't start,** such as an old `serve-*.sh` from `strix-halo-llm`.

Services are not enabled at boot, and they stop when you log out unless lingering is on
(`loginctl enable-linger`). Logs go to the user journal.

## APIs

`qwen4` listens on 0.0.0.0, so anything on the LAN can use it; everything else binds to 127.0.0.1.
None of them has an API key, and CORS allows all origins.

- **LLM**, `http://127.0.0.1:8080/v1`: OpenAI-compatible chat completions with tool calls; Gufo is also Anthropic-compatible.
  - Every LLM answers to `local-llm`, so an app that uses that name follows `halo switch`.
  - Each also has its own name, such as `qwen4-35b-a3b`. Gufo rejects the name of a model that isn't running.
  - Thinking is set per request with `reasoning_effort`: `none` or `low` for voice, `low` for coding.
  - Prompt caching is automatic: keep the start of the prompt stable.
- **Speech-to-text**, `POST :8081/v1/audio/transcriptions`: model `qwen3-asr-1.7b`. Takes WAV, FLAC, MP3, Ogg, WebM or M4A. Live audio streams over `/v1/realtime`.
- **Any voice**, `POST :8089/v1/audio/speech`: `{"input", "voice", "response_format": "wav"|"pcm"}`, passed on to whichever server has that voice.
  - `"voice": "current"` follows `halo voice`. The choice survives restarts.
  - Over HTTP (send `Content-Type: application/json`): `GET /voices` lists the voices with what each is like. `POST /voice` with `{"voice": "lfm3-male"}` changes it, and takes loose names such as "the storyteller". `POST /voices` with `name`, `description` and optionally `text` makes one, like `halo voice create`, and switches to it.
  - **Cloning by talking:** `:8089/v1/audio/transcriptions` passes speech on to speech-to-text. After `POST /voices/listen` with a `name` (and `"replace": true` to redo a recording), it keeps what it hears for up to 90 s. `POST /voices/clone` with `{}` then makes that a voice and switches to it, or answers 409 if there's less than 6 s of speech so far. Otherwise it keeps no audio. halo-assistant uses this for "clone my voice".
    - DeepFilterNet takes the background noise out first, by 20 dB at most, as a clone copies it. The untouched recording stays in `voices/originals/`. Without DeepFilterNet or ffmpeg, the recording is used as it is, and the log says so.
    - To install DeepFilterNet (36 MB; it runs in an empty container without network, and only if its checksum matches):

      ```
      mkdir -p ~/.local/share/halo-models/deep-filter && cd ~/.local/share/halo-models/deep-filter
      curl -L -o deep-filter https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-unknown-linux-musl
      chmod +x deep-filter
      ```
  - If a voice's server isn't running, Kokoro's `bm_daniel` speaks instead.
  - `tts-lfm3` and `tts-clone` run only while the current voice needs them: changing the voice starts one and stops the other, in 1-3 s. So asking for one of their voices by name works only while its server is running.
- **Cloned voices**, `POST :8084/v1/audio/speech`: `voice` is a name from `GET /v1/audio/voices`. `response_format` is `wav`, or `pcm` for streaming.
- **Kokoro**, `POST :8085/v1/audio/speech`: `{"input", "voice", "response_format": "wav"|"pcm", "speed"}`. The `pcm` format streams 16-bit 24 kHz mono audio, one sentence at a time, with first audio after about 0.2-0.4 s. Voices in `KOKORO_SPLIT_VOICES` start a long first sentence with its first clause, to speak sooner.

## Making a voice from a description

```
halo voice create captain "An old Cornish sea captain with a warm, weathered voice and a rolling West Country accent."
aplay ~/.local/share/halo-models/voices/captain.wav   # listen
halo voice create captain "..." --replace             # another take
halo voice create captain "..." --replace --text "Alright, my lover? Where be that boat to, then? She were tied up proper job last night, and I'll be taking her out dreckly."
halo voice captain                                    # use it
halo voice remove captain
```

It takes about 7 s. VoxCPM2 records a few sentences in that voice, speech-to-text checks the words, and `tts-clone` then
speaks in it. Say the age, sex, accent and manner.

**For a stronger regional accent,** write what the recording says yourself, with `--text`: 20 to 60 words, spelled and phrased
in the dialect. The accent follows the words, and the clone keeps it for ordinary replies. The files go in `voices/`: the recording, its transcript, and a `.json` with the description.

## Adding a model from Hugging Face

```
halo add unsloth/Qwen3.8-27B-GGUF              # UD-Q4_K_XL if there is one, else Q4_K_M
halo add owner/repo:UD-Q5_K_XL --name my-model --context 65536
halo add owner/repo --dry-run                  # show the plan, change nothing
```

It downloads the model, appends a service to `models.local.toml` and prints an entry for OpenCode's config.
It takes the first engine that works, fastest first:

1. **Gufo's own catalog** (`gufo model list`): installed with its drafter and vision file.
2. **Gufo with the downloaded file,** if a short benchmark of it succeeds. Gufo supports particular model families, so this mostly suits fine-tunes and other quants of those. The drafter of an installed model with the same base model is used if it makes generation faster. The benchmark needs the GPU, so stop the running LLM first.
3. **llama.cpp,** which runs most GGUFs.

If Gufo refuses a file from a family it supports, it can sometimes be converted: see [Adapting a GGUF for Gufo](docs/notes.md#adapting-a-gguf-for-gufo).

`--engine gufo` or `--engine llamacpp` forces one. Needs the `hf` command; set `HF_TOKEN` for gated models.

Gufo extensions add more model families; `halo add` suggests one when a name matches:

```
halo extension gemma4                          # then run halo add again
```

This builds a reviewed release from Gufo's registry in its `gufo-runtime` container image (3.6 GB, needs
podman), because the release archive has no extension SDK. The module goes to
`~/.local/share/gufo/extensions`, and Gufo servers load it the next time they start.

## Changing things

- **Change a model, or add one by hand:** edit `models.toml`, then `halo restart <name>`. Every start rewrites the units from the config.
- **Keep a change to this machine:** put it in `models.local.toml`, which git ignores and `halo` merges over `models.toml`. New services go in as usual. To change an existing one, set `override = true` and only what differs; lists such as `command` are replaced whole:

  ```toml
  [services.kokoro]
  override = true
  env = { KOKORO_THREADS = "4" }
  ```
- **Add a cloned voice:** put `<name>.wav` (up to about 20 s, trimmed) and `<name>.txt` (its exact transcript) in `~/.local/share/halo-models/voices/`, then `halo restart tts-clone`. A transcript that doesn't match the audio makes Gufo produce noise. Only clone your own voice or that of someone who has agreed.
- **Update Gufo:** it releases every few days.
  1. Download the new `gufo-vX.Y.Z-linux-x86_64.tar.gz` and its `.sha256`, and check it with `sha256sum --check`.
  2. Extract it into `~/.local/share/halo-models/gufo/`.
  3. Point `[paths] gufo` at it.
  4. If you use Gufo extensions, rebuild them with `halo extension update`.
  5. Restart the services.
- **Run the tests:** `uv run pytest` checks the config, the rules and the generated units. It doesn't need systemd or the models.

See [docs/notes.md](docs/notes.md) for the hardware limits and known problems.
