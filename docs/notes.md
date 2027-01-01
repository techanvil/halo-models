# Hardware notes and known problems

Measurements and history behind these notes are in `strix-halo-llm` (`docs/benchmarks.md`,
`docs/notes.md`).

## GPU and NPU busy at the same time

Heavy GPU work (especially LLM prompt processing) at the same time as sustained NPU work can make Strix Halo machines log
Data Fabric errors, corrupt NPU results, and hang or reset ("data fabric sync flood"). See
[ROCm/TheRock#8709](https://github.com/ROCm/TheRock/issues/8709) and amd/xdna-driver#1605.

- AMD says the fix is power-management firmware (PMFW/SMU) **100.8.0 or later**, which ships in vendor BIOS updates.
  This machine (Framework Desktop, BIOS 03.06 of 2026-07-13) reports SMU **100.8.0**: the first version with the fix. Check it with:
  `sudo sh -c 'cat /sys/kernel/debug/dri/*/amdgpu_firmware_info' | grep '^SMC'`.
- **The fix doesn't settle it.** Reports in that issue (December 2026):
  - Hangs on PMFW 100.16.0 during continuous overlap.
  - Hangs with the fabric clock held at its top level.
  - One reset under NPU-only load.
  - Holding the fabric clock (`pp_dpm_fclk`) helped some people; turning off "Eco Mode" in the BIOS helped one.
- **Policy here:** keep heavy GPU and NPU work from overlapping. halo-models can't see requests, so this is the app's job. Since 2026-12-30 no service here uses the NPU: the LLMs, speech-to-text and cloned voices are on the GPU, and Kokoro is on the CPU. This matters again if you add an NPU service or `--npu`.
- No hardware errors have been seen on this machine so far (fabric clock on `auto`).

## NPU

- **It needs the IOMMU on** (the kernel default). With `amd_iommu=off` it fails with `err=-19`. Leaving the IOMMU on cost the LLM no measurable speed.
- **It fits three hardware contexts;** a fourth fails with `CREATE_HWCTX err=-22`. Speed:
  - Speech-to-text: 0.55–0.9 s per 2–4 s command. It now runs on the GPU instead (see below).
  - Cloned voice: about 1.6x real time. Also on the GPU now. On the NPU it needs two contexts: one, plus one more while it reads a new reference recording.
  - Having models loaded costs nothing; two requests at once share the NPU and each slows down.

## Speech-to-text: GPU or NPU

`asr` ran on the NPU until 2026-12-30. Median times for Qwen3-ASR 1.7B with Gufo v0.45.0, on speech made with Kokoro:

| Clip | NPU, idle | GPU, LLM idle | GPU, LLM writing | GPU, LLM reading 25k tokens |
|---|---|---|---|---|
| 1.9 s | 0.57 s | 0.08 s | 0.13 s | 0.13 s |
| 4.0 s | 0.80 s | 0.10 s | 0.17 s | 0.18 s |
| 8.7 s | 1.55 s | 0.24 s | not tested | not tested |

- The transcripts were identical. After a minute idle, the 4.0 s clip took 0.91 s on the NPU and 0.11 s on the GPU.
- With the LLM (a Qwen4 35B) busy, the slowest of 75 requests took 0.21 s, and each held the LLM up by roughly 0.1 s.
- Memory: about 9.6 GiB on the NPU and 7.2 GiB on the GPU, measured in different ways.
- To go back, add `--npu` to the command and set `device = "npu"`.

## Text-to-speech: GPU, NPU or CPU

`tts-clone` ran on the NPU until 2026-12-30. Medians of 4-6 runs with Gufo v0.45.0, streaming `pcm`, one short and one
three-sentence text. "LLM writing" is a Qwen4 35B writing an essay throughout:

| | Cloned voice, GPU | Kokoro, CPU |
|---|---|---|
| Speed, LLM idle | 4x real time (NPU: about 1.6x) | 10-11x |
| Speed, LLM writing | 2.2x | 4.3x |
| First audio data, LLM idle | 0.02 s | 0.27-0.43 s |
| First audio data, LLM writing | 0.03-0.21 s | 0.6-1.0 s |
| LLM while it speaks nonstop (92-98 t/s alone) | 42-48 t/s | 84-92 t/s |

- The cloned voice always stayed ahead of playback. It used about 7.4 GiB of GPU memory.
- Kokoro stays on the CPU: it's fast enough there and hardly slows the LLM. Gufo can't run it, and a GPU runtime for it is untested.
- To put cloned voices back on the NPU, add `--npu` to the command and set `device = "npu"` and `npu_contexts = 2`.

### Choosing a voice for the Echo

Tried on 2026-12-30/31. The user preferred both LFM3-Audio and OmniVoice to Kokoro by ear, and chose LFM3's female voice.
Times are to the first audible sound for short and long sentences, with the LLM idle:

| | Starts after | Speed | LLM while it speaks (about 90 t/s alone) | GPU memory | Pitch range over five sentences |
|---|---|---|---|---|---|
| LFM3-Audio 2B, `en-gb` | 0.25-0.33 s, **0.15 s** through `voices` | 7x real time | 59 t/s | 2.6 GB | female 2 semitones, male 6 |
| Kokoro `bm_daniel` | 0.33-0.65 s, about 0.3 s with the clause split | 8-10x | 84-92 t/s | none | under 1 |
| OmniVoice, "british accent" | 0.84-1.16 s | 2.6-5.4x | 46 t/s | 2.1 GB | 2.5-3 |
| Qwen3-TTS cloning an OmniVoice recording | 0.10-0.53 s | 4x | 42-48 t/s | 7.4 GB | female 0.4, male 1.6 |

- **LFM3 starts each reply with 0.2-0.3 s of silence.** `voices` cuts it, but only before a reply: between sentences it serves as the pause.
- **LFM3 misreads times in digits:** 23 of 40 came out wrong ("4:26 PM" as "four six PM"), and none of 120 in words, going by Qwen3-ASR (2027-01-01). So `voices` spells times out.
- **LFM3's male voice drifts** between sentences. A fixed `seed` changes how much: 2 was the best of five (2.6 semitones). `voices` doesn't set one.
- **OmniVoice can't be sped up by splitting:** even "Sure," takes 0.7 s. To use a voice of its own making, record a sentence or two and clone it with `tts-clone`. Its weights are for non-commercial use only.
- **Voices from a description:** given the same four British descriptions, the user preferred VoxCPM2 to Qwen3-TTS VoiceDesign, and cloning them with `tts-clone` mostly kept the accent. VoxCPM2 sometimes adds words (its extension's README), so `halo voice create` checks each take. OmniVoice only takes fixed attributes, not free descriptions.
- **Dialect words strengthen the accent.** The user found a Yorkshire voice weak when its recording was in standard English, and better when it said "Ey up, love. There's nowt wrong...", with three different descriptions. Hence `--text`.
- **Accents have to be judged by ear.** Measuring vowels and asking an audio model both failed on voices with a known accent.

### GPU work queues: the GPU can stick at full clock

Each Gufo server holds some of the GPU's work queues. Past 8 in all, the GPU runs at 2,900 MHz even when idle. Measured 2026-12-31:

| Loaded | Idle |
|---|---|
| A Qwen4 35B, `asr`, `muse-glimmer` | 600 MHz, 11 W |
| A Qwen4 35B, `asr`, `tts-lfm3` | 600 MHz, 11.5 W |
| The first three and `tts-lfm3` (or `tts-clone`) | 2,900 MHz, 36 W |

- Gufo warns about it when a server starts: `halo logs <service>`, look for `queue_budget_exceeded`. Stopping any one server ends it within seconds.
- So stop Muse Glimmer when you're not using it (`halo down muse-glimmer`). `voices` runs only one of `tts-lfm3` and `tts-clone` at a time for the same reason.

### Kokoro: speaking the first clause early

Kokoro generates a whole piece of text before any of it can play, so its start time grows with the first sentence.
For the voices in `KOKORO_SPLIT_VOICES` (`models.toml`), `pcm` requests start a first sentence of 60 characters or more with
its first clause, if there's a comma or similar in a suitable place. Measured 2026-12-30:

- **Gain:** through halo-assistant's speech bridge, a reply starting with a 106-character sentence began after 0.32 s instead of 0.68 s. Short replies are unchanged.
- **Joins depend on the voice.** Over five sentences, the pitch just after the join, compared with the unsplit sentence, was 0-1.2 semitones higher for `bm_daniel`, 0.1-1.0 for `bf_emma` and 2.8-4.2 for `bm_george`, which would probably sound like a new sentence. Listen before adding a voice.
- **Later sentences stay whole**, even when each comes as its own request: the server estimates when the audio it has sent stops playing. A new reply that interrupts another may therefore start unsplit.
- **`wav` requests are never split:** they're only sent once complete.

## Context sizes

### Qwen4

The model's maximum is 1,048,576 tokens; `qwen4` uses 524,288. Measured on 2026-12-27 with Gufo v0.45.0,
one session, a conversation made of Python source, and speech-to-text and Kokoro stopped:

| Conversation | Full re-read | Generation | Lowest available memory |
|---|---|---|---|
| 134k | 38 s | 139 t/s | 74 GiB |
| 274k | 81 s | 134 t/s | 68 GiB |
| 403k | 123 s | 134 t/s | 62 GiB |
| 538k | 169 s | 134 t/s | 55 GiB |
| 776k | 255 s | 132 t/s | 48 GiB |
| 1,029k | 361 s | 126 t/s | 48 GiB |

- The 274k-538k re-read times are sums of stages; the others are single reads.
- It recalled every planted fact, and every combination of two, at all sizes. That was an easy test and says nothing about coding quality in long conversations.
- Cached turns start in 0.1-0.3 s. Losing the cache is the main cost of a long context: a restart does it, and requests that changed `reasoning_effort` re-read a large part or all of the conversation.
- `--cache-disk` avoids that for restarts; it's set for `qwen4-uncensored-gufo` in `models.local.toml` (64 GiB), not for `qwen4`. A 47k-token conversation took 16 s to read cold, and 0.6 s for a whole reply after a restart (2026-12-31).
- Gufo v0.45.0 holds at most 128 checkpoints in RAM, about two per request across all conversations, and this can't be configured ([PR #2698](https://github.com/gufo-org/gufo/pull/2698) would raise it). Qwen4 reached it with 15 of 34 GB used. The limit doesn't apply to the disk cache.
  - TODO: when updating Gufo, check whether PR #2698 (open and unreviewed on 2026-12-31) or something like it has been released. `snapshot_entries=` in the server's startup log shows the limit in use.
- OpenCode's own limit is in `opencode/opencode.jsonc`; keep it no higher than `--context`.

### Flash-Next

Removed on 2026-12-30: it showed no advantage over Qwen4 in the coding benchmarks, and took 113 GB of disk and about 86 GB of memory.
`gufo model install flash-next-q4` downloads it again; its service is in git history. The results are kept for comparison.

Its native maximum is 262,144 tokens. Gufo can go further with `--enable-yarn` (untested).
Measured the same way, with the server at 262,144:

| Conversation | Full re-read | Generation | Lowest available memory |
|---|---|---|---|
| 126k | 72 s | 72 t/s | 21.9 GiB |
| 256k | 154 s | 74 t/s | 21.3 GiB |

- It recalled every planted fact, with the same caveat as above.
- Memory is tight at either size: the server shrinks its cache as the conversation grows. Speech-to-text takes about another 7 GiB, plus Kokoro (not tested together with Flash-Next), so avoid other memory-hungry work alongside it.

### Muse Glimmer

`muse-glimmer` uses 262,144 tokens; the model's maximum is 1,048,576. Measured on 2026-12-30 with Gufo v0.45.0 on the
original model, one session, Python source, and Qwen4, speech-to-text and Kokoro loaded but idle. Each is a single cold read:

| Conversation | Full re-read | Generation | Lowest available memory |
|---|---|---|---|
| 67k | 2.0 min | 51 t/s | 38 GiB |
| 135k | 4.5 min | 42 t/s | 37 GiB |
| 261k | 11.0 min | 34 t/s | 34 GiB |

- That's about 8 times as long as Qwen4 takes at a similar size (81 s for 274k). Reading slows as the conversation grows: 569 t/s for the first 67k tokens, about 330 t/s between 135k and 261k.
- It recalled all five planted facts at each size, with the same caveat as above.
- `--cache-disk` (set in `models.local.toml` for `muse-glimmer` only) keeps conversations across restarts. A 43k-token one took 73 s to read cold, and 1.3 s for a whole reply after a restart (2026-12-31). Without it, stopping or switching Muse means a full re-read. The disk limit is set to 64 GiB with `--cache-disk-bytes` (default 8); that conversation used 0.3-0.7 GB.
- 524,288 is untested. It would take well over 20 minutes, as the second half reads more slowly than the first.

## Muse Glimmer 1.5

A dense 30B model that did the coding benchmark in about a third of Qwen4's time, with a similar pass rate. Full results are in
`strix-halo-llm` (`docs/benchmarks.md`). Measured 2026-12-30 with Gufo v0.45.0.

- **No conversion needed:** it needs Gufo's extension (`halo extension muse_glimmer`) and runs Meta's INT4 safetensors as released (17 GB with the drafter).
- **Thinking:** `low` for coding while you watch, `high` for unattended work (no failures in 31 runs, but about 2.7x slower). With no level given it uses its maximum, so set `--reasoning-effort low` on the server for clients that don't ask, or `#low` in OpenCode.
- **Voice is better on Qwen4:** about 0.6 s for a whole reply against 2 s, and Muse announces what it's about to do before most tool calls, so the Echo speaks twice.
- **It fits beside Qwen4:** with both, speech-to-text and Kokoro loaded, about 34 GiB was still available (Qwen4 at 524,288 tokens of context, Muse at 131,072 with two sessions). Reading a 261k-token conversation also left 34 GiB.
- **If it serves the Echo too, use `--sessions 2`.** With one session, a voice request waited up to 17 s for a coding reply to finish.
- **Set up here** in `models.local.toml` on port 8086, in its own group so that it runs beside Qwen4: `halo up muse-glimmer` to start coding, `halo down muse-glimmer` afterwards. One session, because Qwen4 answers the Echo. Its context is 262,144, half of Qwen4's, because it re-reads long conversations slowly: 11 minutes at that size (see [Context sizes](#muse-glimmer)).
- **Uncensored version:** `halo switch muse-uncensored`, also on 8086, so only one of the two runs at a time; `halo switch muse-glimmer` swaps back. It's `electroglyph/Muse-Glimmer-1.5-30B-INT4-uncensored`, which needs no conversion, uses the original's drafter and was as fast in the coding benchmark. The original is still the default: it's Meta's own release and has been tested at `high`.
- **It starts quickly:** 3 s with the files already in memory. Its author measured 7 s without.

## Adapting a GGUF for Gufo

Gufo only accepts certain tensor formats in each place, so it can refuse one quant of a model it supports, and
`halo add` then falls back to llama.cpp. Changing the few tensors it objects to can be enough. It has to
be a model family Gufo supports: "unsupported model architecture" can't be fixed this way.

First look for a quant that works as it is, which is less effort. For Qwen4, Unsloth-style `UD-Q4_K_XL` files are the best bet.

Example, done on 2026-12-28 with Gufo v0.45.0: `spellbreak/Qwen4-35B-A3B-uncensored-GGUF:Q4_K_M` was refused with
`tensor blk.0.ssm_beta_alpha.weight has unsupported format Q4_K`. Gufo's own Qwen4 has `Q8_0` there.

```
Q=~/.local/share/halo-models/llama.cpp/llama-b13712/llama-quantize

# 1. List every tensor with its current format. Without this, llama-quantize re-applies its own recipe to all of them.
$Q --dry-run --allow-requantize IN.gguf Q4_K_M 2>&1 |
  sed -nE 's/^\[ *[0-9]+\/ *[0-9]+\] ([^ ]+) .*type = +([A-Za-z0-9_]+),.*/\1 \2/p' |
  grep -v ' f32$' | sed 's/\./\\./g; s/^/^/; s/ /$=/' > types.txt

# 2. Change the format of the tensors Gufo refused.
sed -i '/ssm_beta_alpha/s/=.*/=q8_0/' types.txt

# 3. Check that only those change (lines with ->), then convert.
$Q --dry-run --allow-requantize --tensor-type-file types.txt IN.gguf Q4_K_M 2>&1 | grep '^\[.*->'
$Q --allow-requantize --tensor-type-file types.txt IN.gguf tmp.gguf Q4_K_M

# 4. This llama-quantize writes shapes as 2048 x 64 x 1 x 1, which Gufo reports as "missing token_embd.weight".
python3 scripts/gguf_fix_shapes.py tmp.gguf OUT.gguf

# 5. Try it with the GPU free (`halo down`). Gufo stops at the first problem, so repeat from step 2 if it names another tensor.
GUFO_MODELS_DIR=~/.local/share/halo-models/gufo/models gufo bench --model OUT.gguf --n-prompt 512 --n-gen 128
```

- **Quality:** go up in precision (`Q4_K` to `Q8_0`), not down. It restores nothing, but loses next to nothing. Here it was 30 small tensors, 2 MB in all.
- **Draft model:** a variant of a model Gufo has can use that model's drafter. Add `--speculative dflash2 --dflash-model <file>` to the benchmark, and keep it if it is faster.
- **Add it by hand:** `halo add` only takes Hugging Face repos. Copy a Gufo service into `models.local.toml` with `--model`, `--mmproj` and `--dflash-model` as paths.
- **Result:** 61 t/s on llama.cpp with its MTP drafter, 101 t/s on Gufo with Qwen4's DFlash2 drafter (same short essay prompt).

## Locked memory

The memlock hard limit is 8 MiB. Gufo recommends unlimited, which needs root. No stalls have been seen. If long sessions ever pause for seconds, raise it for the service only (`LimitMEMLOCK=infinity` needs a system-level drop-in or a raised hard limit), not user-wide.

## Qwen3-TTS accents

Qwen3-TTS's built-in English voices are American, and voices described in words came out American too.
For British speech use LFM3, Kokoro (`bm_*`, `bf_*`), a voice from `halo voice create`, or clone a British recording.
