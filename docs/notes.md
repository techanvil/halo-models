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
- **Policy here:** keep heavy GPU and NPU work from overlapping. halo-models can't see requests, so this is the app's job. A voice pipeline should run speech-to-text (NPU), then the LLM (GPU), then speech. Kokoro on the CPU can speak while the GPU works; cloned voices (NPU) shouldn't.
- No hardware errors have been seen on this machine so far (fabric clock on `auto`).

## NPU

- **It needs the IOMMU on** (the kernel default). With `amd_iommu=off` it fails with `err=-19`. Leaving the IOMMU on cost the LLM no measurable speed.
- **It fits three hardware contexts;** a fourth fails with `CREATE_HWCTX err=-22`. Speed:
  - Speech-to-text: 0.55–0.9 s per 2–4 s command.
  - Cloned voice: about 1.6x real time.
  - Having models loaded costs nothing; two requests at once share the NPU and each slows down.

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
- OpenCode's own limit is in `opencode/opencode.jsonc`; keep it no higher than `--context`.

### Flash-Next

`flash-next` uses its native maximum, 262,144 tokens. Gufo can go further with `--enable-yarn` (untested).
Measured the same way, with the server at 262,144:

| Conversation | Full re-read | Generation | Lowest available memory |
|---|---|---|---|
| 126k | 72 s | 72 t/s | 21.9 GiB |
| 256k | 154 s | 74 t/s | 21.3 GiB |

- It recalled every planted fact, with the same caveat as above.
- Memory is tight at either size: the server shrinks its cache as the conversation grows. Speech-to-text and Kokoro take roughly another 4 GiB (estimated, not tested together), so avoid other memory-hungry work alongside it.

## Locked memory

The memlock hard limit is 8 MiB. Gufo recommends unlimited, which needs root. No stalls have been seen. If long sessions ever pause for seconds, raise it for the service only (`LimitMEMLOCK=infinity` needs a system-level drop-in or a raised hard limit), not user-wide.

## Qwen3-TTS accents

Qwen3-TTS's built-in English voices are American, and voices described in words came out American too.
For British speech use Kokoro (`bm_*`, `bf_*`), or clone a British reference recording.
