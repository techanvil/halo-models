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

## Locked memory

The memlock hard limit is 8 MiB. Gufo recommends unlimited, which needs root. No stalls have been seen. If long sessions ever pause for seconds, raise it for the service only (`LimitMEMLOCK=infinity` needs a system-level drop-in or a raised hard limit), not user-wide.

## Qwen3-TTS accents

Qwen3-TTS's built-in English voices are American, and voices described in words came out American too.
For British speech use Kokoro (`bm_*`, `bf_*`), or clone a British reference recording.
