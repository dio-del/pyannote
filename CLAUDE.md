# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Speaker diarization experiments using `pyannote-audio` 4.x on the AISHELL-4 test corpus (Chinese meeting recordings). Python 3.13, managed by `uv`.

## Commands

```bash
uv sync              # install/update dependencies (torch, pyannote-audio, torchcodec-ffmpeg)
uv add <package>     # add a dependency
uv run speaker.py    # run diarization on ./asr_example.wav
uv run evaluate.py [stem ...]  # DER/MISS/FA/CONFUSION on data/test (3.1 pipeline by default)
```

There is no test suite, linter, or CI configured. `data/test/` is a data corpus, not a pytest directory — do not look for runnable tests there.

## Architecture

- `speaker.py` — the only real entry point. It:
  1. Calls `torchcodec_ffmpeg.install()` **before** importing `torchaudio`/`pyannote.audio`. This order matters: torchaudio 2.x decodes audio through torchcodec, and this package provides the ffmpeg backend. FLAC/WAV loading fails without it.
  2. Loads the pipeline `pyannote/speaker-diarization-community-1` from Hugging Face (downloaded on first run).
  3. Loads `./asr_example.wav` relative to the CWD and runs the pipeline, then iterates `output.speaker_diarization`.
  4. Uses the pyannote 4.x output API (`output.speaker_diarization`). The 3.x form (`output.itertracks(yield_label=True)`) no longer applies.
- `evaluate.py` — offline evaluation over `data/test/`: runs a pipeline per file (default `pyannote/speaker-diarization-3.1`, `--pipeline` to override; accepts community-1's `DiarizeOutput` via `getattr(result, "speaker_diarization", result)`), scores against the paired RTTM with `pyannote.metrics.DiarizationErrorRate` (`collar=0`, overlap scored), and reports DER plus its components (missed detection / false alarm / confusion, in seconds and %). Same torchcodec-ffmpeg import ordering as `speaker.py`. Writes `der_results.csv`.
- `main.py` — untouched `uv init` scaffold, not used.
- `asr_example.wav` — short sample file for quick manual runs.

## Benchmark corpus (`data/test/`)

Paired files, matched by basename (`<name>.flac` / `<name>.TextGrid` / `<name>.rttm`):

- `wav/` — 20 FLAC recordings. Names encode `{S,M,L}_R###S##C##` (size class, session, speaker, channel).
- `TextGrid/` — Praat long-format annotations. One `IntervalTier` per speaker, tier name like `001-M` / `002-F` (ID-gender); interval text is the Chinese transcript, with pauses marked `<sil>`.
- `TextGrid/` — RTTM reference diarization, one `SPEAKER` line per speech segment, speaker ID in field 8 (matching the TextGrid tier name). These are the ground truth for comparing against pipeline output.

## Gotchas

- Scripts use CWD-relative paths (`./asr_example.wav`); run from the repo root.
- GPU is pinned in `pyproject.toml`: `torch==2.15.0+cu134` / `torchaudio==2.11.1+cu134` come from the SJTU PyTorch mirror (`[[tool.uv.index]]` + `[tool.uv.sources]`), while regular packages use the Tsinghua PyPI mirror. Plain `uv sync` keeps the CUDA build — no manual reinstall needed.
- The pipeline is speaker-independent by default; speaker count/labels are inferred per file and will not match corpus IDs (`001-M`). `evaluate.py` relies on `DiarizationErrorRate`'s per-file Hungarian mapping, so labels do not need to be pre-aligned.
