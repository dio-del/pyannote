# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Speaker diarization experiments with `pyannote-audio` 4.x on two Chinese meeting corpora (AISHELL-4 and AliMeeting). Python 3.13, managed by `uv`. Heavy lifting runs on one CUDA GPU; `data/` holds ~18 GB of audio and references and is git-ignored.

## Commands

```bash
uv sync                                         # install dependencies (torch cu134, pyannote-audio, torchcodec-ffmpeg)

uv run 0-speaker_pipeline.py                    # smoke test on ./asr_example.wav (speaker-diarization-3.1)

# Benchmark: run inference, then score it
uv run test_result/run_inference.py --test-set aishell4_test_benchmark_speaker_3.1
uv run test_result/score_results.py  --test-set aishell4_test_benchmark_speaker_3.1

# Post-processing experiments (cheap — they operate on already-saved RTTMs)
uv run experiments/vad_filter.py       --test-set <set> --hyp-dir <rttm dir> --mode drop --min-support 0.3
uv run experiments/merge_clusters.py   --test-set <set> --hyp-dir <rttm dir> --threshold 0.8
uv run experiments/merge_absorb.py     --test-set <set> --hyp-dir <rttm dir> --threshold 0.6 --absorb-share 0.2
uv run experiments/boundary_refine.py  --test-set <set> --hyp-dir <rttm dir> --mode edge --margin-db 15
uv run experiments/fuse_systems.py     --test-set <set> --hyp-dir <dir A> --hyp-dir <dir B> --min-votes 1
uv run experiments/score_hypotheses.py --test-set <set> --hyp-dir <rttm dir>

# Regenerate reference RTTMs from Praat TextGrids
uv run test_result/textgrid_to_rttm.py --textgrid-dir data/AliMeeting/Test_Ali/Test_Ali_far/textgrid_dir
```

There is no test suite, linter, or CI configured. `data/` is a corpus, not a pytest directory — do not look for runnable tests there.

## Architecture

Root-level demo scripts, one per pyannote building block:

- `0-speaker_pipeline.py` — end-to-end smoke test: loads `pyannote/speaker-diarization-3.1`, runs it on `./asr_example.wav`, prints each turn. The path is CWD-relative, so run it from the repo root.
- `1-speaker3.1_segmentation-3.0.py` — loads `pyannote/segmentation-3.0`, feeds one 10 s chunk, and converts the powerset output to a multilabel encoding.
- `2-speaker3.1-embedding.py` — extracts a whole-file `wespeaker-voxceleb-resnet34-LM` embedding twice and prints their cosine distance.

`test_result/` — the benchmark harness:

- `benchmark_datasets.py` — single registry mapping a test-set name to its default pipeline, audio directory/suffix, reference-RTTM directory, and the regex used to strip extra audio-name suffixes before looking up references. Add new corpora here.
- `run_inference.py` — runs a pipeline over one test set and writes `test_result/<set>/rttm/<stem>.rttm` plus `timings.csv` (audio seconds, inference seconds, RTF). Timings from previous runs are preserved when only some stems are re-run.
- `score_results.py` — scores the saved hypotheses against the reference RTTMs with `DiarizationErrorRate` (`collar=0`, overlap scored) and writes `scores.csv`, including a `TOTAL` row.
- `textgrid_to_rttm.py` — converts Praat long-format TextGrids to reference RTTMs (one interval tier per speaker; markup-only intervals such as `<%>` are skipped).

`experiments/` — post-processing on saved hypothesis RTTMs, all scored with `score_hypotheses.py`:

- `common.py` — shared helpers (repo paths, RTTM IO, waveform loading, output-directory layout); it also puts `test_result/` on `sys.path` so `benchmark_datasets` is importable.
- `vad_filter.py` — trims or drops hypothesis turns that an independent VAD (`pyannote/voice-activity-detection`) does not support.
- `merge_clusters.py` — merges over-split speakers using per-speaker turn embeddings and a greedy centroid-cosine threshold.
- `merge_absorb.py` — same embedding/merge machinery, but a merge is only allowed when the smaller cluster holds at most `--absorb-share` of the file's speech, so two large, well-separated speakers are never collapsed (plain threshold merging destroys AliMeeting far).
- `boundary_refine.py` — re-aligns turn edges to a frame-level (10 ms) energy gate; `--mode edge` only shrinks a turn, `--mode trim` re-cuts it, `--mode snap` moves both edges. Uses a per-turn adaptive threshold (`min(noise + delta_db, median - margin_db)`) because a single global threshold trims away quiet speakers.
- `fuse_systems.py` — interval-level voting fusion of two or more hypothesis sets, after aligning each system's speaker labels to an anchor system with a Hungarian match on temporal overlap.
- `score_hypotheses.py` — DER scoring for any hypothesis directory (used to evaluate experiment outputs).
- `_env.py` — imports and installs `torchcodec_ffmpeg`. It must run before `torchaudio`/`pyannote.audio`, because torchaudio 2.x decodes audio through torchcodec and FLAC/WAV loading fails without the bundled ffmpeg backend. The root scripts call `torchcodec_ffmpeg.install()` inline instead.

Data and result layout:

- `data/` (git-ignored): `AISHELL-4/test/{wav,TextGrid}` (20 FLAC recordings, 15–20 min meetings) and `AliMeeting/Test_Ali/{Test_Ali_far,Test_Ali_near}/{audio_dir,textgrid_dir}`. Files are matched by stem; AliMeeting audio names carry an extra `_MS###` suffix which `ref_stem_regex` strips.
- `test_result/<test-set>/{rttm,timings.csv,scores.csv}` — raw pipeline output, per-file timings, per-file DER.
- `experiments/output/<method>/<test-set>/<variant>/{rttm,scores.csv}` — post-processing output and its score.

Baselines for `pyannote/speaker-diarization-3.1` (`collar=0`):

| test set | audio | DER | MISS | FA | CONF |
|---|---|---|---|---|---|
| AISHELL-4 test (20 files) | 763 min | 11.30% | 3.79% | 3.93% | 3.57% |
| AliMeeting far (20 files) | 647 min | 23.38% | 9.80% | 4.32% | 9.27% |

RTF is ≈0.03 on an RTX 4060 Laptop, i.e. one full test set takes ~20 min of GPU time.

## Gotchas

- `0-speaker_pipeline.py` loads `./asr_example.wav` relative to the CWD; the other scripts resolve `REPO_ROOT` from `__file__`, so run everything from the repo root anyway.
- pyannote 4.x returns `DiarizeOutput` for `community-1` but a plain `Annotation` for `3.1`; always use `getattr(result, "speaker_diarization", result)`.
- Pipeline speaker labels are speaker-independent and do not match corpus IDs (`001-M`). `DiarizationErrorRate` applies a per-file Hungarian mapping, so no pre-alignment is needed.
- GPU builds are pinned in `pyproject.toml`: `torch==2.15.0+cu134` / `torchaudio==2.11.1+cu134` come from the explicit SJTU mirror, everything else from the Tsinghua PyPI mirror. A plain `uv sync` keeps the CUDA build.
- Models download from Hugging Face on first use; gated repos (`speaker-diarization-3.1`, `segmentation-3.0`, `community-1`) need the terms accepted and a token available through `HF_TOKEN` or `huggingface-cli login`.
