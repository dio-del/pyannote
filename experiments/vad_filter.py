"""Filter hypothesis RTTMs with an independent voice activity detector.

Two modes:
- drop: keep a turn only if enough of it overlaps VAD speech (default)
- trim: replace each turn by its intersection with VAD speech

Usage:
    uv run experiments/vad_filter.py \
        --test-set aishell4_test_benchmark_speaker_3.1 \
        --hyp-dir test_result/aishell4_test_benchmark_speaker_3.1/rttm \
        --mode drop --min-support 0.3 --pad 0.1
"""

import argparse
from pathlib import Path

import _env  # noqa: F401  (must run before torchaudio/pyannote imports)
import torch
from pyannote.audio import Pipeline

from common import (
    audio_path,
    dataset_spec,
    hypothesis_stems,
    load_annotation,
    load_waveform,
    output_dir,
    resolve_device,
    write_segments_rttm,
)


def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def overlap_duration(intervals, start, end):
    total = 0.0
    for a, b in intervals:
        lo = max(a, start)
        hi = min(b, end)
        if hi > lo:
            total += hi - lo
    return total


def intersection(intervals, start, end):
    pieces = []
    for a, b in intervals:
        lo = max(a, start)
        hi = min(b, end)
        if hi > lo:
            pieces.append((lo, hi))
    return pieces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-set", required=True)
    parser.add_argument("--hyp-dir", required=True, help="directory containing hypothesis *.rttm")
    parser.add_argument("--output-dir", default=None, help="output RTTM directory")
    parser.add_argument("--mode", choices=["drop", "trim"], default="drop")
    parser.add_argument("--min-support", type=float, default=0.3, help="drop mode: minimum VAD-covered fraction")
    parser.add_argument("--min-piece", type=float, default=0.05, help="trim mode: minimum output segment duration")
    parser.add_argument("--pad", type=float, default=0.1, help="pad VAD regions by this many seconds")
    parser.add_argument("--vad-model", default="pyannote/voice-activity-detection")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("stems", nargs="*", help="file stems (default: all hypothesis RTTMs)")
    args = parser.parse_args()

    spec = dataset_spec(args.test_set)
    hyp_dir = Path(args.hyp_dir)
    stems = args.stems or hypothesis_stems(hyp_dir)
    if not stems:
        raise SystemExit(f"no hypothesis RTTMs found in {hyp_dir}")

    out_dir = Path(args.output_dir) if args.output_dir else output_dir(
        "vad", args.test_set, f"{args.mode}_support{args.min_support:g}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    print(f"VAD model : {args.vad_model}")
    print(f"device    : {device}")
    print(f"mode      : {args.mode}")
    print(f"output    : {out_dir}", flush=True)

    pipeline = Pipeline.from_pretrained(args.vad_model)
    if pipeline is None:
        raise SystemExit(f"could not load VAD pipeline {args.vad_model} (check HF token/access)")
    pipeline.to(torch.device(device))

    for index, stem in enumerate(stems, 1):
        waveform, sample_rate = load_waveform(audio_path(stem, spec))
        vad = pipeline({"waveform": waveform, "sample_rate": sample_rate})
        intervals = merge_intervals(
            (max(0.0, seg.start - args.pad), seg.end + args.pad) for seg, _ in vad.itertracks()
        )

        hypothesis = load_annotation(hyp_dir / f"{stem}.rttm")
        segments = []
        kept_turns = 0
        for seg, _, label in hypothesis.itertracks(yield_label=True):
            if args.mode == "drop":
                covered = overlap_duration(intervals, seg.start, seg.end)
                if covered / seg.duration >= args.min_support:
                    segments.append((seg.start, seg.end, label))
                    kept_turns += 1
            else:
                pieces = intersection(intervals, seg.start, seg.end)
                pieces = [(lo, hi) for lo, hi in pieces if hi - lo >= args.min_piece]
                if pieces:
                    kept_turns += 1
                segments.extend((lo, hi, label) for lo, hi in pieces)

        write_segments_rttm(segments, stem, out_dir / f"{stem}.rttm")
        print(
            f"[{index}/{len(stems)}] {stem:<20} turns {len(list(hypothesis.itertracks()))} -> {kept_turns}",
            flush=True,
        )

    print(f"\nfiltered RTTMs -> {out_dir}")


if __name__ == "__main__":
    main()
