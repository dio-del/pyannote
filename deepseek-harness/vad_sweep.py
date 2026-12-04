"""E3 with a real (non-energy) VAD: segmentation-3.0 based trim/drop sweep.

The gated `pyannote/voice-activity-detection` pipeline cannot be loaded without an
HF token, but its building block `pyannote/segmentation-3.0` is cached locally.
This script runs that segmentation model once per file, turns its max-over-classes
speech score into speech regions at several posterior thresholds (the same thing
`pipelines.VoiceActivityDetection` does, only with a tunable threshold), and then
applies the trim/drop post-processing of `experiments/vad_filter.py` (helpers are
imported from it, so the semantics are identical).

Speech regions are cached as .npz per file and threshold, so the sweep itself is
cheap.

Usage:
    python deepseek-harness/vad_sweep.py --test-set aishell4_test_benchmark_speaker_community_1
"""

import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))

import _env  # noqa: F401,E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pyannote.audio import Inference, Model  # noqa: E402
from pyannote.audio.utils.signal import Binarize  # noqa: E402
from pyannote.metrics.diarization import DiarizationErrorRate  # noqa: E402

from common import (  # noqa: E402
    audio_path,
    dataset_spec,
    hypothesis_stems,
    load_annotation,
    load_waveform,
    reference_path,
    write_segments_rttm,
)
from vad_filter import intersection, merge_intervals, overlap_duration  # noqa: E402

HYP_DIRS = {
    "aishell4_test_benchmark_speaker_community_1": "test_result/aishell4_test_benchmark_speaker_community_1/rttm",
    "aishell4_test_benchmark_speaker_3.1": "test_result/aishell4_test_benchmark_speaker_3.1/rttm",
    "alimeeting_far_test_benchmark_speaker_community_1": "test_result/alimeeting_far_test_benchmark_speaker_community_1/rttm",
    "alimeeting_far_test_benchmark_speaker_3.1": "test_result/alimeeting_far_test_benchmark_speaker_3.1/rttm",
}

THRESHOLDS = [0.3, 0.5, 0.7]

VARIANTS = [
    {"mode": "trim", "pad": 0.0, "min_piece": 0.05, "min_support": 0.0},
    {"mode": "trim", "pad": 0.03, "min_piece": 0.05, "min_support": 0.0},
    {"mode": "trim", "pad": 0.05, "min_piece": 0.05, "min_support": 0.0},
    {"mode": "trim", "pad": 0.1, "min_piece": 0.05, "min_support": 0.0},
    {"mode": "trim", "pad": 0.05, "min_piece": 0.3, "min_support": 0.0},
    {"mode": "drop", "pad": 0.05, "min_piece": 0.05, "min_support": 0.3},
    {"mode": "drop", "pad": 0.05, "min_piece": 0.05, "min_support": 0.5},
]


def pad_intervals(intervals, pad):
    return merge_intervals((max(0.0, a - pad), b + pad) for a, b in intervals)


def apply_variant(hypothesis, intervals, variant):
    intervals = pad_intervals(intervals, variant["pad"])
    segments = []
    for seg, _, label in hypothesis.itertracks(yield_label=True):
        if variant["mode"] == "drop":
            covered = overlap_duration(intervals, seg.start, seg.end)
            if covered / seg.duration >= variant["min_support"]:
                segments.append((seg.start, seg.end, label))
        else:
            pieces = intersection(intervals, seg.start, seg.end)
            pieces = [(lo, hi) for lo, hi in pieces if hi - lo >= variant["min_piece"]]
            segments.extend((lo, hi, label) for lo, hi in pieces)
    return segments


def build_cache(inference, spec, stems, cache_root, thresholds, step, batch_size):
    for index, stem in enumerate(stems, 1):
        missing = [t for t in thresholds if not (cache_root / f"t{t:g}" / f"{stem}.npz").exists()]
        if not missing:
            continue
        waveform, sample_rate = load_waveform(audio_path(stem, spec))
        scores = inference({"waveform": waveform, "sample_rate": sample_rate})
        del waveform
        line = f"[{index}/{len(stems)}] {stem:<20}"
        for t in missing:
            binarize = Binarize(onset=t, offset=t, min_duration_on=0.0, min_duration_off=0.0)
            speech = binarize(scores)
            regions = [(seg.start, seg.end) for seg, _ in speech.itertracks()]
            out = cache_root / f"t{t:g}"
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / f"{stem}.npz", intervals=np.asarray(regions, dtype=np.float32))
            line += f"  t{t:g}: {sum(b - a for a, b in regions)/60:5.1f} min speech"
        print(line, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-set", required=True)
    parser.add_argument("--hyp-dir", default=None)
    parser.add_argument("--step", type=float, default=2.5, help="sliding-window step (s)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    spec = dataset_spec(args.test_set)
    hyp_dir = REPO / (args.hyp_dir or HYP_DIRS[args.test_set])
    stems = hypothesis_stems(hyp_dir)
    if args.limit:
        stems = stems[: args.limit]

    cache_root = Path(__file__).resolve().parent / "_vad_cache" / args.test_set
    cache_root.mkdir(parents=True, exist_ok=True)

    model = Model.from_pretrained("pyannote/segmentation-3.0")
    inference = Inference(
        model,
        duration=10.0,
        step=args.step,
        batch_size=args.batch_size,
        pre_aggregation_hook=lambda scores: np.max(scores, axis=-1, keepdims=True),
    )
    inference.to(torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    print(f"VAD: segmentation-3.0 (max-over-classes score), step={args.step}, thresholds={THRESHOLDS}", flush=True)

    build_cache(inference, spec, stems, cache_root, THRESHOLDS, args.step, args.batch_size)

    tmp_dir = Path(__file__).resolve().parent / "_tmp_vad" / args.test_set
    tmp_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for threshold in THRESHOLDS:
        for variant in VARIANTS:
            metric = DiarizationErrorRate(collar=0.0)
            for stem in stems:
                intervals = np.load(cache_root / f"t{threshold:g}" / f"{stem}.npz")["intervals"]
                intervals = [(float(a), float(b)) for a, b in intervals]
                hypothesis = load_annotation(hyp_dir / f"{stem}.rttm")
                segments = apply_variant(hypothesis, intervals, variant)
                path = tmp_dir / f"{stem}.rttm"
                write_segments_rttm(segments, stem, path)
                metric(load_annotation(reference_path(stem, spec)), load_annotation(path))
            counts = metric[:]
            total = counts["total"]
            row = {
                "vad_threshold": threshold,
                "mode": variant["mode"],
                "pad": variant["pad"],
                "min_piece": variant["min_piece"],
                "min_support": variant["min_support"],
                "der": 100 * (counts["missed detection"] + counts["false alarm"] + counts["confusion"]) / total,
                "miss": 100 * counts["missed detection"] / total,
                "fa": 100 * counts["false alarm"] / total,
                "conf": 100 * counts["confusion"] / total,
            }
            rows.append(row)
            print(f"thr {threshold:<4} {row['mode']:<5} pad={row['pad']:<5} min_piece={row['min_piece']:<5}"
                  f" sup={row['min_support']:<4} -> DER {row['der']:6.2f}"
                  f"  (MISS {row['miss']:5.2f} FA {row['fa']:5.2f} CONF {row['conf']:5.2f})", flush=True)

    out = Path(__file__).resolve().parent / f"vad_sweep_{args.test_set}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {out}")

    rows.sort(key=lambda r: r["der"])
    print("\nbest variants:")
    for row in rows[:6]:
        print(f"  thr {row['vad_threshold']:<4} {row['mode']:<5} pad={row['pad']:<5}"
              f" min_piece={row['min_piece']:<5} sup={row['min_support']:<4} DER {row['der']:6.2f}")


if __name__ == "__main__":
    main()
