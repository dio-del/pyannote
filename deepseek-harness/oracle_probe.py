"""Oracle upper bounds for E3 (boundary refinement).

Pure RTTM arithmetic, no audio / no GPU. Answers the question we need before
building a real VAD/energy refiner: if hypothesis turns were cut at the *true*
speech boundaries (reference speech support), how much DER would a VAD-trim
style post-processing gain? That number is the hard ceiling for E3.

Hypothesis turns are intersected with the reference speech support (union of all
reference turns, i.e. a perfect oracle VAD) and written to a temporary RTTM, so
the arithmetic goes through exactly the same reader/writer the real experiments
use.

Usage:
    python deepseek-harness/oracle_probe.py
"""

import csv
import sys

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))

from common import dataset_spec, hypothesis_stems, load_annotation, reference_path, write_segments_rttm  # noqa: E402
from pyannote.metrics.diarization import DiarizationErrorRate  # noqa: E402

CASES = [
    ("aishell4_test_benchmark_speaker_community_1", "test_result/aishell4_test_benchmark_speaker_community_1/rttm"),
    ("aishell4_test_benchmark_speaker_3.1", "test_result/aishell4_test_benchmark_speaker_3.1/rttm"),
    ("alimeeting_far_test_benchmark_speaker_community_1", "test_result/alimeeting_far_test_benchmark_speaker_community_1/rttm"),
    ("alimeeting_far_test_benchmark_speaker_3.1", "test_result/alimeeting_far_test_benchmark_speaker_3.1/rttm"),
]


def crop_to_support(hypothesis, support, min_piece=0.05):
    segments = []
    for segment, _, label in hypothesis.itertracks(yield_label=True):
        for piece in support.crop(segment):
            if piece.duration >= min_piece:
                segments.append((piece.start, piece.end, label))
    return segments


def snap_to_support(hypothesis, support, max_shift=0.3):
    """Move each turn edge to the nearest reference speech-support edge (oracle snap)."""
    bounds = []
    for region in support:
        bounds.extend((region.start, region.end))
    bounds.sort()
    segments = []
    for segment, _, label in hypothesis.itertracks(yield_label=True):
        start, end = segment.start, segment.end
        near_start = [b for b in bounds if start - max_shift <= b <= start + max_shift]
        near_end = [b for b in bounds if end - max_shift <= b <= end + max_shift]
        if near_start:
            start = min(near_start, key=lambda b: abs(b - segment.start))
        if near_end:
            end = min(near_end, key=lambda b: abs(b - segment.end))
        if end - start >= 0.05:
            segments.append((start, end, label))
    return segments


def support_ratio(hypothesis, support):
    """Fraction of each hypothesis turn that falls inside the reference speech support."""
    ratios = []
    for segment, _, label in hypothesis.itertracks(yield_label=True):
        covered = sum(p.duration for p in support.crop(segment))
        ratios.append((segment, label, covered / segment.duration if segment.duration > 0 else 0.0))
    return ratios


def drop_spurious(hypothesis, support, drop_ratio=0.5):
    """Drop turns that are mostly outside the reference speech support (spurious turns)."""
    return [(seg.start, seg.end, label)
            for seg, label, ratio in support_ratio(hypothesis, support) if ratio >= drop_ratio]


def trim_good_only(hypothesis, support, drop_ratio=0.5):
    """Trim the well-supported turns to the support, leave the dubious ones untouched."""
    segments = []
    for seg, label, ratio in support_ratio(hypothesis, support):
        if ratio >= drop_ratio:
            for piece in support.crop(seg):
                if piece.duration >= 0.05:
                    segments.append((piece.start, piece.end, label))
        else:
            segments.append((seg.start, seg.end, label))
    return segments


def detailed(metric, reference, hypothesis):
    counts = metric(reference, hypothesis, detailed=True)
    total = counts["total"]
    der = (counts["missed detection"] + counts["false alarm"] + counts["confusion"]) / total
    return 100 * der


def main():
    rows = []
    tmp_dir = Path(__file__).resolve().parent / "_tmp_oracle"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    if True:
        for test_set, hyp_rel in CASES:
            spec = dataset_spec(test_set)
            hyp_dir = REPO / hyp_rel
            stems = hypothesis_stems(hyp_dir)
            base = DiarizationErrorRate(collar=0.0)
            oracle_trim = DiarizationErrorRate(collar=0.0)
            oracle_snap = DiarizationErrorRate(collar=0.0)
            oracle_drop = DiarizationErrorRate(collar=0.0)
            oracle_trim_good = DiarizationErrorRate(collar=0.0)
            per_file = []
            for stem in stems:
                reference = load_annotation(reference_path(stem, spec))
                hypothesis = load_annotation(hyp_dir / f"{stem}.rttm")
                support = reference.get_timeline().support()

                paths = {}
                for name, segments in {
                    "trim": crop_to_support(hypothesis, support),
                    "snap": snap_to_support(hypothesis, support),
                    "drop": drop_spurious(hypothesis, support),
                    "trim_good": trim_good_only(hypothesis, support),
                }.items():
                    path = tmp_dir / f"{stem}_{name}.rttm"
                    write_segments_rttm(segments, stem, path)
                    paths[name] = path

                b = detailed(base, reference, hypothesis)
                t = detailed(oracle_trim, reference, load_annotation(paths["trim"]))
                s = detailed(oracle_snap, reference, load_annotation(paths["snap"]))
                d = detailed(oracle_drop, reference, load_annotation(paths["drop"]))
                g = detailed(oracle_trim_good, reference, load_annotation(paths["trim_good"]))
                per_file.append((stem, b, t, s, d, g))

            def total(metric):
                counts = metric[:]
                tt = counts["total"]
                return 100 * (counts["missed detection"] + counts["false alarm"] + counts["confusion"]) / tt

            baseline = total(base)
            trim_der, snap_der = total(oracle_trim), total(oracle_snap)
            drop_der, good_der = total(oracle_drop), total(oracle_trim_good)
            rows.append((test_set, round(baseline, 2), round(trim_der, 2), round(snap_der, 2),
                         round(drop_der, 2), round(good_der, 2)))
            print(f"\n=== {test_set} ===")
            print(f"baseline {baseline:.2f}% | trim {trim_der:.2f} ({trim_der - baseline:+.2f})"
                  f" | snap {snap_der:.2f} ({snap_der - baseline:+.2f})"
                  f" | drop-only {drop_der:.2f} ({drop_der - baseline:+.2f})"
                  f" | trim-good-only {good_der:.2f} ({good_der - baseline:+.2f})")
            for stem, b, t, s, d, g in sorted(per_file, key=lambda r: r[2] - r[1])[:5]:
                print(f"  {stem:<20} base {b:6.2f}  trim {t:6.2f}  drop {d:6.2f}  trim_good {g:6.2f}")

    out = Path(__file__).resolve().parent / "oracle_probe.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test_set", "baseline_der", "oracle_trim_der", "oracle_snap_der",
                    "oracle_drop_der", "oracle_trim_good_der"])
        w.writerows(rows)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
