"""Cheap E3 probe: uniform turn-edge shift / shrink on existing hypothesis RTTMs.

Pure RTTM arithmetic (no audio). Answers whether hypothesis turns are
*systematically* too long (shrink helps) or too short (extend helps), before
investing in an energy/VAD driven refiner.

Usage:
    python deepseek-harness/uniform_shift_sweep.py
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
    ("alimeeting_far_test_benchmark_speaker_community_1", "test_result/alimeeting_far_test_benchmark_speaker_community_1/rttm"),
]

# positive = shrink (turn gets shorter at both ends), negative = extend
SHIFTS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, -0.04, -0.08]


def apply_shift(hypothesis, delta):
    segments = []
    for segment, _, label in hypothesis.itertracks(yield_label=True):
        start = max(0.0, segment.start + delta)
        end = segment.end - delta
        if end - start >= 0.05:
            segments.append((start, end, label))
    return segments


def main():
    tmp_dir = Path(__file__).resolve().parent / "_tmp_shift"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for test_set, hyp_rel in CASES:
        spec = dataset_spec(test_set)
        hyp_dir = REPO / hyp_rel
        stems = hypothesis_stems(hyp_dir)
        annotations = {stem: load_annotation(hyp_dir / f"{stem}.rttm") for stem in stems}
        references = {stem: load_annotation(reference_path(stem, spec)) for stem in stems}

        print(f"\n=== {test_set} ===")
        for delta in SHIFTS:
            metric = DiarizationErrorRate(collar=0.0)
            for stem in stems:
                path = tmp_dir / f"{stem}_{delta}.rttm"
                write_segments_rttm(apply_shift(annotations[stem], delta), stem, path)
                metric(references[stem], load_annotation(path))
            counts = metric[:]
            total = counts["total"]
            der = 100 * (counts["missed detection"] + counts["false alarm"] + counts["confusion"]) / total
            rows.append((test_set, delta, round(der, 3),
                         round(100 * counts["missed detection"] / total, 3),
                         round(100 * counts["false alarm"] / total, 3),
                         round(100 * counts["confusion"] / total, 3)))
            print(f"  delta {delta:+.2f}s -> DER {der:6.2f}%  (MISS {100*counts['missed detection']/total:5.2f}"
                  f"  FA {100*counts['false alarm']/total:5.2f}  CONF {100*counts['confusion']/total:5.2f})")

    out = Path(__file__).resolve().parent / "uniform_shift_sweep.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test_set", "delta_s", "der", "miss", "fa", "conf"])
        w.writerows(rows)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
