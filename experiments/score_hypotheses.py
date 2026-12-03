"""Score hypothesis RTTMs from any directory against a benchmark test set.

Usage:
    uv run experiments/score_hypotheses.py \
        --test-set aishell4_test_benchmark_speaker_3.1 \
        --hyp-dir experiments/output/fuse/aishell4_test_benchmark_speaker_3.1/votes1/rttm
"""

import argparse
import csv
from pathlib import Path

from common import DATASETS, dataset_spec, load_annotation, reference_path

from pyannote.metrics.diarization import DiarizationErrorRate

FIELDS = [
    "file",
    "ref_speech_s",
    "missed_s",
    "missed_percent",
    "false_alarm_s",
    "false_alarm_percent",
    "confusion_s",
    "confusion_percent",
    "der_percent",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-set", required=True, choices=sorted(DATASETS))
    parser.add_argument("--hyp-dir", required=True, help="directory containing hypothesis *.rttm")
    parser.add_argument("--collar", type=float, default=0.0)
    parser.add_argument("--skip-overlap", action="store_true")
    parser.add_argument("--csv", default=None, help="output CSV (default: <hyp-dir>/../scores.csv)")
    args = parser.parse_args()

    spec = dataset_spec(args.test_set)
    hyp_dir = Path(args.hyp_dir)
    hyp_paths = sorted(hyp_dir.glob("*.rttm"))
    if not hyp_paths:
        raise SystemExit(f"no hypothesis RTTMs found in {hyp_dir}")

    metric = DiarizationErrorRate(collar=args.collar, skip_overlap=args.skip_overlap)
    rows = []

    for index, hyp_path in enumerate(hyp_paths, 1):
        stem = hyp_path.stem
        reference = load_annotation(reference_path(stem, spec))
        hypothesis = load_annotation(hyp_path)

        counts = metric(reference, hypothesis, detailed=True)
        total = counts["total"]
        missed = counts["missed detection"]
        false_alarm = counts["false alarm"]
        confusion = counts["confusion"]
        der = (missed + false_alarm + confusion) / total if total > 0 else float("nan")

        row = {
            "file": stem,
            "ref_speech_s": total,
            "missed_s": missed,
            "missed_percent": 100 * missed / total,
            "false_alarm_s": false_alarm,
            "false_alarm_percent": 100 * false_alarm / total,
            "confusion_s": confusion,
            "confusion_percent": 100 * confusion / total,
            "der_percent": 100 * der,
        }
        rows.append(row)
        print(
            f"[{index}/{len(hyp_paths)}] {stem:<20} MISS={row['missed_percent']:6.2f}%"
            f"  FA={row['false_alarm_percent']:6.2f}%  CONF={row['confusion_percent']:6.2f}%"
            f"  DER={row['der_percent']:6.2f}%",
            flush=True,
        )

    counts = metric[:]
    total = counts["total"]
    missed = counts["missed detection"]
    false_alarm = counts["false alarm"]
    confusion = counts["confusion"]
    der = (missed + false_alarm + confusion) / total if total > 0 else float("nan")
    rows.append(
        {
            "file": "TOTAL",
            "ref_speech_s": total,
            "missed_s": missed,
            "missed_percent": 100 * missed / total,
            "false_alarm_s": false_alarm,
            "false_alarm_percent": 100 * false_alarm / total,
            "confusion_s": confusion,
            "confusion_percent": 100 * confusion / total,
            "der_percent": 100 * der,
        }
    )

    print()
    print(f"MISS={rows[-1]['missed_percent']:.2f}%  FA={rows[-1]['false_alarm_percent']:.2f}%"
          f"  CONF={rows[-1]['confusion_percent']:.2f}%  DER={rows[-1]['der_percent']:.2f}%")

    csv_path = Path(args.csv) if args.csv else hyp_dir.parent / "scores.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"scores -> {csv_path}")


if __name__ == "__main__":
    main()
