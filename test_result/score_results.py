"""Score saved diarization results stored under test_result/.

Reads test_result/<test-set>/rttm/*.rttm and timings.csv, compares against the
reference RTTMs of the selected test set (see benchmark_datasets.DATASETS), and
writes scores.csv.
"""

import argparse
import csv
import re
from pathlib import Path

from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate

from benchmark_datasets import DATASETS, REPO_ROOT

RESULT_ROOT = REPO_ROOT / "test_result"

DEFAULT_TEST_SET = "aishell4_test_benchmark_speaker_3.1"


def load_annotation(path):
    annotations = load_rttm(str(path))
    if len(annotations) != 1:
        raise ValueError(f"{path}: expected exactly one file id, got {list(annotations)}")
    return next(iter(annotations.values()))


def read_timings(path):
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-set", default=DEFAULT_TEST_SET, choices=sorted(DATASETS))
    parser.add_argument("--collar", type=float, default=0.0)
    parser.add_argument("--skip-overlap", action="store_true")
    args = parser.parse_args()

    dataset = DATASETS[args.test_set]
    reference_dir = dataset["ref_dir"]
    ref_stem_regex = dataset["ref_stem_regex"]
    result_dir = RESULT_ROOT / args.test_set
    rttm_dir = result_dir / "rttm"
    hypothesis_paths = sorted(rttm_dir.glob("*.rttm"))
    if not hypothesis_paths:
        raise SystemExit(f"no hypothesis RTTMs found in {rttm_dir}")

    timings = read_timings(result_dir / "timings.csv")
    metric = DiarizationErrorRate(collar=args.collar, skip_overlap=args.skip_overlap)

    rows = []
    total_audio = 0.0
    total_infer = 0.0

    for index, hypothesis_path in enumerate(hypothesis_paths, 1):
        stem = hypothesis_path.stem
        ref_stem = re.sub(ref_stem_regex, "", stem) if ref_stem_regex else stem
        reference_path = reference_dir / f"{ref_stem}.rttm"
        if not reference_path.exists():
            raise SystemExit(f"missing reference RTTM for {stem}: {reference_path}")

        reference = load_annotation(reference_path)
        hypothesis = load_annotation(hypothesis_path)

        c = metric(reference, hypothesis, detailed=True)
        total = c["total"]
        missed = c["missed detection"]
        false_alarm = c["false alarm"]
        confusion = c["confusion"]
        der = (false_alarm + missed + confusion) / total if total > 0 else float("nan")

        timing = timings.get(stem)
        audio_seconds = float(timing["audio_seconds"]) if timing else float("nan")
        infer_seconds = float(timing["infer_seconds"]) if timing else float("nan")
        rtf = infer_seconds / audio_seconds if audio_seconds > 0 else float("nan")
        if timing:
            total_audio += audio_seconds
            total_infer += infer_seconds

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
            "audio_seconds": audio_seconds,
            "infer_seconds": infer_seconds,
            "rtf": rtf,
        }
        rows.append(row)
        print(
            f"[{index}/{len(hypothesis_paths)}] {stem}  MISS={row['missed_percent']:.2f}%"
            f"  FA={row['false_alarm_percent']:.2f}%  CONF={row['confusion_percent']:.2f}%"
            f"  DER={row['der_percent']:.2f}%  infer={infer_seconds:.0f}s  RTF={rtf:.4f}",
            flush=True,
        )

    acc = metric[:]
    total = acc["total"]
    missed = acc["missed detection"]
    false_alarm = acc["false alarm"]
    confusion = acc["confusion"]
    der = (false_alarm + missed + confusion) / total if total > 0 else float("nan")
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
            "audio_seconds": total_audio,
            "infer_seconds": total_infer,
            "rtf": total_infer / total_audio if total_audio > 0 else float("nan"),
        }
    )

    header = f"{'file':<18}{'ref(s)':>9}{'MISS(%)':>9}{'FA(%)':>8}{'CONF(%)':>9}{'DER(%)':>8}{'infer(s)':>10}{'RTF':>8}"
    print()
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['file']:<18}{r['ref_speech_s']:>9.1f}{r['missed_percent']:>9.2f}"
            f"{r['false_alarm_percent']:>8.2f}{r['confusion_percent']:>9.2f}{r['der_percent']:>8.2f}"
            f"{r['infer_seconds']:>10.0f}{r['rtf']:>8.4f}"
        )

    scores_path = result_dir / "scores.csv"
    with open(scores_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\ntest set : {args.test_set}")
    print(f"scores   -> {scores_path}")


if __name__ == "__main__":
    main()
