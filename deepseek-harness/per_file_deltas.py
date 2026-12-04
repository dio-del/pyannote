"""Per-file DER delta between a baseline and a merge variant (for the report)."""

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["file"]: float(r["der_percent"]) for r in csv.DictReader(f)}


def compare(label, base_path, variant_path):
    base = rows(base_path)
    variant = rows(variant_path)
    print(f"== {label} ==")
    for delta, stem in sorted((variant[k] - base[k], k) for k in base if k != "TOTAL"):
        if abs(delta) > 0.005:
            print(f"  {stem:<16} {base[stem]:6.2f} -> {variant[stem]:6.2f}  ({delta:+.2f})")
    print(f"  TOTAL            {base['TOTAL']:6.2f} -> {variant['TOTAL']:6.2f}  ({variant['TOTAL'] - base['TOTAL']:+.2f})\n")


def main():
    for test_set in ["aishell4_test_benchmark_speaker_3.1", "aishell4_test_benchmark_speaker_community_1"]:
        compare(
            f"{test_set} merge thr0.7",
            REPO / "test_result" / test_set / "scores.csv",
            REPO / "experiments" / "output" / "merge" / test_set / "thr0.7" / "scores.csv",
        )
    for test_set in ["alimeeting_far_test_benchmark_speaker_community_1"]:
        compare(
            f"{test_set} merge thr0.9",
            REPO / "test_result" / test_set / "scores.csv",
            REPO / "experiments" / "output" / "merge" / test_set / "thr0.9" / "scores.csv",
        )
    extra = REPO / "experiments" / "output" / "merge_absorb"
    for test_set in ["aishell4_test_benchmark_speaker_3.1", "alimeeting_far_test_benchmark_speaker_community_1"]:
        variant = extra / test_set / "thr0.6_abs0.2" / "scores.csv"
        if variant.exists():
            compare(
                f"{test_set} merge_absorb thr0.6 abs0.2",
                REPO / "test_result" / test_set / "scores.csv",
                variant,
            )


if __name__ == "__main__":
    sys.exit(main())
