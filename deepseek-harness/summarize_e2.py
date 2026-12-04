"""Consolidate E2 (merge threshold sweep) results into one markdown table.

Reads experiments/output/merge/<test_set>/thr<t>/scores.csv plus the baselines in
test_result/<test_set>/scores.csv, and counts hypothesis speaker numbers per file
so the clustering effect is visible next to the DER.

Usage:
    python deepseek-harness/summarize_e2.py
"""

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))

from common import dataset_spec, hypothesis_stems, load_annotation, reference_path  # noqa: E402

SETS = {
    "aishell4_test_benchmark_speaker_community_1": "AISHELL-4 / community-1",
    "aishell4_test_benchmark_speaker_3.1": "AISHELL-4 / 3.1",
    "alimeeting_far_test_benchmark_speaker_community_1": "AliMeeting far / community-1",
    "alimeeting_far_test_benchmark_speaker_3.1": "AliMeeting far / 3.1",
}
THRESHOLDS = ["0.7", "0.8", "0.9"]


def total_row(path):
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["file"] == "TOTAL":
                return row
    return None


def speaker_counts(hyp_dir, spec):
    exact = 0
    over = 0
    under = 0
    stems = hypothesis_stems(hyp_dir)
    for stem in stems:
        hyp = len(load_annotation(hyp_dir / f"{stem}.rttm").labels())
        ref = len(load_annotation(reference_path(stem, spec)).labels())
        if hyp == ref:
            exact += 1
        elif hyp > ref:
            over += 1
        else:
            under += 1
    return exact, over, under, len(stems)


def main():
    print("| hyp source | variant | DER | MISS | FA | CONF | speakers exact/over/under |")
    print("|---|---|---|---|---|---|---|")
    rows = []
    for test_set, label in SETS.items():
        spec = dataset_spec(test_set)
        base_dir = REPO / "test_result" / test_set
        base_csv = base_dir / "scores.csv"
        if base_csv.exists():
            row = total_row(base_csv)
            if row is not None:
                exact, over, under, n = speaker_counts(base_dir / "rttm", spec)
                print(f"| {label} | baseline | {float(row['der_percent']):.2f} | {float(row['missed_percent']):.2f}"
                      f" | {float(row['false_alarm_percent']):.2f} | {float(row['confusion_percent']):.2f}"
                      f" | {exact}/{over}/{under} of {n} |")
                rows.append((label, "baseline", row["der_percent"]))
        for thr in THRESHOLDS:
            out_dir = REPO / "experiments" / "output" / "merge" / test_set / f"thr{thr}"
            csv_path = out_dir / "scores.csv"
            if not csv_path.exists():
                continue
            row = total_row(csv_path)
            if row is None:
                continue
            exact, over, under, n = speaker_counts(out_dir / "rttm", spec)
            print(f"| {label} | merge thr {thr} | {float(row['der_percent']):.2f}"
                  f" | {float(row['missed_percent']):.2f} | {float(row['false_alarm_percent']):.2f}"
                  f" | {float(row['confusion_percent']):.2f} | {exact}/{over}/{under} of {n} |")
            rows.append((label, thr, row["der_percent"]))
    print()
    print("(speakers = files where hypothesis speaker count == / > / < reference)")


if __name__ == "__main__":
    main()
