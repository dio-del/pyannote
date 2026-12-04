"""Diagnose where DER comes from for each saved hypothesis set.

Outputs one row per file plus per-set aggregates:
- speaker counts (ref vs hyp) and their difference
- DER components
- DER without speaker confusions (i.e. MISS+FA only = clustering-free ceiling)
- DER with forgiveness collars (0.25 s / 0.5 s) -> boundary error sensitivity
- DER skipping overlapping reference speech -> overlap contribution
- reference overlap fraction
- speaker purity (ref and hyp side) from an overlap matrix + Hungarian match
"""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate
from scipy.optimize import linear_sum_assignment


def load_annotation(path):
    annotations = load_rttm(str(path))
    if len(annotations) != 1:
        raise ValueError(f"{path}: expected one file id, got {list(annotations)}")
    return next(iter(annotations.values()))


def overlap_seconds(annotation):
    return sum(segment.duration for segment in annotation.get_overlap())


def support_seconds(annotation):
    return sum(segment.duration for segment in annotation.get_timeline())


def overlap_matrix(ref, hyp):
    """Intersection duration for every (ref label, hyp label) pair."""
    matrix = defaultdict(float)
    ref_total = defaultdict(float)
    hyp_total = defaultdict(float)
    for seg, _, label in ref.itertracks(yield_label=True):
        ref_total[label] += seg.duration
        for hseg, _, hlabel in hyp.itertracks(yield_label=True):
            lo = max(seg.start, hseg.start)
            hi = min(seg.end, hseg.end)
            if hi > lo:
                matrix[(label, hlabel)] += hi - lo
    for seg, _, label in hyp.itertracks(yield_label=True):
        hyp_total[label] += seg.duration
    return matrix, ref_total, hyp_total


def purities(matrix, ref_total, hyp_total):
    ref_labels = sorted(ref_total)
    hyp_labels = sorted(hyp_total)
    if not ref_labels or not hyp_labels:
        return {}, {}, 0.0, 0.0

    scores = np.zeros((len(ref_labels), len(hyp_labels)))
    for i, r in enumerate(ref_labels):
        for j, h in enumerate(hyp_labels):
            scores[i, j] = matrix.get((r, h), 0.0)

    rows, cols = linear_sum_assignment(-scores)
    best_ref = defaultdict(float)
    best_hyp = defaultdict(float)
    for i, j in zip(rows, cols):
        best_ref[ref_labels[i]] = scores[i, j]
        best_hyp[hyp_labels[j]] = scores[i, j]

    ref_purity = {r: (best_ref[r] / ref_total[r] if ref_total[r] else 0.0) for r in ref_labels}
    hyp_purity = {h: (best_hyp[h] / hyp_total[h] if hyp_total[h] else 0.0) for h in hyp_labels}
    return ref_purity, hyp_purity, min(ref_purity.values()), min(hyp_purity.values())

def der_components(metric, ref, hyp):
    counts = metric(ref, hyp, detailed=True)
    total = counts["total"]
    missed = counts["missed detection"]
    false_alarm = counts["false alarm"]
    confusion = counts["confusion"]
    der = (missed + false_alarm + confusion) / total if total > 0 else float("nan")
    return total, missed, false_alarm, confusion, der


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("--out", type=Path, default=Path("der_diagnosis.csv"))
    args = parser.parse_args()

    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / "test_result"))
    from benchmark_datasets import DATASETS  # noqa: E402

    result_root = repo / "test_result"
    test_sets = sorted(p.name for p in result_root.iterdir() if (p / "rttm").is_dir())

    rows = []
    for test_set in test_sets:
        spec = DATASETS[test_set]
        rttm_dir = result_root / test_set / "rttm"
        ref_dir = spec["ref_dir"]
        regex = spec["ref_stem_regex"]

        metric = DiarizationErrorRate(collar=0.0)
        metric_ns = DiarizationErrorRate(collar=0.0)
        metric_c25 = DiarizationErrorRate(collar=0.25)
        metric_c50 = DiarizationErrorRate(collar=0.5)
        metric_skip = DiarizationErrorRate(collar=0.0, skip_overlap=True)

        for hyp_path in sorted(rttm_dir.glob("*.rttm")):
            stem = hyp_path.stem
            ref_stem = re.sub(regex, "", stem) if regex else stem
            ref_path = ref_dir / f"{ref_stem}.rttm"
            if not ref_path.exists():
                raise SystemExit(f"missing reference for {stem}: {ref_path}")

            ref = load_annotation(ref_path)
            hyp = load_annotation(hyp_path)

            total, missed, false_alarm, confusion, der = der_components(metric, ref, hyp)
            total_ns, m_ns, fa_ns, conf_ns, der_ns = der_components(
                metric_ns,
                _single_label(ref),
                _single_label(hyp),
            )
            _, _, _, _, der_c25 = der_components(metric_c25, ref, hyp)
            _, _, _, _, der_c50 = der_components(metric_c50, ref, hyp)
            _, _, _, _, der_skip = der_components(metric_skip, ref, hyp)

            matrix, ref_total, hyp_total = overlap_matrix(ref, hyp)
            ref_purity, hyp_purity, min_ref_purity, min_hyp_purity = purities(
                matrix, ref_total, hyp_total
            )
            ref_low = sum(1 for value in ref_purity.values() if value < 0.5)
            hyp_low = sum(1 for value in hyp_purity.values() if value < 0.5)
            ref_mean = float(np.mean(list(ref_purity.values()))) if ref_purity else 0.0
            hyp_mean = float(np.mean(list(hyp_purity.values()))) if hyp_purity else 0.0

            rows.append(
                {
                    "test_set": test_set,
                    "file": stem,
                    "ref_spk": len(ref.labels()),
                    "hyp_spk": len(hyp.labels()),
                    "spk_diff": len(hyp.labels()) - len(ref.labels()),
                    "ref_speech_s": total,
                    "der_percent": 100 * der,
                    "miss_percent": 100 * missed / total,
                    "fa_percent": 100 * false_alarm / total,
                    "conf_percent": 100 * confusion / total,
                    "der_no_conf_percent": 100 * (missed + false_alarm) / total,
                    "der_collar25_percent": 100 * der_c25,
                    "der_collar50_percent": 100 * der_c50,
                    "der_skip_overlap_percent": 100 * der_skip,
                    "ref_overlap_percent": 100 * overlap_seconds(ref) / support_seconds(ref),
                    "hyp_overlap_percent": 100 * overlap_seconds(hyp) / support_seconds(hyp),
                    "min_ref_purity": 100 * min_ref_purity,
                    "min_hyp_purity": 100 * min_hyp_purity,
                    "ref_purity_mean": 100 * ref_mean,
                    "hyp_purity_mean": 100 * hyp_mean,
                    "ref_spk_impure": ref_low,
                    "hyp_spk_impure": hyp_low,
                }
            )

        for name, m, ns in [
            ("der_percent", metric, None),
            ("der_no_conf_percent", metric_ns, True),
            ("der_collar25_percent", metric_c25, None),
            ("der_collar50_percent", metric_c50, None),
            ("der_skip_overlap_percent", metric_skip, None),
        ]:
            counts = m[:]
            total = counts["total"]
            if ns:
                value = 100 * (counts["missed detection"] + counts["false alarm"]) / total
            else:
                value = 100 * (
                    counts["missed detection"] + counts["false alarm"] + counts["confusion"]
                ) / total
            rows.append(
                {
                    "test_set": test_set,
                    "file": f"TOTAL[{name}]",
                    "ref_spk": "",
                    "hyp_spk": "",
                    "spk_diff": "",
                    "ref_speech_s": total,
                    "der_percent": value,
                    "miss_percent": 100 * counts["missed detection"] / total,
                    "fa_percent": 100 * counts["false alarm"] / total,
                    "conf_percent": 100 * counts["confusion"] / total,
                    "der_no_conf_percent": "",
                    "der_collar25_percent": "",
                    "der_collar50_percent": "",
                    "der_skip_overlap_percent": "",
                    "ref_overlap_percent": "",
                    "hyp_overlap_percent": "",
                    "min_ref_purity": "",
                    "min_hyp_purity": "",
                    "ref_purity_mean": "",
                    "hyp_purity_mean": "",
                    "ref_spk_impure": "",
                    "hyp_spk_impure": "",
                }
            )

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {args.out} ({len(rows)} rows)")

    for row in rows:
        if not row["file"].startswith("TOTAL"):
            print(
                f"{row['test_set'][:34]:<34} {row['file']:<18} "
                f"spk {row['ref_spk']:>2}->{row['hyp_spk']:>2} "
                f"DER {row['der_percent']:6.2f} "
                f"M {row['miss_percent']:5.2f} FA {row['fa_percent']:5.2f} "
                f"C {row['conf_percent']:5.2f} "
                f"noConf {row['der_no_conf_percent']:6.2f} "
                f"c25 {row['der_collar25_percent']:6.2f} "
                f"ovl {row['ref_overlap_percent']:5.1f} "
                f"purR {row['min_ref_purity']:5.1f} purH {row['min_hyp_purity']:5.1f}"
            )


def _single_label(annotation):
    return annotation.rename_labels({label: "S" for label in annotation.labels()})


if __name__ == "__main__":
    main()
