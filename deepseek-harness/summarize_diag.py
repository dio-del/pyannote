"""Aggregate der_diagnosis.csv into report tables."""

import csv
from collections import defaultdict


def num(row, key):
    value = row.get(key, "")
    return float(value) if value not in ("", None) else 0.0


rows = list(csv.DictReader(open("der_diagnosis.csv", encoding="utf-8")))
files = [row for row in rows if not row["file"].startswith("TOTAL")]

by_set = defaultdict(list)
for row in files:
    by_set[row["test_set"]].append(row)

print("== per test set (weighted by reference speech) ==")
header = (
    f"{'test_set':<52}{'DER':>7}{'MISS':>7}{'FA':>7}{'CONF':>7}"
    f"{'noConf':>8}{'c25':>7}{'c50':>7}{'skipOvl':>8}{'ovl%':>6}{'spkHit%':>8}"
)
print(header)

for test_set in sorted(by_set):
    subset = by_set[test_set]
    speech = sum(num(r, "ref_speech_s") for r in subset)

    def w(key):
        return sum(num(r, key) * num(r, "ref_speech_s") for r in subset) / speech

    exact = sum(1 for r in subset if r["spk_diff"] == "0") / len(subset)
    print(
        f"{test_set:<52}{w('der_percent'):>7.2f}{w('miss_percent'):>7.2f}"
        f"{w('fa_percent'):>7.2f}{w('conf_percent'):>7.2f}{w('der_no_conf_percent'):>8.2f}"
        f"{w('der_collar25_percent'):>7.2f}{w('der_collar50_percent'):>7.2f}"
        f"{w('der_skip_overlap_percent'):>8.2f}{w('ref_overlap_percent'):>6.1f}"
        f"{100 * exact:>8.0f}"
    )

print()
print("== by speaker-count error (hyp - ref) ==")
print(f"{'test_set':<52}{'bucket':<10}{'files':>6}{'DER':>7}{'MISS':>7}{'FA':>7}{'CONF':>7}{'noConf':>8}")
for test_set in sorted(by_set):
    subset = by_set[test_set]
    buckets = {"under (h<r)": [], "exact (h=r)": [], "over (h>r)": []}
    for row in subset:
        diff = int(row["spk_diff"])
        key = "under (h<r)" if diff < 0 else ("over (h>r)" if diff > 0 else "exact (h=r)")
        buckets[key].append(row)

    for key, items in buckets.items():
        if not items:
            continue
        speech = sum(num(r, "ref_speech_s") for r in items)

        def w(k):
            return sum(num(r, k) * num(r, "ref_speech_s") for r in items) / speech

        print(
            f"{test_set:<52}{key:<10}{len(items):>6}{w('der_percent'):>7.2f}"
            f"{w('miss_percent'):>7.2f}{w('fa_percent'):>7.2f}{w('conf_percent'):>7.2f}"
            f"{w('der_no_conf_percent'):>8.2f}"
        )

print()
print("== worst 10 files by DER ==")
print(f"{'test_set':<40}{'file':<20}{'spk':>8}{'DER':>7}{'MISS':>7}{'FA':>7}{'CONF':>7}{'noConf':>8}{'ovl%':>6}")
for row in sorted(files, key=lambda r: -num(r, "der_percent"))[:10]:
    print(
        f"{row['test_set'][:38]:<40}{row['file']:<20}"
        f"{row['ref_spk'] + '->' + row['hyp_spk']:>8}"
        f"{num(row, 'der_percent'):>7.2f}{num(row, 'miss_percent'):>7.2f}"
        f"{num(row, 'fa_percent'):>7.2f}{num(row, 'conf_percent'):>7.2f}"
        f"{num(row, 'der_no_conf_percent'):>8.2f}{num(row, 'ref_overlap_percent'):>6.1f}"
    )

print()
print("== purity (mean over files) ==")
print(f"{'test_set':<52}{'refPur':>8}{'hypPur':>8}{'refImpure':>10}{'hypImpure':>10}")
for test_set in sorted(by_set):
    subset = by_set[test_set]
    print(
        f"{test_set:<52}"
        f"{sum(num(r, 'ref_purity_mean') for r in subset) / len(subset):>8.1f}"
        f"{sum(num(r, 'hyp_purity_mean') for r in subset) / len(subset):>8.1f}"
        f"{sum(num(r, 'ref_spk_impure') for r in subset):>10.0f}"
        f"{sum(num(r, 'hyp_spk_impure') for r in subset):>10.0f}"
    )
