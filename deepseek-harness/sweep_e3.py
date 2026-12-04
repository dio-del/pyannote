"""E3 sweep driver: one audio decode pass, many boundary-refinement variants.

Reuses the exact refinement code and RTTM writer from experiments/boundary_refine.py,
so a variant that wins here can be reproduced verbatim with:

    uv run experiments/boundary_refine.py --test-set <set> --hyp-dir <dir> --mode ...

Usage:
    python deepseek-harness/sweep_e3.py --test-set aishell4_test_benchmark_speaker_community_1
"""

import argparse
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))

import _env  # noqa: F401,E402
import numpy as np  # noqa: E402

from boundary_refine import HOP, frame_db, refine, smooth  # noqa: E402
from common import (  # noqa: E402
    audio_path,
    dataset_spec,
    hypothesis_stems,
    load_annotation,
    load_waveform,
    reference_path,
    write_segments_rttm,
)
from pyannote.metrics.diarization import DiarizationErrorRate  # noqa: E402

HYP_DIRS = {
    "aishell4_test_benchmark_speaker_community_1": "test_result/aishell4_test_benchmark_speaker_community_1/rttm",
    "aishell4_test_benchmark_speaker_3.1": "test_result/aishell4_test_benchmark_speaker_3.1/rttm",
    "alimeeting_far_test_benchmark_speaker_community_1": "test_result/alimeeting_far_test_benchmark_speaker_community_1/rttm",
    "alimeeting_far_test_benchmark_speaker_3.1": "test_result/alimeeting_far_test_benchmark_speaker_3.1/rttm",
}


def variants():
    grid = itertools.product(
        ["edge", "trim"],      # mode
        [8.0, 12.0, 16.0, 20.0],  # margin_db
        [6.0, 10.0],           # delta_db
        [0.08, 0.15],          # min_gap
    )
    out = []
    for mode, margin, delta, gap in grid:
        name = f"{mode}_m{margin:g}_d{delta:g}_g{gap:g}"
        out.append((name, SimpleNamespace(
            mode=mode, margin_db=margin, delta_db=delta, min_gap=gap,
            context=0.5, mask_pad=0.03, min_piece=0.05,
            max_shrink=0.5, max_grow=0.3, on_empty="keep",
            smooth=0.05,
        )))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-set", required=True)
    parser.add_argument("--hyp-dir", default=None)
    parser.add_argument("--limit", type=int, default=0, help="only the first N stems (for a quick look)")
    args = parser.parse_args()

    test_set = args.test_set
    spec = dataset_spec(test_set)
    hyp_dir = REPO / (args.hyp_dir or HYP_DIRS[test_set])
    stems = hypothesis_stems(hyp_dir)
    if args.limit:
        stems = stems[: args.limit]

    configs = variants()
    names = [name for name, _ in configs]
    # variant -> {stem: segments}
    results = {name: {} for name in names}
    baseline_segments = {}

    tmp_dir = Path(__file__).resolve().parent / "_tmp_e3" / test_set
    tmp_dir.mkdir(parents=True, exist_ok=True)

    smooth_frames = max(1, int(round(0.05 / HOP)))
    for index, stem in enumerate(stems, 1):
        hypothesis = load_annotation(hyp_dir / f"{stem}.rttm")
        baseline_segments[stem] = [
            (seg.start, seg.end, label) for seg, _, label in hypothesis.itertracks(yield_label=True)
        ]
        waveform, sample_rate = load_waveform(audio_path(stem, spec))
        db = smooth(frame_db(waveform, sample_rate, HOP), smooth_frames)
        del waveform
        for name, cfg in configs:
            segments, _stats = refine(hypothesis, db, cfg)
            results[name][stem] = segments
        print(f"[{index}/{len(stems)}] {stem} processed", flush=True)

    references = {stem: load_annotation(reference_path(stem, spec)) for stem in stems}

    def score(segments_by_stem):
        metric = DiarizationErrorRate(collar=0.0)
        for stem in stems:
            path = tmp_dir / f"{stem}.rttm"
            write_segments_rttm(segments_by_stem[stem], stem, path)
            metric(references[stem], load_annotation(path))
        counts = metric[:]
        total = counts["total"]
        return {
            "der": 100 * (counts["missed detection"] + counts["false alarm"] + counts["confusion"]) / total,
            "miss": 100 * counts["missed detection"] / total,
            "fa": 100 * counts["false alarm"] / total,
            "conf": 100 * counts["confusion"] / total,
        }

    rows = [("baseline", score(baseline_segments))]
    for name in names:
        rows.append((name, score(results[name])))

    rows.sort(key=lambda r: r[1]["der"])
    print(f"\n=== {test_set} ({len(stems)} files) ===")
    print(f"{'variant':<28} {'DER':>7} {'MISS':>7} {'FA':>6} {'CONF':>6}")
    for name, m in rows:
        print(f"{name:<28} {m['der']:7.2f} {m['miss']:7.2f} {m['fa']:6.2f} {m['conf']:6.2f}")

    out = Path(__file__).resolve().parent / f"sweep_e3_{test_set}.csv"
    import csv
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "der", "miss", "fa", "conf"])
        for name, m in rows:
            w.writerow([name, round(m["der"], 3), round(m["miss"], 3), round(m["fa"], 3), round(m["conf"], 3)])
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
