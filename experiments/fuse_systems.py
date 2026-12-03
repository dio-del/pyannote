"""Fuse multiple diarization hypothesis sets with interval-level voting.

Speaker labels from each system are first aligned to the anchor system by
maximizing temporal overlap (Hungarian on per-speaker overlap), then every
elementary interval is kept if at least --min-votes systems agree on that
(aligned) speaker. With two systems, --min-votes 2 is an intersection and
--min-votes 1 is a union; both are worth trying.

Usage:
    uv run experiments/fuse_systems.py \
        --test-set aishell4_test_benchmark_speaker_3.1 \
        --hyp-dir test_result/aishell4_test_benchmark_speaker_3.1/rttm \
        --hyp-dir test_result/aishell4_test_benchmark_speaker_community_1/rttm \
        --min-votes 1
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import (
    dataset_spec,
    hypothesis_stems,
    load_annotation,
    output_dir,
    write_segments_rttm,
)


def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def label_intervals(annotation):
    raw = defaultdict(list)
    for segment, _, label in annotation.itertracks(yield_label=True):
        raw[label].append((segment.start, segment.end))
    return {label: merge_intervals(intervals) for label, intervals in raw.items()}


def overlap_duration(intervals_a, intervals_b):
    i = j = 0
    total = 0.0
    while i < len(intervals_a) and j < len(intervals_b):
        lo = max(intervals_a[i][0], intervals_b[j][0])
        hi = min(intervals_a[i][1], intervals_b[j][1])
        if hi > lo:
            total += hi - lo
        if intervals_a[i][1] <= intervals_b[j][1]:
            i += 1
        else:
            j += 1
    return total


def align_labels(anchor_intervals, other_intervals, system_index):
    anchor_labels = sorted(anchor_intervals)
    other_labels = sorted(other_intervals)
    matrix = np.zeros((len(other_labels), len(anchor_labels)))
    for r, label in enumerate(other_labels):
        for c, anchor_label in enumerate(anchor_labels):
            matrix[r, c] = overlap_duration(other_intervals[label], anchor_intervals[anchor_label])

    mapping = {}
    if other_labels and anchor_labels:
        rows, cols = linear_sum_assignment(-matrix)
        for r, c in zip(rows, cols):
            if matrix[r, c] > 1e-6:
                mapping[other_labels[r]] = anchor_labels[c]

    for label in other_labels:
        mapping.setdefault(label, f"s{system_index}:{label}")
    return mapping


def vote_file(annotations, min_votes):
    anchor_intervals = label_intervals(annotations[0])
    alignments = [{label: label for label in anchor_intervals}]
    for system_index in range(1, len(annotations)):
        alignments.append(
            align_labels(anchor_intervals, label_intervals(annotations[system_index]), system_index)
        )

    events = [defaultdict(list) for _ in annotations]
    for system_index, annotation in enumerate(annotations):
        mapping = alignments[system_index]
        for segment, _, label in annotation.itertracks(yield_label=True):
            aligned = mapping.get(label, label)
            events[system_index][segment.start].append((1, aligned))
            events[system_index][segment.end].append((-1, aligned))

    times = sorted({time for per_time in events for time in per_time})
    if len(times) < 2:
        return []

    counters = [defaultdict(int) for _ in annotations]
    segments = []
    current_active = None
    segment_start = segment_end = None

    def flush():
        nonlocal current_active, segment_start, segment_end
        if current_active:
            for label in current_active:
                segments.append((segment_start, segment_end, label))
        current_active = None

    for k in range(len(times) - 1):
        now = times[k]
        for system_index in range(len(annotations)):
            for delta, label in events[system_index].get(now, []):
                counters[system_index][label] += delta
                if counters[system_index][label] <= 0:
                    counters[system_index].pop(label, None)

        next_time = times[k + 1]
        if next_time - now <= 1e-9:
            continue

        counts = Counter()
        for counter in counters:
            for label in counter:
                counts[label] += 1

        active = frozenset(label for label, count in counts.items() if count >= min_votes)
        if active:
            if current_active == active:
                segment_end = next_time
            else:
                flush()
                current_active = active
                segment_start = now
                segment_end = next_time
        else:
            flush()

    flush()
    return segments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-set", required=True, help="benchmark test set (used for default output path)")
    parser.add_argument("--hyp-dir", action="append", required=True, help="hypothesis RTTM directory (repeat for each system)")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--anchor", type=int, default=0, help="index of the anchor system")
    parser.add_argument("--min-votes", type=int, default=None, help="default: strict majority (n // 2 + 1)")
    parser.add_argument("stems", nargs="*")
    args = parser.parse_args()

    dataset_spec(args.test_set)  # validate name
    hyp_dirs = [Path(path) for path in args.hyp_dir]
    if len(hyp_dirs) < 2:
        raise SystemExit("provide at least two --hyp-dir arguments")
    if not 0 <= args.anchor < len(hyp_dirs):
        raise SystemExit(f"--anchor must be in [0, {len(hyp_dirs) - 1}]")

    min_votes = args.min_votes if args.min_votes is not None else len(hyp_dirs) // 2 + 1
    if not 1 <= min_votes <= len(hyp_dirs):
        raise SystemExit(f"--min-votes must be in [1, {len(hyp_dirs)}]")

    stems = args.stems or hypothesis_stems(hyp_dirs[0])
    if not stems:
        raise SystemExit(f"no hypothesis RTTMs found in {hyp_dirs[0]}")

    out_dir = Path(args.output_dir) if args.output_dir else output_dir(
        "fuse", args.test_set, f"votes{min_votes}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"systems   : {[str(path) for path in hyp_dirs]}")
    print(f"anchor    : {hyp_dirs[args.anchor]}")
    print(f"min votes : {min_votes}/{len(hyp_dirs)}")
    print(f"output    : {out_dir}", flush=True)

    for index, stem in enumerate(stems, 1):
        annotations = []
        for hyp_dir in hyp_dirs:
            path = hyp_dir / f"{stem}.rttm"
            if not path.exists():
                raise SystemExit(f"missing hypothesis: {path}")
            annotations.append(load_annotation(path))

        segments = vote_file(annotations, min_votes)
        write_segments_rttm(segments, stem, out_dir / f"{stem}.rttm")

        speech = sum(end - start for start, end, _ in segments)
        speakers = len({label for _, _, label in segments})
        print(
            f"[{index}/{len(stems)}] {stem:<20} {speakers} speakers, {speech:.1f}s speech",
            flush=True,
        )

    print(f"\nfused RTTMs -> {out_dir}")


if __name__ == "__main__":
    main()
