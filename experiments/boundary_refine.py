"""Refine hypothesis turn boundaries with a frame-level energy gate.

The DER diagnosis showed that ~3.6 (AISHELL-4) / ~4.3 (AliMeeting far) DER points
disappear with a 0.25 s collar, i.e. many hypothesis turns start or end 0.1-0.3 s
away from the true speech boundary. This script re-aligns turn edges to the local
speech onset/offset measured directly on the waveform (10 ms frames), which is
much finer than the segmentation model's own output.

Three modes:
- edge: shrink each turn to its first/last "loud" frame (no splitting, no
  expansion, never drops a turn) -- the conservative option.
- trim: intersect every turn with the energy speech mask (a turn can be split
  into several pieces and short noise blobs disappear) -- the aggressive option.
- snap: move both edges to the surrounding energy island, within
  --max-shrink / --max-grow.

Thresholds:
- local (default): per-turn adaptive threshold ``min(noise + delta_db,
  median - margin_db)`` where ``noise`` is the 20th percentile of the frame
  energies in a window around the turn. This keeps quiet speakers inside quiet
  meetings from being trimmed away, which is what a single global threshold did
  wrong.
- file: one global threshold for the whole file.

Usage:
    uv run experiments/boundary_refine.py \
        --test-set aishell4_test_benchmark_speaker_community_1 \
        --hyp-dir test_result/aishell4_test_benchmark_speaker_community_1/rttm \
        --mode edge --margin-db 15
"""

import argparse
from pathlib import Path

import _env  # noqa: F401  (must run before torchaudio import)
import numpy as np

from common import (
    audio_path,
    dataset_spec,
    hypothesis_stems,
    load_annotation,
    load_waveform,
    output_dir,
    write_segments_rttm,
)

HOP = 0.01


def frame_db(waveform, sample_rate, hop=HOP, win=0.025):
    """Frame-level RMS energy in dB, one value per hop."""
    samples = waveform.reshape(-1).numpy().astype(np.float64)
    hop_n = max(1, int(round(hop * sample_rate)))
    win_n = max(hop_n, int(round(win * sample_rate)))
    if samples.shape[0] < win_n:
        return np.array([-120.0])

    csum = np.concatenate(([0.0], np.cumsum(samples * samples)))
    starts = np.arange(0, samples.shape[0] - win_n + 1, hop_n)
    power = (csum[starts + win_n] - csum[starts]) / win_n
    return 10.0 * np.log10(np.maximum(power, 1e-12))


def smooth(values, frames):
    if frames <= 1:
        return values
    return np.convolve(values, np.ones(frames) / frames, mode="same")


def close_gaps(mask, width):
    n = mask.shape[0]
    out = mask.copy()
    i = 0
    while i < n:
        if out[i]:
            i += 1
            continue
        j = i
        while j < n and not out[j]:
            j += 1
        if 0 < i and j < n and (j - i) < width:
            out[i:j] = True
        i = j
    return out


def dilate(mask, width):
    if width <= 0 or mask.size == 0:
        return mask
    if width >= mask.size:
        return np.ones_like(mask)
    out = mask.copy()
    out |= np.concatenate((np.zeros(width, dtype=bool), mask[:-width]))
    out |= np.concatenate((mask[width:], np.zeros(width, dtype=bool)))
    return out


def runs(mask, hop=HOP):
    """Contiguous True runs as (start, end) in seconds."""
    if not mask.any():
        return []
    edges = np.flatnonzero(np.diff(mask.astype(np.int8)))
    starts = np.concatenate(([0], edges + 1))
    ends = np.concatenate((edges + 1, [mask.shape[0]]))
    return [(float(a) * hop, float(b) * hop) for a, b in zip(starts, ends) if mask[a]]


def turn_threshold(db, start, end, delta_db, margin_db, context, hop=HOP):
    i0 = max(0, int(round((start - context) / hop)))
    i1 = min(db.shape[0], int(round((end + context) / hop)))
    if i1 - i0 < 5:
        return float(np.percentile(db, 20)) + delta_db
    window = db[i0:i1]
    noise = float(np.percentile(window, 20))
    inner = db[max(i0, int(round(start / hop))):min(i1, max(int(round(start / hop)) + 1, int(round(end / hop))))]
    median = float(np.median(inner)) if inner.size else noise
    return min(noise + delta_db, median - margin_db)


def segment_mask(mask_source, start, end, threshold, min_gap, mask_pad, hop=HOP):
    i0 = max(0, int(round(start / hop)))
    i1 = min(mask_source.shape[0], int(round(end / hop)))
    if i1 <= i0:
        return None, i0
    mask = mask_source[i0:i1] > threshold
    gap = int(round(min_gap / hop))
    if gap > 0:
        mask = close_gaps(mask, gap)
    pad = int(round(mask_pad / hop))
    if pad > 0:
        mask = dilate(mask, pad)
    return mask, i0


def edge_turn(db, start, end, args):
    threshold = turn_threshold(db, start, end, args.delta_db, args.margin_db, args.context)
    mask, i0 = segment_mask(db, start, end, threshold, args.min_gap, args.mask_pad)
    if mask is None or not mask.any():
        return [(start, end)]

    first = int(np.argmax(mask))
    last = int(len(mask) - np.argmax(mask[::-1]))
    new_start = max(start, (i0 + first) * HOP - args.mask_pad)
    new_end = min(end, (i0 + last) * HOP + args.mask_pad)
    new_start = min(new_start, start + args.max_shrink)
    new_end = max(new_end, end - args.max_shrink)
    if new_end - new_start < args.min_piece:
        return [(start, end)]
    return [(new_start, new_end)]


def trim_turn(db, start, end, args):
    threshold = turn_threshold(db, start, end, args.delta_db, args.margin_db, args.context)
    mask, i0 = segment_mask(db, start, end, threshold, args.min_gap, args.mask_pad)
    if mask is None:
        return []
    pieces = [(i0 * HOP + a, i0 * HOP + b) for a, b in runs(mask)]
    pieces = [(max(a, start), min(b, end)) for a, b in pieces]
    return [(a, b) for a, b in pieces if b - a >= args.min_piece]


def snap_turn(db, start, end, args):
    threshold = turn_threshold(db, start, end, args.delta_db, args.margin_db, args.context)
    mask, i0 = segment_mask(db, start, end, threshold, args.min_gap, args.mask_pad)
    if mask is None or not mask.any():
        return [(start, end)]

    first = int(np.argmax(mask))
    last = int(len(mask) - np.argmax(mask[::-1]))
    island_start = (i0 + first) * HOP
    island_end = (i0 + last) * HOP

    new_start = start
    if island_start > start + args.max_shrink:
        new_start = start + args.max_shrink
    elif island_start > start:
        new_start = island_start
    elif island_start < start:
        new_start = max(island_start, start - args.max_grow)

    new_end = end
    if island_end < end - args.max_shrink:
        new_end = end - args.max_shrink
    elif island_end < end:
        new_end = island_end
    elif island_end > end:
        new_end = min(island_end, end + args.max_grow)

    if new_end - new_start < args.min_piece:
        return [(start, end)]
    return [(new_start, new_end)]


def refine(annotation, db, args):
    out = []
    stats = {"turns": 0, "changed": 0, "dropped": 0, "split": 0}
    handler = {"edge": edge_turn, "trim": trim_turn, "snap": snap_turn}[args.mode]
    for segment, _, label in annotation.itertracks(yield_label=True):
        stats["turns"] += 1
        pieces = handler(db, segment.start, segment.end, args)
        if not pieces:
            stats["dropped"] += 1
            if args.on_empty == "keep":
                pieces = [(segment.start, segment.end)]
        if len(pieces) > 1:
            stats["split"] += 1
        if pieces and (len(pieces) > 1
                       or abs(pieces[0][0] - segment.start) > 1e-3
                       or abs(pieces[0][1] - segment.end) > 1e-3):
            stats["changed"] += 1
        out.extend((a, b, label) for a, b in pieces)
    return out, stats


def variant_name(args):
    return (
        f"{args.mode}_d{args.delta_db:g}_m{args.margin_db:g}_ctx{args.context:g}"
        f"_g{args.min_gap:g}_p{args.mask_pad:g}_s{args.max_shrink:g}x{args.max_grow:g}_{args.on_empty}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-set", required=True)
    parser.add_argument("--hyp-dir", required=True, help="directory containing hypothesis *.rttm")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--mode", choices=["edge", "trim", "snap"], default="edge")
    parser.add_argument("--smooth", type=float, default=0.05, help="energy smoothing window (s)")
    parser.add_argument("--delta-db", type=float, default=6.0, help="threshold above the local noise floor")
    parser.add_argument("--margin-db", type=float, default=15.0, help="never cut closer than this below the turn median")
    parser.add_argument("--context", type=float, default=0.5, help="window around a turn used for its noise floor")
    parser.add_argument("--min-gap", type=float, default=0.08, help="close energy gaps shorter than this")
    parser.add_argument("--mask-pad", type=float, default=0.03, help="pad the mask by this much")
    parser.add_argument("--min-piece", type=float, default=0.05, help="minimum output piece duration")
    parser.add_argument("--max-shrink", type=float, default=0.5, help="max inward edge move")
    parser.add_argument("--max-grow", type=float, default=0.3, help="max outward edge move")
    parser.add_argument("--on-empty", choices=["keep", "drop"], default="keep",
                        help="turn with no energy speech inside")
    parser.add_argument("stems", nargs="*", help="file stems (default: all hypothesis RTTMs)")
    args = parser.parse_args()

    spec = dataset_spec(args.test_set)
    hyp_dir = Path(args.hyp_dir)
    stems = args.stems or hypothesis_stems(hyp_dir)
    if not stems:
        raise SystemExit(f"no hypothesis RTTMs found in {hyp_dir}")

    variant = variant_name(args)
    out_dir = Path(args.output_dir) if args.output_dir else output_dir("boundary", args.test_set, variant)
    out_dir.mkdir(parents=True, exist_ok=True)

    smooth_frames = max(1, int(round(args.smooth / HOP)))
    print(f"mode   : {args.mode}")
    print(f"variant: {variant}")
    print(f"output : {out_dir}", flush=True)

    total = {"turns": 0, "changed": 0, "dropped": 0, "split": 0}
    for index, stem in enumerate(stems, 1):
        waveform, sample_rate = load_waveform(audio_path(stem, spec))
        db = smooth(frame_db(waveform, sample_rate, HOP), smooth_frames)
        hypothesis = load_annotation(hyp_dir / f"{stem}.rttm")
        segments, stats = refine(hypothesis, db, args)
        write_segments_rttm(segments, stem, out_dir / f"{stem}.rttm")
        for key in total:
            total[key] += stats[key]
        print(
            f"[{index}/{len(stems)}] {stem:<20} turns {stats['turns']}"
            f"  changed {stats['changed']}  split {stats['split']}  empty {stats['dropped']}",
            flush=True,
        )

    print(
        f"\nTOTAL turns {total['turns']} changed {total['changed']}"
        f" split {total['split']} empty {total['dropped']}\nrefined RTTMs -> {out_dir}"
    )


if __name__ == "__main__":
    main()
