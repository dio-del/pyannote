"""Constrained cluster merging: only absorb *small* clusters.

Plain `merge_clusters.py` collapses AliMeeting far from 19.76% to 32.96% DER at
threshold 0.7: VBx already separates the four speakers correctly, and the
wespeaker centroids of distinct speakers in the same far-field room are similar
enough (>0.7 cosine) to be merged, which is catastrophic. At the same threshold
AISHELL-4 only gains 0.08 points.

This variant only allows a merge when the smaller of the two clusters holds at
most --absorb-share of the file's total speech weight. Over-split speakers (a big
cluster plus a small spurious one) are still fixed; two well-separated speakers
that each talk a lot are never merged.

Usage:
    uv run experiments/merge_absorb.py \
        --test-set aishell4_test_benchmark_speaker_community_1 \
        --hyp-dir test_result/aishell4_test_benchmark_speaker_community_1/rttm \
        --threshold 0.65 --absorb-share 0.2
"""

import argparse
from collections import defaultdict
from pathlib import Path

import _env  # noqa: F401  (must run before torchaudio/pyannote imports)
import numpy as np
import torch
from pyannote.audio import Inference, Model

from common import (
    audio_path,
    dataset_spec,
    hypothesis_stems,
    load_annotation,
    load_waveform,
    output_dir,
    resolve_device,
    write_segments_rttm,
)
from merge_clusters import normalize


def merge_absorb(centroids, weights, threshold, absorb_share, min_clusters=1):
    """Greedy merge of the most similar pair, only if one side is small enough."""
    total_weight = sum(weights.values())
    clusters = [
        {"labels": {label}, "centroid": normalize(centroid), "weight": weights[label]}
        for label, centroid in centroids.items()
    ]

    while len(clusters) > min_clusters:
        best_similarity = -1.0
        best_pair = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                smaller = min(clusters[i]["weight"], clusters[j]["weight"])
                if smaller / total_weight > absorb_share:
                    continue
                similarity = float(np.dot(clusters[i]["centroid"], clusters[j]["centroid"]))
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_pair = (i, j)

        if best_pair is None or best_similarity < threshold:
            break

        i, j = best_pair
        first, second = clusters[i], clusters[j]
        weight = first["weight"] + second["weight"]
        centroid = normalize(
            (first["weight"] * first["centroid"] + second["weight"] * second["centroid"]) / weight
        )
        merged = {"labels": first["labels"] | second["labels"], "centroid": centroid, "weight": weight}
        clusters = [c for k, c in enumerate(clusters) if k not in (i, j)] + [merged]

    mapping = {}
    for cluster in clusters:
        representative = max(cluster["labels"], key=lambda label: weights.get(label, 0.0))
        for label in cluster["labels"]:
            mapping[label] = representative
    return mapping


def embed_turn(inference, waveform, sample_rate, start, end, context, max_audio):
    duration = waveform.shape[1] / sample_rate
    crop_start = max(0.0, start - context)
    crop_end = min(duration, end + context)
    if crop_end - crop_start > max_audio:
        middle = (start + end) / 2
        crop_start = max(0.0, middle - max_audio / 2)
        crop_end = min(duration, crop_start + max_audio)
    i0 = int(round(crop_start * sample_rate))
    i1 = int(round(crop_end * sample_rate))
    if i1 - i0 < int(0.25 * sample_rate):
        return None
    embedding = inference({"waveform": waveform[:, i0:i1], "sample_rate": sample_rate})
    return normalize(embedding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-set", required=True)
    parser.add_argument("--hyp-dir", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--absorb-share", type=float, default=0.2,
                        help="only merge when the smaller cluster holds at most this share of speech")
    parser.add_argument("--min-turn", type=float, default=0.5)
    parser.add_argument("--context", type=float, default=1.0)
    parser.add_argument("--max-audio", type=float, default=10.0)
    parser.add_argument("--max-weight", type=float, default=30.0)
    parser.add_argument("--embedding-model", default="pyannote/wespeaker-voxceleb-resnet34-LM")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("stems", nargs="*")
    args = parser.parse_args()

    spec = dataset_spec(args.test_set)
    hyp_dir = Path(args.hyp_dir)
    stems = args.stems or hypothesis_stems(hyp_dir)
    if not stems:
        raise SystemExit(f"no hypothesis RTTMs found in {hyp_dir}")

    out_dir = Path(args.output_dir) if args.output_dir else output_dir(
        "merge_absorb", args.test_set, f"thr{args.threshold:g}_abs{args.absorb_share:g}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    print(f"device        : {device}")
    print(f"threshold     : {args.threshold}")
    print(f"absorb share  : {args.absorb_share}")
    print(f"output        : {out_dir}", flush=True)

    model = Model.from_pretrained(args.embedding_model)
    inference = Inference(model, window="whole")
    inference.to(torch.device(device))

    for index, stem in enumerate(stems, 1):
        hypothesis = load_annotation(hyp_dir / f"{stem}.rttm")
        waveform, sample_rate = load_waveform(audio_path(stem, spec))

        sums = defaultdict(lambda: None)
        weights = defaultdict(float)
        for segment, _, label in hypothesis.itertracks(yield_label=True):
            if segment.duration < args.min_turn:
                continue
            try:
                embedding = embed_turn(inference, waveform, sample_rate,
                                       segment.start, segment.end, args.context, args.max_audio)
            except Exception as exc:  # noqa: BLE001
                print(f"  skip {stem} {segment} ({label}): {exc}")
                continue
            if embedding is None:
                continue
            weight = min(segment.duration, args.max_weight)
            sums[label] = embedding * weight if sums[label] is None else sums[label] + embedding * weight
            weights[label] += weight

        original = len({label for _, _, label in hypothesis.itertracks(yield_label=True)})
        if not weights:
            write_segments_rttm([(s.start, s.end, l) for s, _, l in hypothesis.itertracks(yield_label=True)],
                                stem, out_dir / f"{stem}.rttm")
            continue

        centroids = {label: sums[label] / weights[label] for label in sums}
        mapping = merge_absorb(centroids, weights, args.threshold, args.absorb_share)
        segments = [(seg.start, seg.end, mapping.get(label, label))
                    for seg, _, label in hypothesis.itertracks(yield_label=True)]
        write_segments_rttm(segments, stem, out_dir / f"{stem}.rttm")

        groups = defaultdict(list)
        for orig, merged in mapping.items():
            groups[merged].append(orig)
        merges = [f"{sorted(v)} -> {k}" for k, v in groups.items() if len(v) > 1]
        detail = f"  ({'; '.join(merges)})" if merges else ""
        print(f"[{index}/{len(stems)}] {stem:<20} speakers {original} -> {len(groups)}{detail}", flush=True)

    print(f"\nmerged RTTMs -> {out_dir}")


if __name__ == "__main__":
    main()
