"""Merge over-split speaker clusters using turn-level speaker embeddings.

For every hypothesis speaker, embeddings of its longest turns are averaged
into a centroid. Clusters with centroid cosine similarity above --threshold are
merged (greedy agglomerative merging). Short turns are relabelled with their
speaker's merged label, but never used to build centroids.

Usage:
    uv run experiments/merge_clusters.py \
        --test-set aishell4_test_benchmark_speaker_3.1 \
        --hyp-dir test_result/aishell4_test_benchmark_speaker_3.1/rttm \
        --threshold 0.8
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


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    return vector / np.linalg.norm(vector)


def merge_centroids(centroids, weights, threshold):
    """Greedy merge clusters; returns label -> representative label."""
    clusters = [
        {"labels": {label}, "centroid": normalize(centroid), "weight": weights[label]}
        for label, centroid in centroids.items()
    ]

    while len(clusters) > 1:
        best_similarity = -1.0
        best_pair = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                similarity = float(np.dot(clusters[i]["centroid"], clusters[j]["centroid"]))
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_pair = (i, j)

        if best_similarity < threshold:
            break

        i, j = best_pair
        first, second = clusters[i], clusters[j]
        weight = first["weight"] + second["weight"]
        centroid = normalize(
            (first["weight"] * first["centroid"] + second["weight"] * second["centroid"]) / weight
        )
        merged = {
            "labels": first["labels"] | second["labels"],
            "centroid": centroid,
            "weight": weight,
        }
        clusters = [cluster for k, cluster in enumerate(clusters) if k not in (i, j)] + [merged]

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
    parser.add_argument("--threshold", type=float, default=0.8, help="centroid cosine similarity merge threshold")
    parser.add_argument("--min-turn", type=float, default=0.5, help="ignore turns shorter than this for centroids")
    parser.add_argument("--context", type=float, default=1.0, help="context added around each turn")
    parser.add_argument("--max-audio", type=float, default=10.0, help="maximum audio duration per embedding")
    parser.add_argument("--max-weight", type=float, default=30.0, help="cap turn duration weight")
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
        "merge", args.test_set, f"thr{args.threshold:g}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    print(f"embedding : {args.embedding_model}")
    print(f"device    : {device}")
    print(f"threshold : {args.threshold}")
    print(f"output    : {out_dir}", flush=True)

    model = Model.from_pretrained(args.embedding_model)
    if model is None:
        raise SystemExit(f"could not load embedding model {args.embedding_model}")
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
                embedding = embed_turn(
                    inference, waveform, sample_rate,
                    segment.start, segment.end, args.context, args.max_audio,
                )
            except Exception as exc:  # noqa: BLE001 - skip unembeddable turns
                print(f"  skip {stem} {segment} ({label}): {exc}")
                continue
            if embedding is None:
                continue
            weight = min(segment.duration, args.max_weight)
            sums[label] = embedding * weight if sums[label] is None else sums[label] + embedding * weight
            weights[label] += weight

        original_speakers = len({label for _, _, label in hypothesis.itertracks(yield_label=True)})
        if not weights:
            write_segments_rttm(
                [(seg.start, seg.end, label) for seg, _, label in hypothesis.itertracks(yield_label=True)],
                stem, out_dir / f"{stem}.rttm",
            )
            print(f"[{index}/{len(stems)}] {stem:<20} no usable turns, copied")
            continue

        centroids = {label: sums[label] / weights[label] for label in sums}
        mapping = merge_centroids(centroids, weights, args.threshold)

        segments = [
            (seg.start, seg.end, mapping.get(label, label))
            for seg, _, label in hypothesis.itertracks(yield_label=True)
        ]
        write_segments_rttm(segments, stem, out_dir / f"{stem}.rttm")

        merged_speakers = len({label for _, _, label in segments})
        groups = defaultdict(list)
        for original, merged in mapping.items():
            groups[merged].append(original)
        merges = [f"{sorted(v)} -> {k}" for k, v in groups.items() if len(v) > 1]
        detail = f"  ({'; '.join(merges)})" if merges else ""
        print(
            f"[{index}/{len(stems)}] {stem:<20} speakers {original_speakers} -> {merged_speakers}{detail}",
            flush=True,
        )

    print(f"\nmerged RTTMs -> {out_dir}")


if __name__ == "__main__":
    main()
