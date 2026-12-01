"""Evaluate speaker diarization: DER / missed detection / false alarm / confusion.

Reference RTTM: data/test/TextGrid/<stem>.rttm
Audio:          data/test/wav/<stem>.flac
"""

import argparse
import csv
import time
from pathlib import Path

import torchcodec_ffmpeg

torchcodec_ffmpeg.install()

import torch
import torchaudio
from pyannote.audio import Pipeline
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate

WAV_DIR = Path("data/test/wav")
RTTM_DIR = Path("data/test/TextGrid")


def load_waveform(path):
    waveform, sample_rate = torchaudio.load(str(path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform, sample_rate


def load_reference(path):
    annotations = load_rttm(str(path))
    if len(annotations) != 1:
        raise ValueError(f"{path}: expected exactly one file id, got {list(annotations)}")
    return next(iter(annotations.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stems", nargs="*", help="file stems to evaluate (default: all)")
    parser.add_argument("--pipeline", default="pyannote/speaker-diarization-3.1")
    parser.add_argument("--collar", type=float, default=0.0)
    parser.add_argument("--skip-overlap", action="store_true")
    parser.add_argument("--csv", default="der_results.csv")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    stems = args.stems or sorted(p.stem for p in WAV_DIR.glob("*.flac"))
    if not stems:
        parser.error(f"no .flac files found in {WAV_DIR}")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"pipeline    : {args.pipeline}")
    print(f"device      : {device}")
    print(f"collar      : {args.collar}s   skip_overlap: {args.skip_overlap}")
    print(f"files       : {len(stems)}", flush=True)

    pipeline = Pipeline.from_pretrained(args.pipeline)
    if pipeline is None:
        raise SystemExit(f"could not load pipeline {args.pipeline}")
    pipeline.to(torch.device(device))

    metric = DiarizationErrorRate(collar=args.collar, skip_overlap=args.skip_overlap)
    rows = []

    for index, stem in enumerate(stems, 1):
        wav_path = WAV_DIR / f"{stem}.flac"
        rttm_path = RTTM_DIR / f"{stem}.rttm"
        if not wav_path.exists() or not rttm_path.exists():
            raise SystemExit(f"missing file for {stem}: {wav_path} / {rttm_path}")

        reference = load_reference(rttm_path)
        waveform, sample_rate = load_waveform(wav_path)
        duration = waveform.shape[1] / sample_rate

        started = time.time()
        result = pipeline({"waveform": waveform, "sample_rate": sample_rate})
        elapsed = time.time() - started

        hypothesis = getattr(result, "speaker_diarization", result)

        c = metric(reference, hypothesis, detailed=True)
        total = c["total"]
        missed = c["missed detection"]
        false_alarm = c["false alarm"]
        confusion = c["confusion"]
        der = (false_alarm + missed + confusion) / total if total > 0 else float("nan")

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
        }
        rows.append(row)
        print(
            f"[{index}/{len(stems)}] {stem} ({duration/60:.1f} min audio, {elapsed:.0f}s to diarize)"
            f"\n    MISS={row['missed_percent']:.2f}%  FA={row['false_alarm_percent']:.2f}%"
            f"  CONF={row['confusion_percent']:.2f}%  DER={row['der_percent']:.2f}%",
            flush=True,
        )

    # accumulated components (seconds) over all evaluated files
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
        }
    )

    header = f"{'file':<18}{'ref(s)':>9}{'MISS(%)':>9}{'FA(%)':>8}{'CONF(%)':>9}{'DER(%)':>8}"
    print()
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['file']:<18}{r['ref_speech_s']:>9.1f}{r['missed_percent']:>9.2f}"
            f"{r['false_alarm_percent']:>8.2f}{r['confusion_percent']:>9.2f}{r['der_percent']:>8.2f}"
        )

    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nresults written to {args.csv}")


if __name__ == "__main__":
    main()
