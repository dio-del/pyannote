"""Run diarization inference only and save hypothesis RTTMs with timings.

Outputs:
    test_result/<test-set>/rttm/<stem>.rttm
    test_result/<test-set>/timings.csv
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

from benchmark_datasets import DATASETS, REPO_ROOT

RESULT_ROOT = REPO_ROOT / "test_result"
TIMING_FIELDS = ["file", "audio_seconds", "infer_seconds", "rtf"]

DEFAULT_TEST_SET = "aishell4_test_benchmark_speaker_3.1"


def load_waveform(path):
    waveform, sample_rate = torchaudio.load(str(path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform, sample_rate


def read_timings(path):
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-set", default=DEFAULT_TEST_SET, choices=sorted(DATASETS), help="subdirectory under test_result/ (also selects the default pipeline)")
    parser.add_argument("--audio-dir", default=None, help="audio directory (default: from the --test-set preset)")
    parser.add_argument("--pipeline", default=None, help="pipeline name (default: preset matching --test-set)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("stems", nargs="*", help="file stems to run (default: all audio files)")
    args = parser.parse_args()

    dataset = DATASETS[args.test_set]
    pipeline_name = args.pipeline or dataset["pipeline"]
    audio_dir = Path(args.audio_dir) if args.audio_dir else dataset["audio_dir"]
    audio_suffix = dataset["audio_suffix"]

    result_dir = RESULT_ROOT / args.test_set
    rttm_dir = result_dir / "rttm"
    rttm_dir.mkdir(parents=True, exist_ok=True)

    stems = args.stems or sorted(p.stem for p in audio_dir.glob(f"*{audio_suffix}"))
    if not stems:
        parser.error(f"no {audio_suffix} files found in {audio_dir}")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"pipeline   : {pipeline_name}")
    print(f"device     : {device}")
    print(f"audio dir  : {audio_dir}")
    print(f"result dir : {result_dir}")
    print(f"files      : {len(stems)}", flush=True)

    pipeline = Pipeline.from_pretrained(pipeline_name)
    if pipeline is None:
        raise SystemExit(f"could not load pipeline {pipeline_name}")
    pipeline.to(torch.device(device))

    timings_path = result_dir / "timings.csv"
    timings = read_timings(timings_path)

    for index, stem in enumerate(stems, 1):
        wav_path = audio_dir / f"{stem}{audio_suffix}"
        if not wav_path.exists():
            raise SystemExit(f"missing audio: {wav_path}")

        waveform, sample_rate = load_waveform(wav_path)
        audio_seconds = waveform.shape[1] / sample_rate

        started = time.time()
        result = pipeline({"waveform": waveform, "sample_rate": sample_rate})
        infer_seconds = time.time() - started

        hypothesis = getattr(result, "speaker_diarization", result)
        hypothesis.uri = stem
        with open(rttm_dir / f"{stem}.rttm", "w", encoding="utf-8") as f:
            hypothesis.write_rttm(f)

        timings[stem] = {
            "file": stem,
            "audio_seconds": f"{audio_seconds:.3f}",
            "infer_seconds": f"{infer_seconds:.3f}",
            "rtf": f"{infer_seconds / audio_seconds:.5f}" if audio_seconds > 0 else "nan",
        }
        print(
            f"[{index}/{len(stems)}] {stem} ({waveform.shape[0]}ch, {audio_seconds/60:.1f} min audio, {infer_seconds:.0f}s to diarize)"
            f"  RTF={infer_seconds/audio_seconds:.4f}",
            flush=True,
        )

    with open(timings_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TIMING_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(timings.values(), key=lambda row: row["file"]))

    total_audio = sum(float(row["audio_seconds"]) for row in timings.values())
    total_infer = sum(float(row["infer_seconds"]) for row in timings.values())
    print(
        f"\ntotal: {len(timings)} files, audio={total_audio/60:.1f} min, "
        f"infer={total_infer/60:.1f} min, RTF={total_infer/total_audio:.4f}"
    )
    print(f"RTTMs   -> {rttm_dir}")
    print(f"timings -> {timings_path}")


if __name__ == "__main__":
    main()
