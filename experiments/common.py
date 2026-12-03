"""Shared helpers for the post-processing experiments."""

import re
import sys
from pathlib import Path

from pyannote.database.util import load_rttm

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_RESULT_DIR = REPO_ROOT / "test_result"
EXPERIMENT_OUTPUT = REPO_ROOT / "experiments" / "output"

if str(TEST_RESULT_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_RESULT_DIR))

from benchmark_datasets import DATASETS  # noqa: E402


def dataset_spec(test_set):
    try:
        return DATASETS[test_set]
    except KeyError:
        raise SystemExit(f"unknown test set {test_set!r}; choose from {', '.join(sorted(DATASETS))}")


def audio_path(stem, spec):
    return spec["audio_dir"] / f"{stem}{spec['audio_suffix']}"


def reference_path(stem, spec):
    regex = spec["ref_stem_regex"]
    ref_stem = re.sub(regex, "", stem) if regex else stem
    return spec["ref_dir"] / f"{ref_stem}.rttm"


def load_annotation(path):
    annotations = load_rttm(str(path))
    if len(annotations) != 1:
        raise ValueError(f"{path}: expected exactly one file id, got {list(annotations)}")
    return next(iter(annotations.values()))


def load_waveform(path, sample_rate=16000):
    """Load audio as mono float32 at the requested sample rate."""
    import _env  # noqa: F401  (must run before torchaudio import)
    import torchaudio

    waveform, sr = torchaudio.load(str(path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
        sr = sample_rate
    return waveform, sr


def resolve_device(device):
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def write_segments_rttm(segments, uri, path):
    """Write (start, end, label) segments to an RTTM file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"SPEAKER {uri} 1 {start:.4f} {end - start:.4f} <NA> <NA> {label} <NA> <NA>"
        for start, end, label in segments
        if end > start
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def hypothesis_stems(hyp_dir):
    return [path.stem for path in sorted(Path(hyp_dir).glob("*.rttm"))]


def output_dir(method, test_set, variant=""):
    path = EXPERIMENT_OUTPUT / method / test_set
    if variant:
        path = path / variant
    return path / "rttm"
