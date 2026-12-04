"""Why can't an energy gate fix the boundaries? Measure it, don't guess.

For every 10 ms frame of a test set, classify it with respect to the reference
speech support and the hypothesis turns:

  speech   : frame inside a hypothesis turn AND inside reference speech
  false    : frame inside a hypothesis turn, outside reference speech   (FA)
  missed   : frame outside every hypothesis turn, inside reference speech (MISS)

Then compute the dB distributions of the three classes. A global energy gate with
threshold t removes the frames below t; the DER change is roughly
``removed_false - removed_speech`` (removing correct speech creates MISS, removing
missed frames does nothing since they are already absent). The maximum over t is
an upper bound on what *any* energy-based trimming can gain.

Usage:
    python deepseek-harness/energy_separability.py --test-set aishell4_test_benchmark_speaker_community_1
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))

import _env  # noqa: F401,E402
import numpy as np  # noqa: E402

from boundary_refine import HOP, frame_db, smooth  # noqa: E402
from common import audio_path, dataset_spec, hypothesis_stems, load_annotation, load_waveform  # noqa: E402

HYP_DIRS = {
    "aishell4_test_benchmark_speaker_community_1": "test_result/aishell4_test_benchmark_speaker_community_1/rttm",
    "aishell4_test_benchmark_speaker_3.1": "test_result/aishell4_test_benchmark_speaker_3.1/rttm",
    "alimeeting_far_test_benchmark_speaker_community_1": "test_result/alimeeting_far_test_benchmark_speaker_community_1/rttm",
    "alimeeting_far_test_benchmark_speaker_3.1": "test_result/alimeeting_far_test_benchmark_speaker_3.1/rttm",
}


def coverage(annotation, n_frames, hop=HOP):
    mask = np.zeros(n_frames, dtype=bool)
    for segment, _ in annotation.itertracks():
        i0 = max(0, int(round(segment.start / hop)))
        i1 = min(n_frames, int(round(segment.end / hop)))
        if i1 > i0:
            mask[i0:i1] = True
    return mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-set", required=True)
    parser.add_argument("--hyp-dir", default=None)
    args = parser.parse_args()

    spec = dataset_spec(args.test_set)
    hyp_dir = REPO / (args.hyp_dir or HYP_DIRS[args.test_set])
    stems = hypothesis_stems(hyp_dir)

    from common import reference_path

    speech_db, false_db, miss_db = [], [], []
    for index, stem in enumerate(stems, 1):
        waveform, sample_rate = load_waveform(audio_path(stem, spec))
        db = smooth(frame_db(waveform, sample_rate, HOP), 5)
        del waveform
        n = db.shape[0]
        reference = load_annotation(reference_path(stem, spec))
        hypothesis = load_annotation(hyp_dir / f"{stem}.rttm")
        in_ref = coverage(reference, n)
        in_hyp = coverage(hypothesis, n)
        speech_db.append(db[in_hyp & in_ref])
        false_db.append(db[in_hyp & ~in_ref])
        miss_db.append(db[~in_hyp & in_ref])
        print(f"[{index}/{len(stems)}] {stem:<20} speech {100*(in_hyp & in_ref).mean():5.1f}%"
              f"  fa {100*(in_hyp & ~in_ref).mean():5.1f}%  miss {100*(~in_hyp & in_ref).mean():5.1f}%",
              flush=True)

    speech = np.concatenate(speech_db)
    false = np.concatenate(false_db) if any(x.size for x in false_db) else np.array([])
    missed = np.concatenate(miss_db)

    def stats(x, name):
        if x.size == 0:
            print(f"{name:<8} empty")
            return
        q = np.percentile(x, [5, 25, 50, 75, 95])
        print(f"{name:<8} n={x.size:>9}  p5={q[0]:7.1f}  p25={q[1]:7.1f}  p50={q[2]:7.1f}"
              f"  p75={q[3]:7.1f}  p95={q[4]:7.1f} dB")

    print(f"\n=== {args.test_set} frame energy (10 ms frames) ===")
    stats(speech, "speech")
    stats(false, "false")
    stats(missed, "missed")

    # seconds removed by a gate at threshold t, expressed as DER points
    total = speech.size * HOP
    best = (0.0, None)
    rows = []
    for t in np.arange(-70.0, -10.0, 1.0):
        removed_speech = (speech <= t).sum() * HOP
        removed_false = (false <= t).sum() * HOP if false.size else 0.0
        gain = 100 * (removed_false - removed_speech) / total
        rows.append((t, gain, 100 * removed_false / total, 100 * removed_speech / total))
        if gain > best[0]:
            best = (gain, t)
    print("\nbest global gate (positive gain = allowed by the energy distributions alone):")
    for t, gain, fa_s, sp_s in sorted(rows, key=lambda r: -r[1])[:5]:
        print(f"  thr {t:6.1f} dB -> DER gain {gain:+6.2f} points"
              f"  (removes {fa_s:5.2f}% FA, cuts {sp_s:5.2f}% speech)")
    print(f"\n=> energy-only ceiling for this test set: {best[0]:+.2f} points at {best[1]} dB")


if __name__ == "__main__":
    main()
