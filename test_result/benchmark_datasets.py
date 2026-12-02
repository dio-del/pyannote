"""Dataset registry shared by run_inference.py and score_results.py.

Each entry describes one result subdirectory under test_result/:
- pipeline: default pyannote pipeline
- audio_dir / audio_suffix: where the test audio lives
- ref_dir: directory containing reference RTTM files
- ref_stem_regex: regex stripped from the hypothesis stem to find the
  reference RTTM (AliMeeting audio names carry an extra _MS### suffix)
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent  # this file lives in test_result/

AISHELL4_TEST = REPO_ROOT / "data" / "AISHELL-4" / "test"
ALIMEETING_FAR = REPO_ROOT / "data" / "AliMeeting" / "Test_Ali" / "Test_Ali_far"
ALIMEETING_NEAR = REPO_ROOT / "data" / "AliMeeting" / "Test_Ali" / "Test_Ali_near"

DATASETS = {
    "aishell4_test_benchmark_speaker_3.1": {
        "pipeline": "pyannote/speaker-diarization-3.1",
        "audio_dir": AISHELL4_TEST / "wav",
        "audio_suffix": ".flac",
        "ref_dir": AISHELL4_TEST / "TextGrid",
        "ref_stem_regex": None,
    },
    "aishell4_test_benchmark_speaker_community_1": {
        "pipeline": "pyannote/speaker-diarization-community-1",
        "audio_dir": AISHELL4_TEST / "wav",
        "audio_suffix": ".flac",
        "ref_dir": AISHELL4_TEST / "TextGrid",
        "ref_stem_regex": None,
    },
    "alimeeting_far_test_benchmark_speaker_3.1": {
        "pipeline": "pyannote/speaker-diarization-3.1",
        "audio_dir": ALIMEETING_FAR / "audio_dir",
        "audio_suffix": ".wav",
        "ref_dir": ALIMEETING_FAR / "textgrid_dir",
        "ref_stem_regex": r"_MS\d+$",
    },
    "alimeeting_far_test_benchmark_speaker_community_1": {
        "pipeline": "pyannote/speaker-diarization-community-1",
        "audio_dir": ALIMEETING_FAR / "audio_dir",
        "audio_suffix": ".wav",
        "ref_dir": ALIMEETING_FAR / "textgrid_dir",
        "ref_stem_regex": r"_MS\d+$",
    },
    "alimeeting_near_test_benchmark_speaker_3.1": {
        "pipeline": "pyannote/speaker-diarization-3.1",
        "audio_dir": ALIMEETING_NEAR / "audio_dir",
        "audio_suffix": ".wav",
        "ref_dir": ALIMEETING_NEAR / "textgrid_dir",
        "ref_stem_regex": None,
    },
    "alimeeting_near_test_benchmark_speaker_community_1": {
        "pipeline": "pyannote/speaker-diarization-community-1",
        "audio_dir": ALIMEETING_NEAR / "audio_dir",
        "audio_suffix": ".wav",
        "ref_dir": ALIMEETING_NEAR / "textgrid_dir",
        "ref_stem_regex": None,
    },
}
