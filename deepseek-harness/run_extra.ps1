$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore"
Set-Location "C:\Users\xuptd\Desktop\CMB-TEST\speaker-pyannote"
$py = ".\.venv\Scripts\python.exe"
$log = "deepseek-harness\logs\e2b_e3_extra.log"
New-Item -ItemType Directory -Force -Path "deepseek-harness\logs" | Out-Null

function Run-Step([string]$label, [string[]]$argv) {
    "`n--- $label --- $(Get-Date -Format 'HH:mm:ss')" | Tee-Object -FilePath $log -Append
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $out = & $py @argv 2>&1 | ForEach-Object { "$_" }
    $sw.Stop()
    $out | Where-Object { $_ -notmatch 'triton|TF32|Reproducibility|matmul|re-enabled|pyannote-audio/issues|^\s*>>>|warnings.warn|uem|Instruction' } |
        Tee-Object -FilePath $log -Append | Out-Null
    "elapsed: $([int]$sw.Elapsed.TotalSeconds)s" | Tee-Object -FilePath $log -Append
}

"=== extra start $(Get-Date -Format o) ===" | Tee-Object -FilePath $log -Append

# E2b: constrained merging (only absorb small clusters) at a lower threshold
$cases = @(
    @{ set = "aishell4_test_benchmark_speaker_3.1";           hyp = "test_result\aishell4_test_benchmark_speaker_3.1\rttm" },
    @{ set = "alimeeting_far_test_benchmark_speaker_community_1"; hyp = "test_result\alimeeting_far_test_benchmark_speaker_community_1\rttm" }
)
foreach ($c in $cases) {
    Run-Step "merge_absorb $($c.set) thr=0.6 abs=0.2" @(
        "experiments\merge_absorb.py", "--test-set", $c.set, "--hyp-dir", $c.hyp,
        "--threshold", "0.6", "--absorb-share", "0.2")
    Run-Step "score $($c.set) merge_absorb" @(
        "experiments\score_hypotheses.py", "--test-set", $c.set,
        "--hyp-dir", "experiments\output\merge_absorb\$($c.set)\thr0.6_abs0.2\rttm")
}

# E3 on AliMeeting far (same VAD sweep as AISHELL)
Run-Step "vad_sweep alimeeting_far/community-1" @(
    "deepseek-harness\vad_sweep.py", "--test-set", "alimeeting_far_test_benchmark_speaker_community_1")

"=== extra done $(Get-Date -Format o) ===" | Tee-Object -FilePath $log -Append
