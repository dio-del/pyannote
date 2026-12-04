$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore"
Set-Location "C:\Users\xuptd\Desktop\CMB-TEST\speaker-pyannote"
$py = ".\.venv\Scripts\python.exe"
$log = "deepseek-harness\logs\e2_merge_sweep.log"
New-Item -ItemType Directory -Force -Path "deepseek-harness\logs" | Out-Null

$configs = @(
    @{ set = "aishell4_test_benchmark_speaker_community_1"; hyp = "test_result\aishell4_test_benchmark_speaker_community_1\rttm" },
    @{ set = "aishell4_test_benchmark_speaker_3.1";           hyp = "test_result\aishell4_test_benchmark_speaker_3.1\rttm" },
    @{ set = "alimeeting_far_test_benchmark_speaker_community_1"; hyp = "test_result\alimeeting_far_test_benchmark_speaker_community_1\rttm" },
    @{ set = "alimeeting_far_test_benchmark_speaker_3.1";         hyp = "test_result\alimeeting_far_test_benchmark_speaker_3.1\rttm" }
)
$thresholds = @(0.7, 0.8, 0.9)

function Run-Step([string]$label, [string[]]$argv) {
    "`n--- $label --- $(Get-Date -Format 'HH:mm:ss')" | Tee-Object -FilePath $log -Append
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $out = & $py @argv 2>&1 | ForEach-Object { "$_" }
    $sw.Stop()
    $out | Where-Object { $_ -notmatch 'triton|TF32|Reproducibility|matmul|re-enabled|pyannote-audio/issues|^\s*>>>|^\s*warnings.warn|Instruction' } |
        Tee-Object -FilePath $log -Append | Out-Null
    "elapsed: $([int]$sw.Elapsed.TotalSeconds)s" | Tee-Object -FilePath $log -Append
}

"=== E2 start $(Get-Date -Format o) ===" | Tee-Object -FilePath $log -Append
foreach ($c in $configs) {
    foreach ($t in $thresholds) {
        $out = "experiments\output\merge\$($c.set)\thr$t\rttm"
        Run-Step "merge $($c.set) thr=$t" @("experiments\merge_clusters.py", "--test-set", $c.set, "--hyp-dir", $c.hyp, "--threshold", "$t")
        Run-Step "score $($c.set) thr=$t" @("experiments\score_hypotheses.py", "--test-set", $c.set, "--hyp-dir", $out)
    }
}
"=== E2 done $(Get-Date -Format o) ===" | Tee-Object -FilePath $log -Append
