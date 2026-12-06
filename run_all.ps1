<#
.SYNOPSIS
  Reproduces the whole pipeline: read_data -> run_eda -> make_folds -> run_models -> generate_report -> run_sensitivity
  -> report_sens1 -> report_sens2 (sensitivity reports against the main control).

.PARAMETER Quick
  Smoke test only (CPU, minutes): models dummy,ridge,xgboost, schemes S1+S2, n_trials 2, tag "quick";
  skips the sensitivity analyses (they need the GPU foundation models). NOT the paper's results.

.EXAMPLE
  .\run_all.ps1          # full pipeline (needs an NVIDIA GPU with CUDA; ~2 h of compute on an RTX 3060)
  .\run_all.ps1 -Quick   # smoke test
#>
param([switch]$Quick)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Step {
    param([string]$Name, [string[]]$UvArgs)
    Write-Host "==> $Name"
    & uv run python @UvArgs
    if ($LASTEXITCODE -ne 0) { throw "Step '$Name' failed (exit code $LASTEXITCODE)" }
}

if ($Quick) {
    $tag = "quick"
    $runArgs = @("scripts/run_models.py", "--models", "dummy,ridge,xgboost", "--schemes", "S1,S2", "--n-trials", "2", "--tag", $tag)
    $reportArgs = @("scripts/generate_report.py", "--tag", $tag, "--reference-tag", $tag)
} else {
    $tag = "main"
    $runArgs = @("scripts/run_models.py", "--models", "all", "--tag", $tag)
    $reportArgs = @("scripts/generate_report.py", "--tag", $tag)
}

Invoke-Step "read_data"       @("scripts/read_data.py")
Invoke-Step "run_eda"         @("scripts/run_eda.py")
Invoke-Step "make_folds"      @("scripts/make_folds.py")
Invoke-Step "run_models"      $runArgs
Invoke-Step "generate_report" $reportArgs
if ($Quick) {
    Write-Host "Quick mode: smoke test only, sensitivity analyses skipped. Tables in results/$tag/tables"
} else {
    Invoke-Step "run_sensitivity" @("scripts/run_sensitivity.py")
    Invoke-Step "report_sens1"    @("scripts/generate_report.py", "--tag", "sens1", "--reference-tag", "main")
    Invoke-Step "report_sens2"    @("scripts/generate_report.py", "--tag", "sens2", "--reference-tag", "main")
    Invoke-Step "report_forward"  @("scripts/generate_report.py", "--tag", "forward", "--reference-tag", "main")
    Invoke-Step "subgroups"       @("scripts/run_subgroups.py", "--tag", "main")
    Write-Host "Done. Tables in results/main/tables"
}
