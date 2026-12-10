# 批量开放集评估：对每个 run 逐个调用 open_set_eval.py（GPU，串行）
$ErrorActionPreference = 'Continue'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location (Resolve-Path "$PSScriptRoot\..\..")

$runs = @('S5_s42', 'S1_s44', 'S5_s44', 'S1_s45', 'S5_s45', 'S1_s46', 'S5_s46')

foreach ($r in $runs) {
    $split = $r.Substring(0, 2)
    $out = "research_out\eval_figshare\$r"
    if (Test-Path "$out\metrics.json") {
        Write-Host "[skip] $r already evaluated"
        continue
    }
    Write-Host "[eval] $r"
    python training/research/open_set_eval.py `
        --model "research_out/runs_figshare/$r/weights/best.pt" `
        --split-dir "research_out/open_set_figshare/$split" `
        --out $out *>> "research_out\logs\eval_$r.log"
    Write-Host "[done] $r exit=$LASTEXITCODE"
}
Write-Host "ALL EVALS FINISHED"
