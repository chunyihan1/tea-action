# 阶段 A2：给 S3 / S4 / S6 的既有 run 补 openmax / knn 分数（纯推理，不训练）。
# 与正在跑的训练队列共享 GPU：推理很轻，只会让训练略慢，不会 OOM。

$ErrorActionPreference = "Continue"
$ROOT = "D:\CodeBuddy\tea-action"
Set-Location $ROOT
$logDir = Join-Path $ROOT "research_out\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir ("eval_ext2_" + (Get-Date -Format "yyyyMMdd") + ".log")

function Write-Log($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg
    Write-Host $line
    Add-Content -Path $logFile -Value $line
}

$runs = @(
    "S3_s42", "S3_s43", "S3_s44", "S3_s45", "S3_s46",
    "S4_s42", "S4_s43", "S4_s44", "S4_s45", "S4_s46",
    "S6_s42", "S6_s43", "S6_s44", "S6_s45", "S6_s46"
)

Write-Log "===== A2 开始：$($runs.Count) 个 run ====="
foreach ($r in $runs) {
    $split = $r.Split("_")[0]
    $out = "research_out\eval_ext\$r"
    if (Test-Path (Join-Path $out "metrics.json")) {
        Write-Log "[skip] $r"
        continue
    }
    $model = "research_out\runs_figshare\$r\weights\best.pt"
    if (-not (Test-Path $model)) {
        Write-Log "[missing] $r 无 best.pt"
        continue
    }
    Write-Log "[eval] $r"
    python training/research/open_set_eval.py `
        --model $model --split-dir "research_out\open_set_figshare\$split" `
        --out $out *>> (Join-Path $logDir "eval_ext2_$r.log")
    Write-Log "[done] $r exit=$LASTEXITCODE"
}
Write-Log "===== A2 结束 ====="
