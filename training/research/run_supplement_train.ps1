# Supplement training queue: waits for the existing queue (PID 4468) to finish,
# then fills the missing runs. English only to avoid PowerShell 5.1 encoding issues.
#   B: S1_s45 rerun (tag=rerun, patience 0)
#   C: yolov8n on S1/S5 seed 42 (tag=n)
#   D: yolov8m on S1/S5 seed 42 (tag=m, batch 4 for 8GB VRAM)
# S2 (Brown blight) is skipped: only 4 unknown boxes, the split is not usable.

$ErrorActionPreference = "Continue"
$ROOT = "D:\CodeBuddy\tea-action"
Set-Location $ROOT
$logDir = Join-Path $ROOT "research_out\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir ("supplement_train_" + (Get-Date -Format "yyyyMMdd") + ".log")

function Write-Log($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg
    Write-Host $line
    Add-Content -Path $logFile -Value $line
}

$WAIT_PID = 4468
Write-Log "===== waiting for existing queue PID=$WAIT_PID ====="
$proc = Get-Process -Id $WAIT_PID -ErrorAction SilentlyContinue
if ($proc) {
    Write-Log "existing queue is running, waiting..."
    Wait-Process -Id $WAIT_PID -ErrorAction SilentlyContinue
    Write-Log "existing queue exited"
} else {
    Write-Log "existing queue not found, start now"
}

Write-Log "--- B: rerun S1_s45 (patience 0) ---"
python training/research/run_queue.py --runs S1:45 --tag rerun --epochs 50 --patience 0 --eval *>> (Join-Path $logDir "queue_rerun.log")
Write-Log "[B] exit=$LASTEXITCODE"

Write-Log "--- C: yolov8n, S1/S5 seed 42 ---"
python training/research/run_queue.py --runs S1:42,S5:42 --model yolov8n.pt --tag n --epochs 50 --batch 8 --eval *>> (Join-Path $logDir "queue_n.log")
Write-Log "[C] exit=$LASTEXITCODE"

Write-Log "--- D: yolov8m, S1/S5 seed 42 (batch 4) ---"
python training/research/run_queue.py --runs S1:42,S5:42 --model yolov8m.pt --tag m --epochs 50 --batch 4 --eval *>> (Join-Path $logDir "queue_m.log")
Write-Log "[D] exit=$LASTEXITCODE"

Write-Log "===== supplement training finished ====="
