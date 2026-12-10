# 论文补实验总调度：先补评估口径（OpenMax / kNN），再补训练缺口。
#
# 阶段 A：给已有 10 个 s 模型 run 补 OpenMax / kNN 分数（只推理，不训练，约 15 分钟）
# 阶段 B：S1_s45 早停重跑（tag=rerun，patience 0）+ S2 补 4 个种子（约 5.4 小时）
# 阶段 C：模型家族对比 yolov8n，S1/S5 各 seed 42（tag=n，约 1.2 小时）
# 阶段 D：模型家族对比 yolov8m，S1/S5 各 seed 42（tag=m，batch 4，约 3.7 小时）
#
# 全部顺序执行，互不抢显存。日志：research_out/logs/supplement_YYYYMMDD.log
# 每个训练 run 结束后自动做开放集评估（含新打分器）。
#
# 用法：
#   powershell -NoProfile -ExecutionPolicy Bypass -File training/research/run_supplement.ps1

$ErrorActionPreference = "Continue"
$ROOT = "D:\CodeBuddy\tea-action"
Set-Location $ROOT

$stamp = Get-Date -Format "yyyyMMdd"
$logDir = Join-Path $ROOT "research_out\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir "supplement_$stamp.log"

function Write-Log($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg
    Write-Host $line
    Add-Content -Path $logFile -Value $line -Encoding utf8
}

Write-Log "===== 补实验开始 ====="

# ---------------- 阶段 A：补评估（OpenMax / kNN） ----------------
Write-Log "--- 阶段 A：重跑评估以补 openmax / knn ---"
$runs = @("S1_s43", "S1_s44", "S1_s45", "S1_s46",
          "S5_s42", "S5_s43", "S5_s44", "S5_s45", "S5_s46")
foreach ($r in $runs) {
    $split = $r.Split("_")[0]
    $out = "research_out\eval_ext\$r"
    if (Test-Path (Join-Path $out "metrics.json")) {
        Write-Log "[skip-eval] $r 已有 metrics.json"
        continue
    }
    Write-Log "[eval] $r"
    python training/research/open_set_eval.py `
        --model "research_out\runs_figshare\$r\weights\best.pt" `
        --split-dir "research_out\open_set_figshare\$split" `
        --out $out *>> (Join-Path $logDir "eval_ext_$r.log")
    Write-Log "[eval-done] $r exit=$LASTEXITCODE"
}

# ---------------- 阶段 B：补种子与重跑 ----------------
Write-Log "--- 阶段 B：S1_s45 重跑（patience 0）---"
python training/research/run_queue.py `
    --runs S1:45 --tag rerun --epochs 50 --patience 0 --eval `
    *>> (Join-Path $logDir "queue_rerun.log")
Write-Log "[B1] exit=$LASTEXITCODE"

Write-Log "--- 阶段 B：S2 补种子 43-46 ---"
python training/research/run_queue.py `
    --runs S2:43,S2:44,S2:45,S2:46 --epochs 50 --eval `
    *>> (Join-Path $logDir "queue_s2.log")
Write-Log "[B2] exit=$LASTEXITCODE"

# ---------------- 阶段 C：模型家族 yolov8n ----------------
Write-Log "--- 阶段 C：yolov8n，S1/S5 seed42 ---"
python training/research/run_queue.py `
    --runs S1:42,S5:42 --model yolov8n.pt --tag n --epochs 50 --batch 8 --eval `
    *>> (Join-Path $logDir "queue_n.log")
Write-Log "[C] exit=$LASTEXITCODE"

# ---------------- 阶段 D：模型家族 yolov8m ----------------
Write-Log "--- 阶段 D：yolov8m，S1/S5 seed42（batch 4）---"
python training/research/run_queue.py `
    --runs S1:42,S5:42 --model yolov8m.pt --tag m --epochs 50 --batch 4 --eval `
    *>> (Join-Path $logDir "queue_m.log")
Write-Log "[D] exit=$LASTEXITCODE"

Write-Log "===== 补实验结束 ====="
