$ErrorActionPreference = 'Stop'
$root = 'D:\tea-action'
$yaml = "$root\research_out\backup_run\data_abs.yaml"
$yolo = "$root\.venv\Scripts\yolo.exe"
$logDir = "$root\research_out\logs"

# ---- 1. s 版从 last.pt 续训到 100 轮 ----
$sDir = "$root\research_out\runs\backup_s_100ep_lr1e3"
$sLast = "$sDir\weights\last.pt"
$logS = "$logDir\resume_s_100ep.log"
if ((Test-Path $sLast) -and -not (Select-String -Path "$sDir\results.csv" -Pattern '^100,' -Quiet)) {
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] RESUME s from $sLast" | Tee-Object -FilePath $logS -Append
    & $yolo detect train resume="$sLast" *>> $logS
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] RESUME s exit=$LASTEXITCODE" | Tee-Object -FilePath $logS -Append
}

$sBest = "$sDir\weights\best.pt"
if (Test-Path $sBest) {
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] VAL s on test" | Tee-Object -FilePath $logS -Append
    & $yolo detect val model="$sBest" data="$yaml" split=test imgsz=640 conf=0.35 device=0 batch=8 `
        project="$root\research_out\val_backup" name="backup_s_100ep_lr1e3_test" exist_ok=True *>> $logS
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] VAL s exit=$LASTEXITCODE" | Tee-Object -FilePath $logS -Append
}

# ---- 2. n 版从头训 100 轮 ----
$nDir = "$root\research_out\runs\backup_n_100ep_lr1e3"
$logN = "$logDir\train_backup_n_100ep_lr1e3.log"
if (-not (Select-String -Path "$nDir\results.csv" -Pattern '^100,' -Quiet -ErrorAction SilentlyContinue)) {
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] START n 100ep lr1e3" | Tee-Object -FilePath $logN -Append
    & $yolo detect train `
        model='D:\tea-action-backup\models\tea_yolo_upstream.pt' `
        data="$yaml" `
        epochs=100 imgsz=640 batch=8 workers=4 device=0 `
        lr0=0.001 lrf=0.01 optimizer=SGD momentum=0.937 weight_decay=0.0005 `
        seed=42 deterministic=True close_mosaic=10 cache=disk `
        project="$root\research_out\runs" name="backup_n_100ep_lr1e3" exist_ok=True `
        *>> $logN
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] TRAIN n exit=$LASTEXITCODE" | Tee-Object -FilePath $logN -Append

    $nBest = "$nDir\weights\best.pt"
    if (Test-Path $nBest) {
        & $yolo detect val model="$nBest" data="$yaml" split=test imgsz=640 conf=0.35 device=0 batch=8 `
            project="$root\research_out\val_backup" name="backup_n_100ep_lr1e3_test" exist_ok=True *>> $logN
        "[$(Get-Date -Format 'MM-dd HH:mm:ss')] VAL n exit=$LASTEXITCODE" | Tee-Object -FilePath $logN -Append
    }
}

"[$(Get-Date -Format 'MM-dd HH:mm:ss')] ALL DONE 100ep(resume)" | Tee-Object -FilePath "$logDir\train_backup_100ep_done.log" -Append