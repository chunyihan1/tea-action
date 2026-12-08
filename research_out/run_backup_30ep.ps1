$ErrorActionPreference = 'Stop'
$root = 'D:\tea-action'
$yaml = "$root\research_out\backup_run\data_abs.yaml"
$yolo = "$root\.venv\Scripts\yolo.exe"
$logDir = "$root\research_out\logs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir | Out-Null }

$jobs = @(
  @{ name = 'backup_s_30ep'; model = 'D:\tea-action-backup\models\tea_yolo.pt';        note = 'yolov8s, mAP50 0.985' },
  @{ name = 'backup_n_30ep'; model = 'D:\tea-action-backup\models\tea_yolo_upstream.pt'; note = 'yolov8n' }
)

foreach ($j in $jobs) {
  $log = "$logDir\train_$($j.name).log"
  "[$(Get-Date -Format 'HH:mm:ss')] START $($j.name)  $($j.note)  model=$($j.model)" | Tee-Object -FilePath $log -Append

  & $yolo detect train `
      model="$($j.model)" `
      data="$yaml" `
      epochs=30 imgsz=640 batch=8 workers=4 device=0 `
      seed=42 deterministic=True close_mosaic=10 cache=disk `
      project="$root\research_out\runs" name="$($j.name)" exist_ok=True `
      *>> $log
  $trainExit = $LASTEXITCODE

  $best = "$root\research_out\runs\$($j.name)\weights\best.pt"
  if ($trainExit -eq 0 -and (Test-Path $best)) {
    "[$(Get-Date -Format 'HH:mm:ss')] TRAIN OK -> $best" | Tee-Object -FilePath $log -Append
    & $yolo detect val model="$best" data="$yaml" split=test imgsz=640 conf=0.35 device=0 batch=8 `
        project="$root\research_out\val_backup" name="$($j.name)_test" exist_ok=True *>> $log
    "[$(Get-Date -Format 'HH:mm:ss')] VAL done exit=$LASTEXITCODE" | Tee-Object -FilePath $log -Append
  } else {
    "[$(Get-Date -Format 'HH:mm:ss')] TRAIN FAILED exit=$trainExit best_exists=$(Test-Path $best)" | Tee-Object -FilePath $log -Append
  }
}

"[$(Get-Date -Format 'HH:mm:ss')] ALL DONE" | Tee-Object -FilePath "$logDir\train_backup_all.log" -Append