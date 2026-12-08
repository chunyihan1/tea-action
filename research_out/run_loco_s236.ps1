Set-Location 'D:\tea-action'
$ErrorActionPreference = 'Continue'
$yolo = 'D:\tea-action\.venv\Scripts\yolo.exe'
$py = 'D:\tea-action\.venv\Scripts\python.exe'
foreach ($run in @('S2_s42','S3_s42','S6_s42')) {
  $g = $run.Substring(0,2)
  Write-Output ("{0}  START train {1}" -f (Get-Date).ToString('HH:mm:ss'), $run)
  & $yolo detect train model="D:\tea-action\yolov8s.pt" data="D:\tea-action\research_out\open_set\$g\data_known.yaml" `
    epochs=100 imgsz=640 batch=8 workers=4 device=0 seed=42 deterministic=True `
    close_mosaic=10 cache=disk project="D:\tea-action\research_out\runs" name=$run exist_ok=True `
    *> "research_out\logs\train_$run.log"
  Write-Output ("{0}  END train {1} exit={2}" -f (Get-Date).ToString('HH:mm:ss'), $run, $LASTEXITCODE)
  & $py 'training\research\open_set_eval.py' --model "research_out\runs\$run\weights\best.pt" --split-dir "research_out\open_set\$g" --out "research_out\eval\$run" `
    *> "research_out\logs\eval_v4_$run.log"
  Write-Output ("{0}  END eval {1} exit={2}" -f (Get-Date).ToString('HH:mm:ss'), $run, $LASTEXITCODE)
}
& $py 'training\research\aggregate_open_set.py' --pattern 'research_out\eval\*\metrics.json' --out-dir research_out\aggregate
Write-Output ("{0}  ALL DONE LOCO" -f (Get-Date).ToString('HH:mm:ss'))
