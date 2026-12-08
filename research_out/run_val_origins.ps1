$ErrorActionPreference = 'Continue'
$root = 'D:\tea-action'
$yolo = "$root\.venv\Scripts\yolo.exe"
$yaml = "$root\research_out\backup_run\data_abs.yaml"
$log  = "$root\research_out\logs\val_origins.log"

$jobs = @(
    @{ name = 'test_backup_teayolo';    model = 'D:\tea-action-backup\models\tea_yolo.pt' },
    @{ name = 'test_backup_upstream';   model = 'D:\tea-action-backup\models\tea_yolo_upstream.pt' },
    @{ name = 'test_project_teayolo';   model = "$root\data\models\tea_yolo.pt" }
)

foreach ($j in $jobs) {
    "[$(Get-Date -Format 'HH:mm:ss')] VAL $($j.name)" | Tee-Object -FilePath $log -Append
    & $yolo detect val model="$($j.model)" data="$yaml" split=test imgsz=640 conf=0.35 device=0 batch=8 `
        project="$root\research_out\val_backup" name="$($j.name)" exist_ok=True *>> $log
    "[$(Get-Date -Format 'HH:mm:ss')] EXIT $LASTEXITCODE" | Tee-Object -FilePath $log -Append
}
"[$(Get-Date -Format 'HH:mm:ss')] ALL DONE" | Tee-Object -FilePath $log -Append