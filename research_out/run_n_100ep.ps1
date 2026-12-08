$ErrorActionPreference = 'Continue'
$root = 'D:\tea-action'
$yaml = "$root\research_out\backup_run\data_abs.yaml"
$yolo = "$root\.venv\Scripts\yolo.exe"
$log = "$root\research_out\logs\train_backup_n_100ep_lr1e3.log"

# 训练期间阻止系统睡眠（ES_CONTINUOUS | ES_SYSTEM_REQUIRED）
$awakeJob = Start-Job -ScriptBlock {
    $sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    $t = Add-Type -MemberDefinition $sig -Name SleepUtil -Namespace Win32 -PassThru
    while ($true) {
        [void]$t::SetThreadExecutionState(0x80000001)
        Start-Sleep -Seconds 45
    }
}

"[$(Get-Date -Format 'MM-dd HH:mm:ss')] START n 100ep lr1e3 (防睡眠已开)" | Tee-Object -FilePath $log -Append

& $yolo detect train `
    model='D:\tea-action-backup\models\tea_yolo_upstream.pt' `
    data="$yaml" `
    epochs=100 imgsz=640 batch=8 workers=4 device=0 `
    lr0=0.001 lrf=0.01 optimizer=SGD momentum=0.937 weight_decay=0.0005 `
    seed=42 deterministic=True close_mosaic=10 cache=disk `
    project="$root\research_out\runs" name="backup_n_100ep_lr1e3" exist_ok=True `
    *>> $log
"[$(Get-Date -Format 'MM-dd HH:mm:ss')] TRAIN n exit=$LASTEXITCODE" | Tee-Object -FilePath $log -Append

$nBest = "$root\research_out\runs\backup_n_100ep_lr1e3\weights\best.pt"
if (Test-Path $nBest) {
    & $yolo detect val model="$nBest" data="$yaml" split=test imgsz=640 conf=0.35 device=0 batch=8 `
        project="$root\research_out\val_backup" name="backup_n_100ep_lr1e3_test" exist_ok=True *>> $log
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] VAL n exit=$LASTEXITCODE" | Tee-Object -FilePath $log -Append
}

Stop-Job $awakeJob -ErrorAction SilentlyContinue
Remove-Job $awakeJob -Force -ErrorAction SilentlyContinue
"[$(Get-Date -Format 'MM-dd HH:mm:ss')] ALL DONE n100" | Tee-Object -FilePath "$root\research_out\logs\train_backup_100ep_done.log" -Append