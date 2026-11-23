# Keep the public demo up while nobody watches: restart the site or the funnel when either is down.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo_watchdog.ps1            # one check
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo_watchdog.ps1 -Install   # every 5 minutes
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo_watchdog.ps1 -Uninstall
#
# -Install registers a scheduled task for the current user, run only while they are logged on, so it
# needs no password and no admin rights. Every action goes to runs\demo-host\watchdog.log.
# `demo_host.ps1 -Action stop` does not remove the task: uninstall it first, or the site comes back.
param([switch]$Install, [switch]$Uninstall)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$TaskName = "deepfake-detection demo watchdog"
$Log = Join-Path $Root "runs\demo-host\watchdog.log"
$Host_ = Join-Path $PSScriptRoot "demo_host.ps1"
$Tailscale = "C:\Program Files\Tailscale\tailscale.exe"

function Write-Log([string]$Message) {
    New-Item -ItemType Directory -Force (Split-Path $Log) | Out-Null
    Add-Content -Encoding utf8 $Log "$((Get-Date).ToString('s')) $Message"
}

if ($Install) {
    $action = New-ScheduledTaskAction -Execute "powershell.exe" `
        -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    $trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
        -RepetitionInterval (New-TimeSpan -Minutes 5)
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable `
        -ExecutionTimeLimit (New-TimeSpan -Minutes 10)
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
    Write-Log "installed"
    Write-Output "Installed: '$TaskName' runs every 5 minutes."
    exit 0
}
if ($Uninstall) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Log "uninstalled"
    Write-Output "Removed '$TaskName'."
    exit 0
}

$status = & powershell -NoProfile -ExecutionPolicy Bypass -File $Host_ -Action status | Out-String
if ($status -notmatch "page answers: True") {
    Write-Log "site down, restarting: $($status.Trim() -replace '\s+', ' ')"
    & powershell -NoProfile -ExecutionPolicy Bypass -File $Host_ -Action stop | Out-Null
    $out = & powershell -NoProfile -ExecutionPolicy Bypass -File $Host_ -Action start -Public | Out-String
    Write-Log "restart: $($out.Trim() -replace '\s+', ' ')"
} elseif ($status -notmatch "Funnel on") {
    Write-Log "funnel off, turning it on"
    & $Tailscale funnel --bg 8000 | Out-Null
}
