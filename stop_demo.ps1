# G064: stop everything demo.ps1 started (the last results are saved first).
#   powershell -ExecutionPolicy Bypass -File stop_demo.ps1
$cluster = Join-Path $PSScriptRoot "cluster"
$pidFile = Join-Path $cluster "demo_windows.tmp"
$stopFile = Join-Path $cluster "stop_live.tmp"
if (-not (Test-Path $pidFile)) { Write-Host "No demo is running (nothing started by demo.ps1)."; exit 0 }

$port = (Get-Content (Join-Path $cluster "config.json") -Raw | ConvertFrom-Json).ports.dashboard
function Test-Live { try { Invoke-RestMethod "http://127.0.0.1:$port/status" -TimeoutSec 2 | Out-Null; return $true } catch { return $false } }

# 1. ask the live system to finish: it waits for open requests and saves the last segment
if (Test-Live) {
    Write-Host "Stopping the live system (saving the last results) ..."
    New-Item -ItemType File -Force $stopFile | Out-Null
    $end = (Get-Date).AddSeconds(90)
    while ((Test-Live) -and (Get-Date) -lt $end) { Start-Sleep 1 }
    if (Test-Live) { Write-Host "  it did not answer in 90 s, closing it anyway" }
}
# 2. close only the windows demo.ps1 opened (same process id AND same start time)
foreach ($w in (Get-Content $pidFile -Raw | ConvertFrom-Json)) {
    $p = Get-Process -Id $w.id -ErrorAction SilentlyContinue
    if ($p -and $p.StartTime.Ticks.ToString() -eq $w.started) {
        cmd /c "taskkill /PID $($w.id) /T /F >nul 2>nul"
        Write-Host "  closed: $($w.title)"
    }
}
# 3. stop the worker containers of the three nodes
$cfg = Get-Content (Join-Path $cluster "nodes.json") -Raw | ConvertFrom-Json
$names = $cfg.nodes.PSObject.Properties | ForEach-Object { $_.Value.replicas.PSObject.Properties.Name } | ForEach-Object { "g064-$_" }
cmd /c "docker stop -t 2 $($names -join ' ') >nul 2>nul"
Remove-Item $pidFile, $stopFile -ErrorAction SilentlyContinue
Write-Host "Demo stopped."
