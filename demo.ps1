# G064 demo: the 4-laptop cluster on ONE laptop, everything in its own window.
#   powershell -ExecutionPolicy Bypass -File demo.ps1          (stop it with stop_demo.ps1)
# Opens 3 node agents (laptops 1-3), then "laptop 4" (network check, then the live system), then the dashboard.
param([int]$Rate = 0)          # 0 = the demo rate in cluster\config.json
$ErrorActionPreference = "Stop"
$cluster = Join-Path $PSScriptRoot "cluster"
$pidFile = Join-Path $cluster "demo_windows.tmp"
$config = Get-Content (Join-Path $cluster "config.json") -Raw | ConvertFrom-Json
$port = $config.ports.dashboard
if ($Rate -eq 0) { $Rate = $config.rates.demo }
$url = "http://localhost:$port"             # for the browser
$check = "http://127.0.0.1:$port/status"    # for the checks: PowerShell needs 2 s for "localhost" (tries IPv6 first)

function Test-Docker { cmd /c "docker info >nul 2>nul"; return $LASTEXITCODE -eq 0 }
function Test-Url($u) { try { Invoke-RestMethod $u -TimeoutSec 2 | Out-Null; return $true } catch { return $false } }
function Open-Window($title, $command) {
    # a new PowerShell window in cluster\ that stays open, so errors can be read
    $text = "`$Host.UI.RawUI.WindowTitle = '$title'; $command"
    $p = Start-Process powershell -PassThru -WorkingDirectory "$cluster" -ArgumentList "-NoExit", "-NoProfile", "-Command", $text
    $script:windows += @{ id = $p.Id; started = $p.StartTime.Ticks.ToString(); title = $title }
    ConvertTo-Json @($script:windows) | Out-File $pidFile -Encoding utf8
}

# ---------- 1. checks ----------
if (Test-Path $pidFile) { Write-Host "A demo is already open (or was not stopped). Run stop_demo.ps1 first."; exit 1 }
if (Test-Url $check) { Write-Host "Port $port is in use by another run. Stop that one first (Ctrl+C in its window)."; exit 1 }
$nodes = Join-Path $cluster "nodes.json"
if (-not (Test-Path $nodes)) { Copy-Item (Join-Path $cluster "nodes.single_laptop.json") $nodes; Write-Host "nodes.json created for one laptop." }
$cfg = Get-Content $nodes -Raw | ConvertFrom-Json
$agents = @($cfg.nodes.PSObject.Properties)
if ($agents | Where-Object { $_.Value.host -ne "127.0.0.1" }) {
    Write-Host "nodes.json holds other laptops' addresses. This demo is for ONE laptop: copy nodes.single_laptop.json to nodes.json."; exit 1
}
if (-not (Test-Docker)) {
    Write-Host "Starting Docker Desktop (up to 3 minutes) ..."
    $exe = @("$env:LOCALAPPDATA\Programs\DockerDesktop\Docker Desktop.exe", "$env:ProgramFiles\Docker\Docker\Docker Desktop.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $exe) { Write-Host "Docker Desktop not found. Start it by hand and run this again."; exit 1 }
    Start-Process $exe
    $end = (Get-Date).AddMinutes(3)
    while (-not (Test-Docker)) { if ((Get-Date) -gt $end) { Write-Host "Docker did not start."; exit 1 }; Start-Sleep 3 }
}
# this project's other two clusters must not compete for the CPU
cmd /c "docker compose -f `"$cluster\docker-compose.yml`" --profile replicas stop >nul 2>nul"
cmd /c "docker compose -f `"$cluster\docker-compose.scaling.yml`" --profile replicas stop >nul 2>nul"

# ---------- 2. laptops 1-3 ----------
$script:windows = @()
foreach ($a in $agents) { Open-Window "G064 $($a.Name) (node agent)" "python node_agent.py $($a.Name)" }
Write-Host "Waiting for the node agents ..."
foreach ($a in $agents) {
    $end = (Get-Date).AddMinutes(5)      # the very first start also builds the worker image
    while (-not (Test-Url "http://127.0.0.1:$($a.Value.agent_port)/health")) {
        if ((Get-Date) -gt $end) { Write-Host "$($a.Name) did not start - look in its window, then run stop_demo.ps1."; exit 1 }
        Start-Sleep 1
    }
    Write-Host "  $($a.Name) is up"
}

# ---------- 3. laptop 4: network check, then the live system ----------
Open-Window "G064 laptop 4 (agents + logs)" "python network_check.py; if (`$LASTEXITCODE -eq 0) { python live_system.py cluster rate=$Rate learn=off }"
$end = (Get-Date).AddMinutes(2)
while (-not (Test-Url $check)) {
    if ((Get-Date) -gt $end) { Write-Host "The live system did not start - look in the 'laptop 4' window, then run stop_demo.ps1."; exit 1 }
    Start-Sleep 1
}
Start-Process $url
Write-Host "Demo is running: $url    Stop it with:  powershell -ExecutionPolicy Bypass -File stop_demo.ps1"
