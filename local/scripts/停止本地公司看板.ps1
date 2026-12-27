$ErrorActionPreference = 'Stop'
$localRoot = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $localRoot 'server.pid'
if (-not (Test-Path -LiteralPath $pidFile)) { Write-Host 'No local dashboard PID file found.'; exit }
$taskPid = [int](Get-Content -LiteralPath $pidFile)
$process = Get-CimInstance Win32_Process -Filter "ProcessId=$taskPid"
if (-not $process) { Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue; Write-Host 'Local dashboard is already stopped.'; exit }
$expected = Join-Path $localRoot 'local_server.py'
if (-not $process.CommandLine.Contains($expected)) { throw 'PID was reused by another process; refusing to stop.' }
Stop-Process -Id $taskPid
Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue
Write-Host 'Local testing dashboard stopped.'
