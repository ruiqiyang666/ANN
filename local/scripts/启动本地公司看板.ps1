param(
    [switch]$NoBrowser,
    [ValidateSet('mock', 'replay')][string]$Mode = 'mock',
    [int]$Port = 18925
)
$ErrorActionPreference = 'Stop'
$localRoot = Split-Path -Parent $PSScriptRoot
$taskUrl = "http://127.0.0.1:$Port/"
$health = $null
try { $health = Invoke-RestMethod ($taskUrl + 'api/health') -TimeoutSec 2 } catch {}
if (-not $health) {
    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
        throw "Port $Port is already in use by another process."
    }
    $python = (Get-Command python -ErrorAction Stop).Source
    $env:PHASE2_LOCAL_MODE = $Mode
    $env:PHASE2_LOCAL_PORT = "$Port"
    $serverScript = Join-Path $localRoot 'local_server.py'
    $process = Start-Process -FilePath $python -ArgumentList @('-B', '-X', 'utf8', ('"' + $serverScript + '"')) `
        -WorkingDirectory $localRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $localRoot 'server.stdout.log') `
        -RedirectStandardError (Join-Path $localRoot 'server.stderr.log')
    $process.Id | Set-Content (Join-Path $localRoot 'server.pid')
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        Start-Sleep -Seconds 1
        try { $health = Invoke-RestMethod ($taskUrl + 'api/health') -TimeoutSec 2; break } catch {}
        if ($process.HasExited) { throw ('Start failed. Check: ' + (Join-Path $localRoot 'server.stderr.log')) }
    }
    if (-not $health) { throw 'Server did not become ready in time. Check server.stderr.log.' }
}
Write-Host ("Local testing dashboard: $taskUrl (mode=$($health.mode))")
if (-not $NoBrowser) { Start-Process $taskUrl }
