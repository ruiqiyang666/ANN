$ErrorActionPreference = 'Stop'
$Host.UI.RawUI.WindowTitle = 'Company Live Dashboard - SSH'
$dashboardUrl = 'http://127.0.0.1:18890/'
$sshExe = (Get-Command ssh.exe -ErrorAction Stop).Source
$sshLog = Join-Path ([System.IO.Path]::GetTempPath()) ('phase2-live-tunnel-' + $PID + '.log')
$guard = [System.Threading.Mutex]::new($false, 'Local\Phase2CompanyLiveDashboard18890')
$owned = $false
try {
    try { $owned = $guard.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $owned = $true }
    if (-not $owned) {
        Write-Host 'The company dashboard connection window is already open.'
        return
    }
    $sshOptions = @(
        '-N', '-T', '-o', 'StrictHostKeyChecking=yes', '-o', 'ExitOnForwardFailure=yes',
        '-o', 'ConnectTimeout=8', '-o', 'ConnectionAttempts=1', '-o', 'NumberOfPasswordPrompts=1',
        '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
        '-L', '127.0.0.1:18890:127.0.0.1:18790', '-E', $sshLog, '--', 'dell@100.124.199.14'
    )
    Write-Host "Company live dashboard: $dashboardUrl"
    Write-Host 'Keep this window open. If SSH asks for a password, enter it here.'
    $delay = 3
    while ($true) {
        if ([Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
            Where-Object { $_.Port -eq 18890 -and $_.Address.ToString() -in '0.0.0.0','127.0.0.1','::' }) {
            Write-Host 'Port 18890 is already in use. Leaving its connection in place.'
            break
        }
        [IO.File]::WriteAllText($sshLog, '')
        $started = [DateTime]::UtcNow
        Write-Host ("{0:T}  Connecting..." -f [DateTime]::Now)
        & $sshExe @sshOptions
        $code = $LASTEXITCODE
        $reason = [IO.File]::ReadAllText($sshLog).Trim()
        if ($reason) { Write-Host $reason }
        if ($code -eq 0) { break }
        if ($reason -match '(?i)permission denied|authentication failed|host key verification|identification has changed|address already in use|cannot listen|bad configuration') {
            Write-Host 'SSH stopped. Correct the reported issue, then reopen this launcher.'
            break
        }
        if (([DateTime]::UtcNow - $started).TotalSeconds -ge 60) { $delay = 3 }
        Write-Host "Connection interrupted. Retrying in $delay seconds."
        Start-Sleep -Seconds $delay
        $delay = [Math]::Min(15, $delay * 2)
    }
} finally {
    if ($owned) { $guard.ReleaseMutex() }
    $guard.Dispose()
}
