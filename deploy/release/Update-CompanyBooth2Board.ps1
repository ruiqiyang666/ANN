param(
    [ValidateSet('start','receive','rollback')][string]$Action='start',
    [switch]$WhenDashboardReturns,
    [switch]$CheckViewer
)
$ErrorActionPreference = 'Stop'
if ($WhenDashboardReturns) {
    $record = Join-Path $PSScriptRoot 'connection-wait.json'
    $manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'manifest.json') -Raw -Encoding utf8 | ConvertFrom-Json -AsHashtable
    $asset = 'static/js/components/booth2_view.js'
    $before = $manifest.baselines['company-booth2-display-20261211'][$asset]
    $after = $manifest.after[$asset]
    $handler = [Net.Http.HttpClientHandler]::new()
    $handler.UseProxy = $false
    $client = [Net.Http.HttpClient]::new($handler)
    $client.Timeout = [TimeSpan]::FromSeconds(5)
    function Set-ConnectionStage($stage, $processId) {
        @{stage=$stage; at=[DateTimeOffset]::Now.ToString('o'); pid=$processId} |
            ConvertTo-Json | Set-Content -LiteralPath $record -Encoding utf8
    }
    try {
        Set-ConnectionStage 'waiting_for_company_dashboard' $PID
        while ($true) {
            if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'verification.json')) {
                Set-ConnectionStage 'release_already_verified' $PID
                return
            }
            try { $bytes = $client.GetByteArrayAsync("http://127.0.0.1:18890/$asset").GetAwaiter().GetResult() }
            catch { Start-Sleep -Seconds 8; continue }
            $digest = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
            if ($digest -notin @($before,$after)) { Set-ConnectionStage 'company_asset_differs_from_baseline' $PID; return }
            $nextAction = if ($digest -eq $after) { 'receive' } else { 'start' }
            $shellPath = (Get-Process -Id $PID).Path
            $prompt = Start-Process -FilePath $shellPath -ArgumentList @('-NoLogo','-NoProfile','-NoExit','-File',('"' + $PSCommandPath + '"'),'-Action',$nextAction,'-CheckViewer') -WorkingDirectory $PSScriptRoot -WindowStyle Normal -PassThru
            Set-ConnectionStage 'interactive_update_window_opened' $prompt.Id
            return
        }
    } finally { $client.Dispose() }
}
$Host.UI.RawUI.WindowTitle = 'Company Booth2 Board Update - SSH'
Write-Host 'Booth2 field display update. Enter SSH, sudo and dashboard verification credentials only at the terminal prompts.'
if ($Action -eq 'start') {
    & python.exe -B -X utf8 (Join-Path $PSScriptRoot 'release_console.py')
    if ($LASTEXITCODE -eq 0 -and $CheckViewer) {
        & python.exe -B -X utf8 (Join-Path $PSScriptRoot 'verify_delivery.py') --deployed
    }
    exit $LASTEXITCODE
}
& python.exe -B -X utf8 (Join-Path $PSScriptRoot 'deploy_client.py') $Action
if ($LASTEXITCODE -ne 0) { Write-Host "Release client exit code $LASTEXITCODE" -ForegroundColor Yellow; exit $LASTEXITCODE }
if ($Action -ne 'rollback') {
    & python.exe -B -X utf8 (Join-Path $PSScriptRoot 'verify_delivery.py') --deployed
    exit $LASTEXITCODE
}
