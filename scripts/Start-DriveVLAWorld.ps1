[CmdletBinding()]
param(
    [ValidateRange(1, 65535)][int]$Port = 8420,
    [string]$Python = $(if ($env:DVW_PYTHON) { $env:DVW_PYTHON } else { 'python' })
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$frontendRoot = Join-Path $root 'frontend'

function Get-Executable([string]$Name) {
    $command = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -eq $command) { throw "Required command '$Name' was not found on PATH." }
    return $command.Source
}

function Assert-TcpPortAvailable([int]$TargetPort) {
    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $task = $client.ConnectAsync('127.0.0.1', $TargetPort)
        if ($task.Wait(500) -and $task.Status -eq [System.Threading.Tasks.TaskStatus]::RanToCompletion) {
            throw "Port $TargetPort is already in use. Stop the owner before starting DriveVLA-World."
        }
    } finally {
        $client.Dispose()
    }
}

$python = if (Test-Path -LiteralPath $Python -PathType Leaf) { [IO.Path]::GetFullPath($Python) } else { Get-Executable $Python }
$env:PYTHONPATH = if ($env:PYTHONPATH) { "src$([IO.Path]::PathSeparator)$env:PYTHONPATH" } else { 'src' }

Push-Location $root
try {
    & $python -c "import drive_vla_world.api, fastapi, uvicorn; print('imports ok')" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'drive_vla_world.api, fastapi, and uvicorn must be importable before start.' }

    $dist = Join-Path $frontendRoot 'dist'
    if (-not (Test-Path -LiteralPath (Join-Path $dist 'index.html') -PathType Leaf)) {
        $npm = Get-Executable 'npm'
        Push-Location $frontendRoot
        try {
            if (-not (Test-Path -LiteralPath (Join-Path $frontendRoot 'node_modules') -PathType Container)) {
                & $npm install --no-audit --no-fund
                if ($LASTEXITCODE -ne 0) { throw 'npm install failed.' }
            }
            & $npm run build
            if ($LASTEXITCODE -ne 0) { throw 'frontend build failed.' }
        } finally { Pop-Location }
    }

    Assert-TcpPortAvailable $Port
    $runtime = Join-Path $root 'runtime'
    New-Item -ItemType Directory -Force -Path $runtime | Out-Null
    $instanceId = [guid]::NewGuid().ToString('N').Substring(0, 12)

    $arguments = @('-m', 'uvicorn', 'drive_vla_world.api:asgi', '--host', '127.0.0.1', '--port', "$Port")
    $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -PassThru -WindowStyle Hidden
    try {
        $process.Refresh()
        $deadline = [datetime]::UtcNow.AddSeconds(30)
        $healthy = $false
        while ([datetime]::UtcNow -lt $deadline) {
            if ($process.HasExited) { throw "Workbench process exited during startup with code $($process.ExitCode)." }
            try {
                $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -Method Get -TimeoutSec 2
                if ($health.status -eq 'ok') { $healthy = $true; break }
            } catch { Start-Sleep -Milliseconds 300 }
        }
        if (-not $healthy) { throw 'Workbench health check did not pass within 30 seconds.' }

        $process.Refresh()
        $record = @{
            workbench = @{
                pid             = $process.Id
                role            = 'workbench'
                port            = $Port
                instance_id     = $instanceId
                executable_path = [IO.Path]::GetFullPath($process.Path)
                start_time_utc  = $process.StartTime.ToUniversalTime().ToString('o')
            }
        }
        $pidFile = Join-Path $runtime 'processes.json'
        [IO.File]::WriteAllText($pidFile, ($record | ConvertTo-Json -Depth 4))
        Write-Host "Workbench healthy on http://127.0.0.1:$Port/ (PID $($process.Id), instance $instanceId)."
    } catch {
        if (-not $process.HasExited) { Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue }
        throw
    }
} finally {
    Pop-Location
}
