[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $root 'runtime' | Join-Path -ChildPath 'processes.json'

if (-not (Test-Path -LiteralPath $pidFile -PathType Leaf)) {
    Write-Host 'No DriveVLA-World PID file found.'
    exit 0
}

$processes = Get-Content -Raw -LiteralPath $pidFile | ConvertFrom-Json
$record = $processes.workbench
$canRemovePidFile = $true

if ($null -eq $record) {
    Write-Warning 'PID file is missing the workbench record.'
    $canRemovePidFile = $false
} elseif (
    $record.role -ne 'workbench' -or
    [string]$record.port -notmatch '^\d+$' -or [int]$record.port -lt 1 -or [int]$record.port -gt 65535 -or
    [string]::IsNullOrWhiteSpace($record.executable_path) -or
    [string]::IsNullOrWhiteSpace($record.start_time_utc) -or
    [string]::IsNullOrWhiteSpace([string]$record.instance_id)
) {
    Write-Warning 'Refusing to stop workbench: PID record is incomplete or has an invalid fixed role/port.'
    $canRemovePidFile = $false
} else {
    $process = Get-Process -Id $record.pid -ErrorAction SilentlyContinue
    if ($null -ne $process) {
        try {
            $actualPath = [IO.Path]::GetFullPath($process.Path)
            $expectedPath = [IO.Path]::GetFullPath([string]$record.executable_path)
            $actualStart = $process.StartTime.ToUniversalTime()
            $expectedStart = ([datetimeoffset]::Parse([string]$record.start_time_utc)).UtcDateTime
        } catch {
            Write-Warning "Refusing to stop PID $($record.pid): process identity could not be read."
            $canRemovePidFile = $false
            $process = $null
        }
        if ($null -ne $process) {
            if ($actualPath -ine $expectedPath -or $actualStart -ne $expectedStart) {
                Write-Warning "Refusing to stop PID $($record.pid): executable path or UTC start time does not exactly match the PID record."
                $canRemovePidFile = $false
            } else {
                Stop-Process -Id $process.Id -ErrorAction Stop
                $deadline = [datetime]::UtcNow.AddSeconds(5)
                while ($null -ne (Get-Process -Id $process.Id -ErrorAction SilentlyContinue) -and [datetime]::UtcNow -lt $deadline) { Start-Sleep -Milliseconds 100 }
                if ($null -ne (Get-Process -Id $process.Id -ErrorAction SilentlyContinue)) { throw "PID $($process.Id) did not exit after the stop request." }
                Write-Host "Stopped workbench PID $($process.Id) (instance $([string]$record.instance_id))."
            }
        }
    } else {
        Write-Host 'Recorded workbench process is no longer running.'
    }
}

if ($canRemovePidFile) {
    Remove-Item -LiteralPath $pidFile -Force
} else {
    throw 'The PID record could not be safely matched; PID file was retained.'
}
