[CmdletBinding()]
param(
    [ValidateRange(1, 65535)][int]$Port = 8420,
    [string]$Python = $(if ($env:DVW_PYTHON) { $env:DVW_PYTHON } else { 'python' }),
    [switch]$SkipFrontend,
    [switch]$SkipWheel
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = if (Test-Path -LiteralPath $Python -PathType Leaf) { [IO.Path]::GetFullPath($Python) } else { (Get-Command $Python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source }
if (-not $python) { throw "python executable '$Python' was not found." }
$env:PYTHONPATH = "src"

function Assert-Step([string]$Name, [scriptblock]$Step) {
    Write-Host "== $Name"
    & $Step
    if ($LASTEXITCODE -ne 0) { throw "$Name failed." }
}

Push-Location $root
try {
    Assert-Step 'Python full test suite' { $env:PYTHONPATH = 'src'; & $python -m pytest tests -q -p no:cacheprovider --basetemp (Join-Path $env:TEMP 'dvw-verify-pytest') }

    if (-not $SkipFrontend) {
        $npm = (Get-Command npm -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
        if (-not $npm) { throw 'npm was not found on PATH.' }
        Push-Location (Join-Path $root 'frontend')
        try {
            Assert-Step 'Frontend Vitest' { & $npm test }
            Assert-Step 'Frontend production build' { & $npm run build }
        } finally { Pop-Location }
    }

    Assert-Step 'Backend/API security tests (tests/api)' { $env:PYTHONPATH = 'src'; & $python -m pytest tests/api -q -p no:cacheprovider --basetemp (Join-Path $env:TEMP 'dvw-verify-api') }

    Assert-Step 'Start -> health -> stop smoke' {
        & (Join-Path $PSScriptRoot 'Start-DriveVLAWorld.ps1') -Port $Port -Python $python
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -Method Get -TimeoutSec 5
            if ($health.status -ne 'ok') { throw 'health endpoint did not report ok.' }
            $experiments = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/experiments" -Method Get -TimeoutSec 5
            Write-Host "health ok; $($experiments.Count) experiment(s) visible."
            $index = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/" -Method Get -TimeoutSec 5 -UseBasicParsing
            if (-not ($index.Content -match '<div id="app">')) { throw 'workbench index page was not served.' }
        } finally {
            & (Join-Path $PSScriptRoot 'Stop-DriveVLAWorld.ps1')
        }
    }

    if (-not $SkipWheel) {
        Assert-Step 'Wheel build + CLI smoke' {
            $wheelDir = Join-Path $env:TEMP 'dvw-verify-wheel'
            New-Item -ItemType Directory -Force -Path $wheelDir | Out-Null
            & $python -m pip wheel . --no-deps --no-build-isolation -w $wheelDir --quiet
            if ($LASTEXITCODE -ne 0) { throw 'wheel build failed.' }
            $wheel = Get-ChildItem $wheelDir -Filter 'drive_vla_world-*.whl' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
            if ($null -eq $wheel) { throw 'wheel artifact was not produced.' }
            Write-Host "built wheel: $($wheel.Name)"
            & $python -m drive_vla_world.cli smoke --output (Join-Path $env:TEMP 'dvw-verify-smoke') --steps 2 --seed 7
        }
    }

    Write-Host 'VERIFY OK'
} finally {
    Pop-Location
}
