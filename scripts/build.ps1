#!/usr/bin/env pwsh
# One-command Windows build: locate VS via vswhere, import vcvars64 env,
# configure a preset, build named targets with a jobs cap.
#
# Examples:
#   scripts\build.ps1                                  # sm89 configure + seppia only
#   scripts\build.ps1 -Targets seppia_serve            # one library
#   scripts\build.ps1 -ConfigurePreset sm89 -BuildPreset sm89 -AllTargets
param(
    [string]$ConfigurePreset = "sm89",
    [string]$BuildPreset = "sm89-seppia",
    [string[]]$Targets = @(),
    [int]$Jobs = 16,
    [switch]$ConfigureOnly,
    [switch]$AllTargets
)
$ErrorActionPreference = "Stop"

$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vcvars = $null
if (Test-Path $vswhere) {
    $vsPath = & $vswhere -latest -products * `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath
    if ($vsPath) {
        $candidate = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path $candidate) { $vcvars = $candidate }
    }
}
if (-not $vcvars) {
    $vcvars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
}
if (-not (Test-Path $vcvars)) {
    throw "vcvars64.bat not found; install Visual Studio with the C++ workload"
}

$env:PATH = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.venv\Scripts;$env:PATH"
if (-not $env:CCACHE_DIR) { $env:CCACHE_DIR = Join-Path $env:LOCALAPPDATA "ccache" }
if (-not $env:CCACHE_MAXSIZE) { $env:CCACHE_MAXSIZE = "50G" }

$steps = @("cmake --preset $ConfigurePreset")
if (-not $ConfigureOnly) {
    $build = "cmake --build --preset $BuildPreset -j $Jobs"
    if (-not $AllTargets -and $Targets.Count -gt 0) {
        $build += " --target " + ($Targets -join " ")
    }
    $steps += $build
}
$cmdline = '"' + $vcvars + '" >nul 2>&1 && ' + ($steps -join " && ")
Write-Host "build.ps1: $cmdline"
& cmd.exe /c $cmdline
if ($LASTEXITCODE -ne 0) { throw "build failed (exit $LASTEXITCODE)" }
Write-Host "build.ps1: OK"
