<#
.SYNOPSIS
Profile-guided build of vodka.exe for this machine (Zen 5, -C target-cpu=znver5).

.DESCRIPTION
Two stages:

  1. .\scripts\pgo.ps1 instrument [-InstallDir <folder with vodka.exe>]
     Builds an instrumented vodka.exe (target\pgo-gen). With -InstallDir it is
     copied over that folder's vodka.exe (the original kept as vodka.exe.pre-pgo).
     Play 5-15 minutes of the heaviest scenes (city, driving, crowds): that is
     what the compiler will optimise for. The build runs slower than usual and
     writes its counters every 15 s to target\pgo\raw.

  2. .\scripts\pgo.ps1 optimize [-InstallDir <folder>]
     Merges the counters and builds the optimised vodka.exe (target\pgo-use),
     with code layout, inlining and register allocation from the run. With
     -InstallDir it is copied there (replacing the instrumented one).

  .\scripts\pgo.ps1 restore -InstallDir <folder> puts vodka.exe.pre-pgo back.

A profile is for the source it was taken from: after changing hot code, take
a new one (stale profiles are used where functions still match, the rest is
optimised as without one).
#>
param(
    [Parameter(Mandatory)][ValidateSet('instrument', 'optimize', 'restore')][string]$Stage,
    [string]$InstallDir,
    [string]$Cpu = 'znver5'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$pgo = Join-Path $repo 'target\pgo'
$raw = Join-Path $pgo 'raw'
$merged = Join-Path $pgo 'vodka.profdata'

function Install-Exe([string]$exe) {
    if (-not $InstallDir) { return }
    $dest = Join-Path $InstallDir 'vodka.exe'
    $backup = Join-Path $InstallDir 'vodka.exe.pre-pgo'
    if ((Test-Path -LiteralPath $dest) -and -not (Test-Path -LiteralPath $backup)) {
        Copy-Item -LiteralPath $dest -Destination $backup
        Write-Host "kept the original as $backup"
    }
    Copy-Item -LiteralPath $exe -Destination $dest -Force
    Write-Host "installed $exe -> $dest"
    # The exe reads its shader replacements from shader-replace beside it:
    # they must be this source's (build.rs writes them to target\shader-replace).
    $shaders = Join-Path $repo 'target\shader-replace'
    $destShaders = Join-Path $InstallDir 'shader-replace'
    $backupShaders = Join-Path $InstallDir 'shader-replace.pre-pgo'
    if (Test-Path -LiteralPath $shaders) {
        if ((Test-Path -LiteralPath $destShaders) -and -not (Test-Path -LiteralPath $backupShaders)) {
            Move-Item -LiteralPath $destShaders -Destination $backupShaders
            Write-Host "kept the original shader replacements as $backupShaders"
        } elseif (Test-Path -LiteralPath $destShaders) {
            Remove-Item -LiteralPath $destShaders -Recurse -Force
        }
        Copy-Item -LiteralPath $shaders -Destination $destShaders -Recurse
        Write-Host "installed shader replacements -> $destShaders"
    }
}

function Invoke-Cargo([string]$targetDir, [string]$rustflags) {
    $saved = @{ RUSTFLAGS = $env:RUSTFLAGS; CARGO_TARGET_DIR = $env:CARGO_TARGET_DIR; CARGO_ENCODED_RUSTFLAGS = $env:CARGO_ENCODED_RUSTFLAGS; VODKA_PGO_DIR = $env:VODKA_PGO_DIR }
    try {
        $env:RUSTFLAGS = $rustflags
        # Where the training build writes its counters (main.rs `pgo_flush`).
        $env:VODKA_PGO_DIR = $raw -replace '\\', '/'
        $env:CARGO_TARGET_DIR = $targetDir
        Remove-Item Env:CARGO_ENCODED_RUSTFLAGS -ErrorAction SilentlyContinue
        Push-Location $repo
        try {
            & cargo build --release --locked -p larp
            if ($LASTEXITCODE -ne 0) { throw "cargo build failed ($LASTEXITCODE)" }
        } finally { Pop-Location }
    } finally {
        foreach ($k in $saved.Keys) {
            if ($null -eq $saved[$k]) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
            else { Set-Item "Env:$k" $saved[$k] }
        }
    }
    Join-Path $targetDir 'release\vodka.exe'
}

switch ($Stage) {
    'instrument' {
        New-Item -ItemType Directory -Force -Path $raw | Out-Null
        # Earlier sessions' counters are kept aside, not merged into the new profile.
        $old = @(Get-ChildItem -LiteralPath $raw -Filter 'vodka-*.profraw' -ErrorAction SilentlyContinue)
        if ($old.Count -gt 0) {
            $aside = Join-Path $pgo ('old-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
            New-Item -ItemType Directory -Force -Path $aside | Out-Null
            $old | Move-Item -Destination $aside
            Write-Host "moved $($old.Count) earlier profiles to $aside"
        }
        # (Forward slashes: the runtime takes the path as given.)
        $rawArg = $raw -replace '\\', '/'
        $exe = Invoke-Cargo (Join-Path $repo 'target\pgo-gen') "-C target-cpu=$Cpu -C profile-generate=$rawArg --cfg vodka_pgo"
        # The build scripts are instrumented too and write profiles under the
        # runtime's default names as they run: only the game's count.
        Get-ChildItem -LiteralPath $raw -Filter 'default_*.profraw' -ErrorAction SilentlyContinue | Remove-Item
        Install-Exe $exe
        Write-Host ''
        Write-Host "Instrumented build: $exe"
        Write-Host 'Now play the heaviest scenes for 5-15 minutes, quit, then run: .\scripts\pgo.ps1 optimize'
    }
    'optimize' {
        $sysroot = (& rustc --print sysroot).Trim()
        $profdata = Get-ChildItem -Path (Join-Path $sysroot 'lib\rustlib') -Recurse -Filter 'llvm-profdata.exe' | Select-Object -First 1
        if (-not $profdata) {
            & rustup component add llvm-tools
            $profdata = Get-ChildItem -Path (Join-Path $sysroot 'lib\rustlib') -Recurse -Filter 'llvm-profdata.exe' | Select-Object -First 1
        }
        if (-not $profdata) { throw 'llvm-profdata not found (rustup component add llvm-tools)' }
        $files = @(Get-ChildItem -LiteralPath $raw -Filter 'vodka-*.profraw' -ErrorAction SilentlyContinue)
        if ($files.Count -eq 0) { throw "no profiles in ${raw}: run the instrumented build first" }
        # (A file cut short as the game ended is skipped: its pair is whole.)
        & $profdata.FullName merge --failure-mode=all -o $merged @($files | ForEach-Object FullName)
        if ($LASTEXITCODE -ne 0) { throw 'llvm-profdata merge failed' }
        $mergedArg = $merged -replace '\\', '/'
        $exe = Invoke-Cargo (Join-Path $repo 'target\pgo-use') "-C target-cpu=$Cpu -C profile-use=$mergedArg -C llvm-args=-pgo-warn-mismatch=false"
        Install-Exe $exe
        Write-Host ''
        Write-Host "Optimised build: $exe"
    }
    'restore' {
        if (-not $InstallDir) { throw '-InstallDir is required' }
        $backup = Join-Path $InstallDir 'vodka.exe.pre-pgo'
        Move-Item -LiteralPath $backup -Destination (Join-Path $InstallDir 'vodka.exe') -Force
        $backupShaders = Join-Path $InstallDir 'shader-replace.pre-pgo'
        if (Test-Path -LiteralPath $backupShaders) {
            $destShaders = Join-Path $InstallDir 'shader-replace'
            if (Test-Path -LiteralPath $destShaders) { Remove-Item -LiteralPath $destShaders -Recurse -Force }
            Move-Item -LiteralPath $backupShaders -Destination $destShaders
        }
        Write-Host 'restored the original vodka.exe'
    }
}
