param(
    [string] $HiroSource,
    [string] $ToolchainRoot,
    [string] $Python,
    # A new, private build directory. Never replace the running engine in this mode.
    [ValidateNotNullOrEmpty()] [string] $IsolatedOutput
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$base = Join-Path $repo '.local/task275-rust'
if (-not $Python) { $Python = Join-Path $repo '.venv/Scripts/python.exe' }
$pin = Select-String -Path (Join-Path $repo 'agent/production/paths.py') -Pattern "^REFERENCE_REVISION = '([0-9a-f]{40})'$"
if (-not $pin) { throw 'The project Hiro revision is missing.' }
$revision = $pin.Matches[0].Groups[1].Value
if (-not $HiroSource) { $HiroSource = Join-Path $base "hiro-gakumas-hero-$revision" }
if (-not $ToolchainRoot) { $ToolchainRoot = $base }
$sourceRevision = git -C $HiroSource rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $sourceRevision -ne $revision) {
    throw "Use the pinned Hiro source checkout $revision."
}
$source = Join-Path $HiroSource 'vendor/gakumas-player/gakumas_exam_rs'
$relative = ".local/task275-rust/choice-build-$($revision.Substring(0, 8))"
$build = Join-Path $repo $relative
$patches = 'hiro-tower-choice.patch', 'hiro-tower-live-state.patch', 'hiro-tower-stamina-search.patch',
    'hiro-tower-previous-card.patch', 'hiro-tower-deck-first.patch', 'hiro-tower-pool-cost.patch',
    'hiro-tower-move-shortage.patch'

$patchRoot = $repo
if ($IsolatedOutput) {
    $destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($IsolatedOutput)
    $runtimeRoot = Join-Path $base 'runtime'
    if ($destination -notlike 'C:\*' -or $destination -eq $runtimeRoot -or
        $destination.StartsWith("$runtimeRoot\", [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Choose a new directory on C: outside the runtime.'
    }
    $IsolatedOutput = (New-Item -ItemType Directory -Path $destination).FullName
    $scratch = (New-Item -ItemType Directory -Path (Join-Path $IsolatedOutput 'scratch')).FullName
    $build = Join-Path $IsolatedOutput 'candidate'
    $patchRoot = $build
    # Export the pinned tree without checkout line-ending conversion or an old target/.
    $archive = Join-Path $scratch 'crate.zip'
    git -C $HiroSource -c core.autocrlf=false archive --format=zip --output=$archive "${revision}:vendor/gakumas-player/gakumas_exam_rs"
    if ($LASTEXITCODE -ne 0) { throw 'Could not export the pinned exam crate.' }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($archive, $build)
} elseif (-not (Test-Path -LiteralPath (Join-Path $build 'Cargo.toml'))) {
    Copy-Item -LiteralPath $source -Destination $build -Recurse
}

Push-Location -LiteralPath $patchRoot
try {
    if ($IsolatedOutput) {
        # In a nested directory Git can silently skip a diff --git patch outside
        # its detected worktree prefix, even with --no-index.
        $ceiling = $env:GIT_CEILING_DIRECTORIES
        $env:GIT_CEILING_DIRECTORIES = $IsolatedOutput
    }
    foreach ($name in $patches) {
        $patch = Join-Path $PSScriptRoot $name
        if ($IsolatedOutput) {
            # Existing worktrees may predate the LF attributes on the patches.
            $lf = Join-Path $scratch $name
            [IO.File]::WriteAllText($lf, [IO.File]::ReadAllText($patch).Replace("`r`n", "`n"), [Text.UTF8Encoding]::new($false))
            git -c core.autocrlf=false apply --no-index --whitespace=error -- $lf
            if ($LASTEXITCODE -ne 0) { throw "$name did not apply to the pinned source." }
            continue
        }
        git -c core.autocrlf=false apply --reverse --check --directory=$relative -- $patch 2>$null
        if ($LASTEXITCODE -ne 0) {
            git -c core.autocrlf=false apply --check --directory=$relative -- $patch
            if ($LASTEXITCODE -ne 0) { throw "The pinned source does not match $name." }
            git -c core.autocrlf=false apply --directory=$relative -- $patch
            if ($LASTEXITCODE -ne 0) { throw "$name did not apply." }
        }
    }
} finally {
    if ($IsolatedOutput) { $env:GIT_CEILING_DIRECTORIES = $ceiling }
    Pop-Location
}

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'The MSVC x64 build tools are required.' }
$setup = Join-Path $vs 'VC/Auxiliary/Build/vcvars64.bat'
$toolchain = Join-Path $ToolchainRoot 'toolchain/bin'
$cargo = Join-Path $toolchain 'cargo.exe'
$manifest = Join-Path $build 'Cargo.toml'
$environment = @{
    CARGO_HOME = Join-Path $ToolchainRoot 'cargo-home'
    CARGO_TARGET_DIR = Join-Path $build 'target'
    RUSTC = Join-Path $toolchain 'rustc.exe'
    PYO3_PYTHON = (Resolve-Path -LiteralPath $Python).Path
    PATH = "$toolchain;$env:PATH"
}
if ($IsolatedOutput) {
    $prepare = Join-Path $repo 'tools/deployment/isolated_cargo.py'
    & $environment.PYO3_PYTHON -I -B -X utf8 $prepare --toolchain $ToolchainRoot --scratch $scratch --manifest $manifest
    if ($LASTEXITCODE -ne 0) { throw 'Could not prepare the locked Cargo inputs.' }
    $environment.CARGO_HOME = Join-Path $scratch 'cargo-home'
    $environment.CARGO_TARGET_DIR = Join-Path $IsolatedOutput 'target'
    $environment.TEMP = $environment.TMP = $environment.TMPDIR = $scratch
    # Cargo gives encoded flags precedence. Add one argument even for a path with spaces.
    $flags = $env:CARGO_ENCODED_RUSTFLAGS
    if ($null -eq $flags -and $env:RUSTFLAGS) {
        $flags = ($env:RUSTFLAGS.Trim() -split ' +') -join [char]31
    }
    $mapping = "--remap-path-prefix=$IsolatedOutput=/gkh-build"
    $environment.CARGO_ENCODED_RUSTFLAGS = if ($flags) { $flags + [char]31 + $mapping } else { $mapping }
}
$command = 'call "{0}" && "{1}" build --manifest-path "{2}" --release --offline --locked' -f $setup,$cargo,$manifest
$previous = @{}
try {
    foreach ($key in $environment.Keys) {
        if ($IsolatedOutput) {
            $previous[$key] = [Environment]::GetEnvironmentVariable($key)
            # Empty encoded flags would shadow RUSTFLAGS in the next Cargo invocation.
            if ($null -eq $previous[$key]) { $previous[$key] = [NullString]::Value }
        }
        [Environment]::SetEnvironmentVariable($key, $environment[$key])
    }
    & $env:ComSpec /d /c $command
    if ($LASTEXITCODE -ne 0) { throw 'The offline Rust build failed.' }
} finally {
    foreach ($key in $previous.Keys) { [Environment]::SetEnvironmentVariable($key, $previous[$key]) }
}
if ($IsolatedOutput) {
    $artifact = Join-Path $IsolatedOutput 'gakumas_exam_rs.pyd'
} else {
    $runtimeSource = Join-Path $base "runtime/$revision/src"
    if (-not (Test-Path -LiteralPath $runtimeSource -PathType Container)) {
        throw "The pinned Tower runtime directory is missing: $runtimeSource"
    }
    $artifact = Join-Path $runtimeSource 'gakumas_exam_rs.pyd'
}
Copy-Item -LiteralPath (Join-Path $environment.CARGO_TARGET_DIR 'release/gakumas_exam_rs.dll') -Destination $artifact
Get-FileHash -LiteralPath $artifact -Algorithm SHA256
