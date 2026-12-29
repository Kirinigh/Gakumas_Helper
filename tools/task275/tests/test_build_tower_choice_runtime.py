"""Run the Windows build entry with real Git patch application and a local Cargo stand-in."""

import os
import sys
import json
import shutil
import hashlib
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'build_tower_choice_runtime.ps1'
PATCHES = ('choice', 'live-state', 'stamina-search', 'previous-card', 'deck-first', 'pool-cost', 'move-shortage')
REVISION = 'a' * 40
POWERSHELL = shutil.which('pwsh') or shutil.which('powershell')
pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='Windows native build command')

RUN = r"""
$ErrorActionPreference = 'Stop'
$here = (Get-Location).Path
function Invoke-FixtureGit {
    if ($args -contains 'archive') {
        $archive = ($args | Where-Object { $_ -like '--output=*' }).Substring(9)
        Copy-Item -LiteralPath 'crate.zip' -Destination $archive
        $global:LASTEXITCODE = 0
    } elseif ($args -contains 'rev-parse' -and $args -contains 'HEAD') {
        $global:LASTEXITCODE = 0
        'a' * 40
    } else { & git.exe @args }
}
function Get-FixtureVisualStudio { $here }
function Invoke-FixtureBuild {
    $release = New-Item -ItemType Directory -Path (Join-Path $env:CARGO_TARGET_DIR 'release')
    $file = Join-Path $release.FullName 'gakumas_exam_rs.dll'
    @{ flags=$env:CARGO_ENCODED_RUSTFLAGS; original=$env:RUSTFLAGS; home=$env:CARGO_HOME; temp=$env:TEMP;
       args=($args -join ' ') } | ConvertTo-Json | Set-Content -LiteralPath $file -Encoding UTF8
    $global:LASTEXITCODE = [int]$env:BUILD_EXIT
}
Set-Alias -Name git -Value Invoke-FixtureGit
$finder = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
Set-Alias -Name $finder -Value Get-FixtureVisualStudio
$env:ComSpec = 'Invoke-FixtureBuild'
$options = @{ Python=$env:FIXTURE_PYTHON; HiroSource=$here }
if ($env:MODE -ne 'legacy') { $options.IsolatedOutput = Join-Path $here 'isolated output' }
if ($env:MODE -eq 'existing') { New-Item -ItemType Directory -Path $options.IsolatedOutput | Out-Null }
if ($env:MODE -eq 'runtime') { $options.IsolatedOutput = Join-Path $here '.local/task275-rust/runtime/other' }
$before = [Environment]::GetEnvironmentVariables()
$failed = $null
try { & './tools/task275/build_tower_choice_runtime.ps1' @options } catch { $failed = $_.Exception.Message }
if ($env:MODE -ne 'legacy') {
    foreach ($key in 'CARGO_HOME','CARGO_TARGET_DIR','RUSTC','PYO3_PYTHON','PATH','TEMP','TMP','TMPDIR',
                         'RUSTFLAGS','CARGO_ENCODED_RUSTFLAGS','GIT_CEILING_DIRECTORIES') {
        if ($before[$key] -cne [Environment]::GetEnvironmentVariable($key)) { throw "Environment changed: $key" }
    }
}
if ($env:MODE -in 'existing','runtime') {
    if (-not $failed) { throw 'Expected an independent directory' }
} elseif ($env:MODE -eq 'checksum') {
    if ($failed -notlike '*locked Cargo inputs*') { throw "Expected a locked input failure, got $failed" }
} elseif ($env:BUILD_EXIT -eq '1') {
    if ($failed -notlike '*offline Rust build failed*') { throw "Expected build failure, got $failed" }
} elseif ($failed) { throw $failed }
"""


@pytest.mark.parametrize('mode', ['plain', 'encoded', 'failure', 'legacy', 'existing', 'runtime', 'checksum'])
def test_tower_build_keeps_pinned_runtime_and_caller_flags(tmp_path, mode):
    # A nested Git worktree used to skip the deck-first diff silently.
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    tools = tmp_path / 'tools/task275'
    tools.mkdir(parents=True)
    shutil.copyfile(SCRIPT, tools / SCRIPT.name)
    # Use the exported helper, without a private checkout or a real compiler.
    helper = SCRIPT.parents[1] / 'deployment/isolated_cargo.py'
    dst = tools.parent / 'deployment'
    dst.mkdir()
    shutil.copyfile(helper, dst / helper.name)
    registry = tmp_path / '.local/task275-rust/cargo-home/registry'
    index = 'index.crates.io-0123456789abcdef'
    (registry / 'index' / index).mkdir(parents=True)
    (registry / 'index' / index / 'config.json').write_bytes(b'{}')
    archive = registry / 'cache' / index / 'sample-1.0.0.crate'
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b'changed' if mode == 'checksum' else b'locked')
    (archive.parent / 'unrelated-1.0.0.crate').write_bytes(b'not selected')
    (registry.parent / 'credentials.toml').write_bytes(b'not selected')
    pin = tmp_path / 'agent/production/paths.py'
    pin.parent.mkdir(parents=True)
    pin.write_text(f"REFERENCE_REVISION = '{REVISION}'\n")
    runtime = tmp_path / f'.local/task275-rust/runtime/{REVISION}/src/gakumas_exam_rs.pyd'
    runtime.parent.mkdir(parents=True)
    runtime.write_bytes(b'original')
    crate = tmp_path / 'vendor/gakumas-player/gakumas_exam_rs'
    (crate / 'src').mkdir(parents=True)
    (crate / 'Cargo.toml').touch()
    (crate / 'Cargo.lock').write_text(
        '[[package]]\nname = "sample"\nversion = "1.0.0"\n'
        'source = "registry+https://github.com/rust-lang/crates.io-index"\n'
        f'checksum = "{hashlib.sha256(b"locked").hexdigest()}"\n', encoding='utf-8',
    )
    (crate / 'src/effects.rs').write_bytes(b'0\n')
    with ZipFile(tmp_path / 'crate.zip', 'w') as archive:
        for name in ('Cargo.toml', 'Cargo.lock', 'src/effects.rs'):
            archive.write(crate / name, name)
    for i, patch in enumerate(PATCHES):
        header = 'diff --git a/src/effects.rs b/src/effects.rs\n' if patch == 'deck-first' else ''
        body = header + f'--- a/src/effects.rs\n+++ b/src/effects.rs\n@@ -1 +1 @@\n-{i}\n+{i + 1}\n'
        (tools / f'hiro-tower-{patch}.patch').write_text(body, newline='\n' if mode == 'legacy' else '\r\n')
    env = dict(os.environ, RUSTFLAGS='-C  debuginfo=0', MODE=mode, FIXTURE_PYTHON=sys.executable,
               BUILD_EXIT='1' if mode == 'failure' else '0')
    env.pop('CARGO_ENCODED_RUSTFLAGS', None)
    flags = ['-C', 'debuginfo=0']
    if mode == 'encoded':
        flags = ['--cfg', 'feature="with spaces"']
        env['CARGO_ENCODED_RUSTFLAGS'] = '\x1f'.join(flags)
    subprocess.run([POWERSHELL, '-NoProfile', '-NonInteractive', '-Command', RUN], cwd=tmp_path, env=env, check=True)
    output = tmp_path / 'isolated output'
    if mode == 'legacy':
        assert not output.exists()
        assert json.loads(runtime.read_bytes())['flags'] is None
        return
    assert runtime.read_bytes() == b'original'
    if mode in ('existing', 'runtime'):
        assert not (output / 'candidate').exists()
        assert not (tmp_path / '.local/task275-rust/runtime/other').exists()
        return
    assert (output / 'candidate/src/effects.rs').read_bytes() == b'7\n'
    module = output / runtime.name
    if mode == 'checksum':
        assert not module.exists() and not (output / 'target').exists()
        return
    if mode == 'failure':
        assert not module.exists()
        return
    record = json.loads(module.read_bytes())
    assert record['original'] == env['RUSTFLAGS']
    assert record['flags'].split('\x1f') == [*flags, f'--remap-path-prefix={output}=/gkh-build']
    assert Path(record['home']) == output / 'scratch/cargo-home'
    home = Path(record['home'])
    assert not (home / 'credentials.toml').exists()
    assert sorted(p.name for p in home.rglob("*.crate")) == ['sample-1.0.0.crate']
    assert (home / 'registry/cache' / index / 'sample-1.0.0.crate').read_bytes() == b'locked'
    assert Path(record['temp']) == output / 'scratch'
    assert '--release --offline --locked' in record['args']
