"""The stand-alone input must retain game rules and data without upstream entry points."""

import json
from pathlib import Path

import pytest

from tools.task275 import live_core_runtime as projected


@pytest.mark.parametrize('path', (
    'src/hiro/runtime/loop.py', 'src/hiro/vision/pages.py', 'src/hiro/vision/pages.pyc',
    'src/hiro/defaults/activate.ps1', 'assets/pack/training.py', 'tools/daily.cmd',
    'vendor/gakumas-player/run.py', 'src/hiro/devices/driver.dll', 'src/hiro/brain/download.json',
    'assets/pack/icons/pitem/other.library',
))
def test_excludes_application_source_and_launchers(path):
    assert projected.destination(path) is None


def _pinned_source(root, monkeypatch, *, omit=None):
    names = {
        *projected.master.master_paths(projected.art.MASTER), projected.NATIVE, 'tower_bindings.json',
        'src/hiro/defaults/schedule_templates.json', 'src/hiro/vision/layout_default.json',
        'src/hiro/vision/selector.png', 'src/hiro/runtime/loop.py', 'assets/pack/vision.npz',
        'assets/pack/icons/pitem/index.json', 'assets/pack/icons/pitem/pitem.library',
        'vendor/gakumas-player/gakumas_exam/enums.json', 'vendor/gakumas-player/gakumas_exam/status_classes.json',
        'vendor/gakumas-player/gakumas_exam/effect_target_types.json', 'vendor/gakumas-player/gakumas_exam/battle.py',
        'vendor/gakumas-player/gakumas_produce/produce.py', 'LICENSE', 'LICENSE.GPL-3.0',
    }
    names.discard(omit)
    manifest = root / projected.master.RUNTIME_MANIFEST
    for name in names:
        part = root / name
        part.parent.mkdir(exist_ok=True, parents=True)
        part.write_bytes(name.encode())
    manifest.write_text(json.dumps({
        'source_revisions': {'master': projected.art.MASTER, 'hiro': projected.art.HIRO_REVISION},
        'files': {name: projected.art.digest(root / name) for name in names},
    }), encoding='utf-8')
    monkeypatch.setattr(projected.art, 'HIRO_SOURCE_SHA', projected.art.digest(manifest))
    monkeypatch.setattr(projected.art, 'HIRO_SHA', projected.art.HIRO_SOURCE_SHA)
    return root


@pytest.mark.parametrize('new_module', (True, False))
def test_projection_keeps_the_paired_rules_and_remaps_only_data(tmp_path, monkeypatch, new_module):
    source = _pinned_source(tmp_path / 'reference', monkeypatch)
    before = {p.relative_to(source): p.read_bytes() for p in source.rglob('*') if p.is_file()}
    alternate = tmp_path / 'alternate.pyd'
    alternate.write_bytes(b'isolated native build')
    options = dict(native=alternate, expected_native=projected.art.digest(alternate)) if new_module else {}
    out = tmp_path / 'input'
    report = projected.project(source, out, **options)
    _, master, files = projected.master._manifest(out, report['candidate'])
    projected.master._check_inventory(out, master | files)
    assert report['rules'] == 2
    assert not (out / 'src/hiro').exists()
    assert (out / 'data/production/vision/selector.png').read_bytes() == b'src/hiro/vision/selector.png'
    assert (out / projected.NATIVE).read_bytes() == (alternate if new_module else source / projected.NATIVE).read_bytes()
    for name in ('LICENSE', 'LICENSE.GPL-3.0', 'assets/pack/vision.npz', 'vendor/gakumas-player/gakumas_exam/enums.json',
                 'assets/pack/icons/pitem/index.json', 'assets/pack/icons/pitem/pitem.library'):
        assert name in files
        assert (out / name).read_bytes() == before[Path(name)]
    assert before == {p.relative_to(source): p.read_bytes() for p in source.rglob('*') if p.is_file()}
    with pytest.raises(FileExistsError):
        projected.project(source, out)


@pytest.mark.parametrize('missing', (
    'vendor/gakumas-player/gakumas_exam/enums.json',
    'assets/pack/icons/pitem/index.json', 'assets/pack/icons/pitem/pitem.library',
))
def test_missing_runtime_input_cannot_be_reported_as_a_complete_projection(tmp_path, monkeypatch, missing):
    src = _pinned_source(tmp_path / 'reference', monkeypatch, omit=missing)
    with pytest.raises(ValueError, match='Missing pinned'):
        projected.project(src, tmp_path / 'input')
    assert not (tmp_path / 'input').exists()


def test_rejects_unpaired_module_or_overwriting_reference(tmp_path, monkeypatch):
    src = _pinned_source(tmp_path / 'reference', monkeypatch)
    with pytest.raises(ValueError, match='must not modify'):
        projected.project(src, src / 'output')
    with pytest.raises(ValueError, match='Unverified alternative'):
        projected.project(src, tmp_path / 'input', native=src / projected.NATIVE, expected_native='0' * 64)
    (src / 'tower_bindings.json').write_bytes(b'different')
    with pytest.raises(ValueError, match='Input changed'):
        projected.project(src, tmp_path / 'input')


def test_check_existing_never_admits_a_projection_as_the_release_pin(tmp_path, monkeypatch):
    source = _pinned_source(tmp_path / 'reference', monkeypatch)
    directory = tmp_path / 'independent'
    published = projected.art.HIRO_SHA
    evidence = projected.project(source, directory)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.rglob('*') if p.is_file()}
    checked = projected.project(source, directory, check_existing=True)
    assert checked['candidate'] == evidence['candidate'] != published
    assert checked['reference'] == projected.art.HIRO_SHA == published
    assert checked['matches_configured_target'] is False
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.rglob('*') if p.is_file()} == before


def test_selecting_a_target_does_not_make_it_the_input_for_its_own_rebuild(tmp_path, monkeypatch):
    source = _pinned_source(tmp_path / 'reference', monkeypatch)
    directory = tmp_path / 'independent'
    evidence = projected.project(source, directory)
    assert evidence['reference'] != evidence['candidate']
    monkeypatch.setattr(projected.art, 'HIRO_SHA', evidence['candidate'])
    checked = projected.project(source, directory, check_existing=True)
    assert checked['reference'] == evidence['reference']
    assert checked['matches_configured_target'] is True
    assert projected.project(source, tmp_path / 'repeat')['candidate'] == checked['candidate']
    with pytest.raises(projected.master.BuildError, match='manifest differs'):
        projected.project(directory, tmp_path / 'bad_reference')


@pytest.mark.parametrize('problem', (
    'altered', 'self_declared', 'missing', 'extra', 'stale_reference', 'unbuilt', 'changed_source', 'changed_notice',
))
def test_existing_input_is_compared_to_its_source_not_to_its_own_claims(tmp_path, monkeypatch, problem):
    source = _pinned_source(tmp_path / 'reference', monkeypatch)
    output = tmp_path / 'independent'
    alternate = tmp_path / 'replacement.pyd'
    alternate.write_bytes(b'candidate module')
    options = dict(native=alternate, expected_native=projected.art.digest(alternate))
    if problem != 'unbuilt':
        projected.project(source, output, **options)
    target = output / 'tower_bindings.json'
    if problem in ('altered', 'self_declared'):
        target.write_bytes(b'different stage')
        if problem == 'self_declared':
            manifest = output / projected.master.RUNTIME_MANIFEST
            claim = json.loads(manifest.read_bytes())
            claim['files']['tower_bindings.json'] = projected.art.digest(target)
            manifest.write_text(json.dumps(claim, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    if problem == 'missing':
        target.unlink()
    if problem == 'extra':
        (output / 'unexpected.py').write_bytes(b'pass')
    if problem == 'stale_reference':
        options = {}
    if problem == 'changed_source':
        (source / 'src/hiro/vision/selector.png').write_bytes(b'cannot reproduce this input')
    if problem == 'changed_notice':
        (source / 'LICENSE.GPL-3.0').write_bytes(b'cannot reproduce this notice')
    with pytest.raises((ValueError, projected.master.BuildError)):
        projected.project(source, output, check_existing=True, **options)
    if problem == 'unbuilt':
        assert not output.exists()
    elif problem == 'missing':
        assert not target.exists()
    elif problem in ('altered', 'self_declared'):
        assert target.read_bytes() == b'different stage'
