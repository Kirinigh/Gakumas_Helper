"""Build an independent, offline resource directory from the existing reviewed inputs.

The application sources come from agent/. Only calibrated data, model inputs,
the simulator and their notices belong here. This does not replace a running
installation or alter the update manifest.
"""

import json
import shutil
import hashlib
import argparse
from pathlib import Path, PurePosixPath

from tools.deployment import formation_art as art
from tools.deployment import hiro_master_build_input as master

NATIVE = 'src/gakumas_exam_rs.pyd'
# The index supplies names only. Tower formation and the item rail read the
# 44 px and 66 px images from this compact bank instead of loose PNGs.
PITEM_ICONS = ('assets/pack/icons/pitem/index.json', 'assets/pack/icons/pitem/pitem.library')
PLAYER = 'vendor/gakumas-player/'
DATA = ('assets/pack/', 'resources/game_data/', 'data/value_tables/', PLAYER + 'data/', 'native-master/')
RULES = (PLAYER + 'gakumas_exam/', PLAYER + 'gakumas_produce/')
CONFIG = ('vision/', 'defaults/')


def destination(name):
    """Return a relative asset name or None. Never ship the reference launcher or its code."""
    if name in (NATIVE, *PITEM_ICONS, 'tower_bindings.json', 'LICENSE', 'LICENSE.GPL-3.0'):
        return name
    extension = PurePosixPath(name).suffix
    if extension in {'.py', '.json'} and name.startswith(RULES):
        return name
    if name.startswith(DATA) and extension in {
        '.tables', '.json', '.sqlite', '.npz', '.png', '.txt', '.md', '.ttf', '.otf', '.jpg', '.webp', '.ttc'
    }:
        return name
    if name.startswith('src/hiro/'):
        asset = name.removeprefix('src/hiro/')
        if asset.startswith(CONFIG) and extension in {'.png', '.json'}:
            return 'data/production/' + asset
    return None


def project(source, output, *, native=None, expected_native=None, check_existing=False):
    """Build or independently rederive a private input. Neither mode changes the release pin."""
    revision, tables, others = master._manifest(source, art.HIRO_SOURCE_SHA)
    inventory = tables | others
    master._check_inventory(source, inventory)
    previous = json.loads((source / master.RUNTIME_MANIFEST).read_bytes())
    if revision != art.MASTER or previous['source_revisions']['hiro'] != art.HIRO_REVISION:
        raise ValueError('Unexpected input pairing')
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError('The projection must not modify the source')
    if native is not None:
        if native.is_symlink() or not native.is_file() or not expected_native or art.digest(native) != expected_native:
            raise ValueError('Unverified alternative module')
    elif expected_native is not None:
        raise ValueError('Alternative module not provided')
    targets = {}
    files = {}
    for name, digest in inventory.items():
        relative = destination(name)
        if relative is None:
            continue
        if relative in files:
            raise ValueError(f'Duplicate output: {relative}')
        replacement = name == NATIVE and native is not None
        targets[relative] = native if replacement else source / name
        files[relative] = expected_native if replacement else digest
    if not {NATIVE, *PITEM_ICONS, 'tower_bindings.json', 'data/production/vision/layout_default.json',
            *(PLAYER + 'gakumas_exam/' + n + '.json' for n in ('enums', 'status_classes', 'effect_target_types')),
            'data/production/defaults/schedule_templates.json', *tables} <= files.keys():
        raise ValueError('Missing pinned game resources')
    manifest = output / master.RUNTIME_MANIFEST
    description = (json.dumps(dict(
        files=files, source_revisions=previous['source_revisions'],
        scope='GKH local cultivation and live rules, no upstream page runtime',
    ), ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')
    digest = hashlib.sha256(description).hexdigest()
    if check_existing:
        if not manifest.is_file():
            raise ValueError('No existing projection to inspect')
        master._check_inventory(output, files | {master.RUNTIME_MANIFEST: digest})
    else:
        output.mkdir(parents=True, exist_ok=False)
    for relative, path in targets.items():
        target = output / relative
        if check_existing:
            # The original asset or its notice may have changed since the copy
            # was made even when both on-disk manifests still match.
            if art.digest(path) != files[relative]:
                raise ValueError(f'Source changed: {relative}')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        if art.digest(target) != files[relative]:
            raise ValueError(f'Input changed: {relative}')
    if not check_existing:
        manifest.write_bytes(description)
        master._check_inventory(output, files | {master.RUNTIME_MANIFEST: digest})
    if art.digest(manifest) != digest:
        raise ValueError('Projection differs from the selected inputs')
    return dict(reference=art.HIRO_SOURCE_SHA, candidate=digest, matches_configured_target=digest == art.HIRO_SHA,
                native=files[NATIVE],
                source_files=len(inventory), files=1 + len(files),
                reference_bytes=sum((source / path).stat().st_size for path in inventory),
                bytes=manifest.stat().st_size + sum(path.stat().st_size for path in targets.values()),
                rules=sum(path.endswith('.py') for path in files))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--native', type=Path)
    parser.add_argument('--expected-native')
    parser.add_argument('--check-existing', action='store_true', help='Check the existing input without writing it')
    print(json.dumps(project(**vars(parser.parse_args())), indent=2))
