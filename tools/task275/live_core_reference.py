"""Load the frozen comparison checkout in an offline worker, never in the installed application."""

import os
import sys
from pathlib import Path
from functools import cache
from importlib import import_module

ASSET_SOURCE = 'agent.production.defaults.assets:source'


@cache
def _reference():
    from agent.production.paths import prepare_rules

    runtime = prepare_rules()
    source = runtime / 'src'
    if not (source / 'hiro/exec/exam.py').is_file():
        raise FileNotFoundError('This comparison requires the frozen Hiro source checkout')
    os.environ.update(
        HIRO_TOWER_BINDINGS=str(runtime / 'tower_bindings.json'),
        HIRO_ASSET_SOURCE=ASSET_SOURCE,
        HIRO_KAA_GAME_DATA=str(runtime / 'resources/game_data'),
        HIRO_BUNDLED_ASSETS=str(runtime / 'assets/pack'),
        HIRO_GAME_IMAGES_UPDATE='0',
    )
    sys.path.insert(0, str(source))
    if not any(source / 'hiro' == Path(p).resolve() for p in import_module('hiro').__path__):
        raise ImportError('The active Hiro module does not match the selected reference directory')
    return source


def reference_module(name):
    _reference()
    return import_module('hiro.' + name)
