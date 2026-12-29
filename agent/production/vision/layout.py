"""720×1280 画面的控件位置。节点选择与校准算法参考
matto49/hiro-gakumas-hero df0d2ae9 vision/layout.py (AGPL-3.0-or-later)。
"""

import json
from functools import cache

from agent.production.paths import resource

from . import assets

EXAM = 'ExamTypeAuditionView'
CALIB = resource('vision/layout_calib.json')
DEFAULT = resource('vision/layout_default.json')


@cache
def _views():
    return assets.layout() or json.loads(DEFAULT.read_bytes())


@cache
def calibration():
    return json.loads(CALIB.read_bytes()) if CALIB.is_file() else {}


def node(view, suffix):
    matches = [
        (path, entry) for path, entry in _views()[view].items()
        if entry['active'] and (path == suffix or path.endswith('/' + suffix))
    ]
    if len(matches) != 1:
        raise KeyError(f'{view}/{suffix} 激活节点数为 {len(matches)}')
    return matches[0]


def static_box(view, suffix):
    x, y, w, h = node(view, suffix)[1]['rect']
    return x, y, x + w, y + h


def box(view, suffix):
    rect = static_box(view, suffix)
    offsets = calibration().get(view, {}).get(suffix, {}).get('delta', (0, 0, 0, 0))
    return tuple(round(v + d) for v, d in zip(rect, offsets, strict=True))


def center(view, suffix):
    left, top, right, bottom = box(view, suffix)
    return (left + right) / 2, (top + bottom) / 2
