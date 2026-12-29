"""识别素材只读入口，使用 GKH 当前版本的本地主表和资源目录。

接口对照 matto49/hiro-gakumas-hero df0d2ae9 vision/assets.py (AGPL-3.0-or-later)。
"""

import logging
from zipfile import BadZipFile

from agent.production.defaults.assets import source as source


def _optional(reader, *args):
    """可选图库、字体或布局损坏时保留各字段原有的缺件处理。"""
    try:
        return reader(*args)
    except (OSError, ValueError, KeyError, EOFError, BadZipFile) as error:
        logging.getLogger(__name__).warning('本地识别资源 %s%r 不可用，%s', reader.__name__, args, error)
        return None


def card_art_dir():
    return _optional(source().card_art_dir)


def icon_dir(kind):
    return _optional(source().icon_dir, kind)


def font_path():
    return _optional(source().font_path)


def layout():
    return _optional(source().layout)


def sprites_dir():
    return _optional(source().sprites_dir)


def support_dir():
    return _optional(source().support_dir)


def available(kind):
    reader = {'cards': card_art_dir, 'support': support_dir, 'font': font_path, 'sprites': sprites_dir}.get(kind)
    path = reader() if reader else icon_dir(kind)
    return path is not None and (path.is_file() if kind == 'font' else path.is_dir())


def reset():
    from .layout import _views, calibration

    _views.cache_clear()
    calibration.cache_clear()
    source.cache_clear()
