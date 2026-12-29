"""按文件名重建卡格缩略图和 SIFT 描述子归属。

GKH tools/deployment/hiro/card-readers.patch 的索引协议（AGPL-3.0-only）。
对照 matto49/hiro-gakumas-hero df0d2ae9 vision/card_db.py、deck.py
（AGPL-3.0-or-later），含 kotones-auto-assistant（GPL-3.0）的特征匹配约定。
"""

from pathlib import Path

import cv2
import numpy as np

from agent.production.paths import resource

from . import assets
from . import prebuilt_card_art as bank


def raw_images(raw_dir, stock_names):
    """同名时依次优先用已打包索引、原图、补图。两类卡格特征共用这一顺序。"""
    occupied = set(stock_names)
    extra = assets.source().game_data_extra('skill_cards')
    for folder in dict.fromkeys((raw_dir, extra)):
        if folder is not None:
            for name, image in bank.images(p for p in folder.glob('*.png') if p.stem not in occupied):
                occupied.add(name)
                yield name, image


def _bundle(kind):
    relative = f'resources/game_data/skill_card_indices/{kind}.npz'
    target = resource(relative)
    if not target.exists() and not resource('runtime-manifest.json').is_file():
        return None
    record = bank._manifest()
    if record['files'].get(relative) is None and not target.is_file():
        return None
    if target.resolve() != target:
        raise ValueError('Unbound skill card gallery')
    return bank.bound_archive(record, relative)


def _mounted_index(kind, raw_dir):
    source = assets.source()
    root = resource('resources/game_data')
    originals = root / 'skill_cards'
    if source.kaa.resolve() != root or (originals.is_dir() and any(originals.iterdir())):
        return None
    if raw_dir is not None:
        supplement = source.game_data_extra('skill_cards')
        if supplement is None or supplement.resolve() != Path(raw_dir).resolve():
            return None
    return _bundle(kind)


def _names(archive):
    revision = resource('resources/game_data/images-version.txt').read_text(encoding='utf-8').strip()
    expected = (1, revision, cv2.__version__)
    if (int(archive['schema']), str(archive['image_version']), str(archive['opencv'])) != expected:
        raise ValueError('Incompatible skill card gallery')
    return bank.labels(archive)


def load_grid(size, raw_dir=None):
    path = _mounted_index('grid', raw_dir)
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as archive:
        names = _names(archive)
        images = archive['gray']
        if images.dtype != np.uint8 or images.shape[1:] != (size, size):
            raise ValueError('Invalid card grid dimensions')
        rows = bank.physical_rows(archive, len(names), len(images))
    normalized = np.stack([bank.unit_vector(pixels) for pixels in images])
    return names, normalized[rows]


def load_sift(nfeatures, raw_dir=None):
    path = _mounted_index('sift', raw_dir)
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as archive:
        names = _names(archive)
        offsets, descriptors = archive['offsets'], archive['vectors']
        if int(archive['nfeatures']) != nfeatures or descriptors.dtype != np.uint8 or descriptors.shape[1:] != (128,):
            raise ValueError('Invalid SIFT descriptor format')
        if offsets.ndim != 1 or offsets.dtype != np.uint32 or len(offsets) < 2:
            raise ValueError('Invalid SIFT offset table')
        if offsets[0] or offsets[-1] != len(descriptors) or np.any(offsets[1:] <= offsets[:-1]):
            raise ValueError('Invalid SIFT descriptor ranges')
        rows = bank.physical_rows(archive, len(names), len(offsets) - 1)

    # 一张图可对应多个名称。按名称顺序写入连续 float32 目标，避免再展开一份描述子矩阵。
    counts = np.diff(offsets)[rows].astype(np.intp)
    owners = np.repeat(np.arange(len(names), dtype=np.int32), counts)
    vectors = np.empty((len(owners), 128), dtype=np.float32)
    start = 0
    for row, length in zip(rows, counts, strict=True):
        vectors[start:start + length] = descriptors[offsets[row]:offsets[row + 1]]
        start += length
    return tuple(names), owners, vectors


def stock_skill_names(original_dir):
    if Path(original_dir).resolve() != resource('resources/game_data/skill_cards'):
        return set()
    path = _bundle('grid')
    if path is None:
        return set()
    with np.load(path, allow_pickle=False) as archive:
        names = _names(archive)
        bank.physical_rows(archive, len(names), len(archive['gray']))
        return {name + '.png' for name in names}
