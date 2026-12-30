"""读取 GKH 随包的半卡、附魔、回忆卡矩阵，以及独立渲染图库。

归档协议沿用 GKH tools/deployment/hiro/card-readers.patch（AGPL-3.0-only）。
图像标定对照 matto49/hiro-gakumas-hero df0d2ae9 vision/（AGPL-3.0-or-later），
含 kotones-auto-assistant（GPL-3.0）牌区约定。图像权利归原权利人。
"""

import json
import logging
from hashlib import file_digest
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

from agent.production.paths import resource

from . import assets

ROOT = resource('assets/pack').parents[1]
PACK = 'assets/pack/card-index-v1'
FEATURES = f'{PACK}/features.npz'
RENDER = f'{PACK}/rendered-memory.npz'
MASTER = 'vendor/gakumas-player/data/master/current.json'
_SHAPES = {'hand': (74 * 28,), 'enchant': (24 * 24,), 'memory': (24 * 24, 3)}
_READ_ERRORS = (OSError, KeyError, ValueError, TypeError, BadZipFile, EOFError)
_log = logging.getLogger(__name__)


def _manifest():
    record = json.loads(resource('runtime-manifest.json').read_bytes())
    if not isinstance(record, dict) or not isinstance(record.get('files'), dict):
        raise ValueError('Invalid runtime asset manifest')
    return record


def _digest(path: Path) -> str:
    with path.open('rb') as source:
        return file_digest(source, 'sha256').hexdigest()


def bound_archive(record: dict, relative: str) -> Path:
    """沿用已有清单的文件绑定。图库允许别名指向同一行，禁止替换底层归档。"""
    target = resource(relative)
    expected = record['files'].get(relative)
    if not isinstance(expected, str) or not target.resolve().is_relative_to(ROOT.resolve()) or _digest(target) != expected:
        raise ValueError(f'Card archive does not match the mounted data: {relative}')
    return target


def installed() -> bool:
    if resource(FEATURES).is_file():
        return True
    try:
        return FEATURES in _manifest()['files']
    except _READ_ERRORS:
        return False


def labels(archive) -> list[str]:
    keys = archive['names']
    if keys.ndim != 1 or keys.dtype.kind != 'U' or not keys.size:
        raise ValueError('Invalid card labels')
    names = keys.tolist()
    if names != sorted(set(names)):
        raise ValueError('Unordered or duplicate card labels')
    return names


def physical_rows(archive, count: int, capacity: int) -> np.ndarray:
    mapping = archive['rows']
    if mapping.shape != (count,) or mapping.dtype != np.uint16 or int(mapping.max()) >= capacity:
        raise ValueError('Invalid card index mapping')
    return mapping.astype(np.intp)


def _load(key: str | None):
    """返回依逻辑文件名展开的原始像素。发布校验也用此入口核对三个视图。"""
    try:
        if assets.source().prebuilt_card_art_root() != ROOT:
            return None
        manifest = _manifest()
        revision = manifest['source_revisions']
        with np.load(bound_archive(manifest, FEATURES), allow_pickle=False) as archive:
            expected = {
                'hiro': revision['hiro'],
                'master': revision['master'],
                'opencv': cv2.__version__,
                'master_pointer_sha256': _digest(resource(MASTER)),
            }
            if ROOT.name != revision['hiro'] or any(str(archive[k]) != v for k, v in expected.items()):
                raise ValueError('Card features were built with different resources')
            names = labels(archive)
            if key is None:
                return names, None
            pixels = archive[key]
            if pixels.dtype != np.uint8 or pixels.shape[1:] != _SHAPES[key]:
                raise ValueError(f'Invalid {key} feature matrix')
            return names, pixels[physical_rows(archive, len(names), len(pixels))]
    except _READ_ERRORS as exc:
        _log.warning('卡面索引读取失败，%s', exc)
        return None


def render_archive() -> Path | None:
    sprites = assets.sprites_dir()
    if not sprites or sprites.resolve() != resource('assets/pack/sprites') or _load(None) is None:
        return None
    try:
        return bound_archive(_manifest(), RENDER)
    except _READ_ERRORS as exc:
        _log.warning('回忆卡渲染索引读取失败，%s', exc)
        return None


def extra_paths(stock_names: list[str] | None = None, *, unframed=False) -> list[Path]:
    """默认返回可渲染的补图，核对原插画时另包含不适合加框的图。"""
    try:
        source = assets.source()
        folders = [source.game_data_extra('skill_cards'), source.game_data_extra('skill_card_art')]
        # A raw portrait can resolve a hand or exam cell while competing
        # with another rendition after the memory frame is drawn.
        if unframed:
            folders.append(source.game_data_extra('skill_card_art_no_render'))
        folders.append(source.game_data_extra('skill_card_art_no_cell'))
        if not any(folders):
            return []
        if stock_names is None:
            index = _load(None)
            if index is None:
                return []
            stock_names = index[0]
        occupied = set(stock_names)
        supplements = {}
        for directory in folders:
            if directory is not None:
                for path in directory.glob('*.png'):
                    if path.stem not in occupied and path.is_file():
                        supplements.setdefault(path.stem, path)
        return sorted(supplements.values(), key=lambda path: path.name)
    except OSError as exc:
        _log.warning('卡面补图不可读，%s', exc)
        return []


def cell_labels(names):
    """Omit only the actual supplemental rows withheld from the exam colour vote."""
    held = assets.source().game_data_extra('skill_card_art_no_cell')
    if held is None:
        return names
    # A namesake in this directory must never hide an existing stock row.
    omitted = {p.stem for p in extra_paths(unframed=True) if p.parent == held}
    return [name for name in names if name not in omitted]


def images(paths):
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            continue
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is not None:
            yield path.stem, image


def merge(names, rows, extra_names, extra_rows):
    if not extra_names:
        return names, rows
    keys = [*names, *extra_names]
    positions = np.argsort(keys, kind='stable')
    matrix = np.concatenate([rows, np.stack(extra_rows)])
    return [keys[i] for i in positions], matrix[positions]


def unit_vector(pixels: np.ndarray) -> np.ndarray:
    """每张单独按 float32 求范数，使接近阈值及并列的相关分与原画一致。"""
    centered = pixels.astype(np.float32)
    centered -= centered.mean()
    return np.ravel(centered / (np.linalg.norm(centered) + 1e-6))


def gray_feature(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    pixels = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return unit_vector(cv2.resize(pixels, size, interpolation=cv2.INTER_AREA))


def _feature(key, image):
    if key == 'hand':
        from .card_art import illustration_vector

        return illustration_vector(image)
    if key == 'memory':
        from .memory_icons import _art_feat

        return _art_feat(image, 0.0)
    # 与 status._inner 同一标定。只从原画生成菱形内接正方形，不依赖考试状态栏布局。
    height, width = image.shape[:2]
    side = min(height, width)
    y = (height - side) // 2 + side // 2
    x = (width - side) // 2 + side // 2
    radius = side // 4
    return gray_feature(image[y - radius:y + radius, x - radius:x + radius], (24, 24))


def _expanded(key):
    stock = _load(key)
    if stock is None:
        return None
    names, pixels = stock
    additions = extra_paths(names, unframed=True)
    if key == 'memory':
        keep = [pos for pos, name in enumerate(names) if '_mid-' not in name]
        names = [names[pos] for pos in keep]
        vectors = pixels[keep].astype(np.float32)
        additions = [p for p in additions if '_mid-' not in p.stem]
    else:
        vectors = np.stack([unit_vector(row) for row in pixels])
    supplemental = {name: _feature(key, image) for name, image in images(additions)}
    return merge(names, vectors, list(supplemental), list(supplemental.values()))


def gray(key: str):
    return _expanded(key)


def art():
    return _expanded('memory')


def other_views(active):
    """Read explicitly staged crops only for exact existing illustrations."""
    folder = assets.source().game_data_extra('skill_card_views')
    if not folder:
        return {}
    labels = set(active)
    paths = sorted(file for file in folder.glob('*.png') if file.stem in labels)
    return {name: image for name, image in images(paths) if image.shape == (256, 256, 3)}


def colour_views(extra=None):
    """Additional poses corroborate a label without creating another skill."""
    primary = art()
    if primary is None:
        return None
    if extra is None:
        extra = other_views(primary[0])
    if not extra:
        return primary
    return merge(*primary, list(extra), [_feature('memory', img) for img in extra.values()])
