"""Read memory-icon templates or compose missing ones from local illustrations.

Geometry and colour calibration: matto49/hiro-gakumas-hero df0d2ae9,
vision/card_icon_render.py (AGPL-3.0-or-later). The packaged sprites and
illustrations remain the property of their respective rights holders.
"""

import re
import logging
from pathlib import Path
from functools import lru_cache

import cv2
import numpy as np

from . import assets, prebuilt_card_art

SIZE = 96
CATEGORY = {'ActiveSkill': 'activeskill', 'MentalSkill': 'mentalskill', 'Trouble': 'trouble'}
_log = logging.getLogger(__name__)


def overlay_mask(size):
    """Intersection of the areas free of cost, effect, upgrade and type badges."""
    clear = np.zeros((SIZE, SIZE), np.float32)
    clear[30:68, 37:59] = 1
    return cv2.resize(clear, (size, size), interpolation=cv2.INTER_AREA) > .5


@lru_cache(maxsize=32)
def _sprite(folder, name):
    file = folder / f'{name}.png'
    if not file.is_file():
        file = next(folder.glob(f'*/{name}.png'), file)
    pixels = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if pixels is None:
        raise ValueError(f'Invalid card sprite {file}')
    if pixels.ndim == 2:
        pixels = cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGRA)
    elif pixels.shape[2] == 3:
        pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2BGRA)
    return pixels.astype(np.float32) / 255


def _segments(length, target, border, scale):
    """The sprite edges are symmetric. Some sprites omit the centre strip."""
    if not border:
        return [(slice(None), target)]
    width = int(border * scale)
    end = length - border
    return [
        (slice(0, border), width),
        (slice(min(border, end - 1), end), target - 2 * width),
        (slice(end, None), width),
    ]


def _stretch(image, width, height, scale, x_border, y_border):
    columns = _segments(image.shape[1], width, x_border, scale)
    rows = _segments(image.shape[0], height, y_border, scale)
    return np.vstack([
        np.hstack([cv2.resize(image[y, x], (w, h)) for x, w in columns if w])
        for y, h in rows if h
    ])


def _centre(canvas, shape):
    y, x = ((canvas - n) // 2 for n in shape[:2])
    return slice(y, y + shape[0]), slice(x, x + shape[1])


def _paint(surface, layer, clip=None):
    area = _centre(len(surface), layer.shape)
    dest = surface[area]
    alpha = layer[:, :, 3:]
    if clip is not None:
        alpha = alpha * clip[area]
    dest[:, :, :3] = layer[:, :, :3] * alpha + dest[:, :, :3] * (1 - alpha)
    dest[:, :, 3:] = alpha + dest[:, :, 3:] * (1 - alpha)


@lru_cache(maxsize=12)
def _layers(folder, rarity, category, k):
    """Prepare the fixed backdrop and frames once per rarity and silhouette."""
    side, inner = SIZE * k, 88 * k
    canvas = np.zeros((side, side, 4), np.float32)
    base = _stretch(_sprite(folder, 'bg_round_r12_24px'), inner, inner, k, 13, 13)
    base[:, :, :3] *= .94
    _paint(canvas, base)
    clip = canvas[:, :, 3:].copy()
    if rarity in ('N', 'R', 'Sr'):
        gradient = cv2.resize(_sprite(folder, f'rarity_gradiant_{rarity.lower()}'), (232 * k, 192 * k))
        gradient = gradient[48 * k:144 * k, 68 * k:164 * k]
    else:
        gradient = cv2.resize(_sprite(folder, 'card_gradation_ssr'), (92 * k,) * 2)
    _paint(canvas, gradient, clip)

    kind = CATEGORY.get(category, 'activeskill')
    scale = .31 * k
    a = int(281 * scale)
    x, y = {'trouble': (11, 11), 'activeskill': (0, 59)}.get(kind, (0, 0))
    mask = _stretch(_sprite(folder, f'card_category_mask_{kind}'), int(252 * scale), a, scale, x, y)
    frame = _stretch(_sprite(folder, f'card_category_frame_{kind}'), int(254 * scale), int(283 * scale),
                     scale, x, 61 if kind == 'activeskill' else y)
    mask_area = _centre(side, mask.shape)
    shape = np.zeros((side, side), bool)
    shape[mask_area] = (mask[:, :, 3:] * clip[mask_area])[:, :, 0] > .5
    area = _centre(side, (a, a))
    outer = _stretch(_sprite(folder, 'card_frame'), side, side, k, 17, 17)
    outer[:, :, :3] *= np.array([.43, .36, .32], np.float32)
    return canvas, area, shape[area], frame, clip, outer


def render(art, rarity, category, sprites_dir, *, out_size=48, k=3, background=(.8, .8, .8)):
    base, area, visible, frame, clip, outer = _layers(Path(sprites_dir), rarity, category, k)
    canvas = base.copy()
    illustration = cv2.resize(art, visible.shape, interpolation=cv2.INTER_AREA)
    canvas[area][visible, :3] = illustration[visible].astype(np.float32) / 255
    canvas[area][visible, 3] = 1
    _paint(canvas, frame, clip)
    _paint(canvas, outer)
    icon = cv2.resize(canvas, (out_size, out_size), interpolation=cv2.INTER_AREA)
    alpha = icon[:, :, 3:]
    color = icon[:, :, :3] * alpha + np.asarray(background[::-1], np.float32) * (1 - alpha)
    return (color.clip(0, 1) * 255).astype(np.uint8)


def _styles():
    styles = {}
    for card in (assets.source().card_catalog() or {}).values():
        if card.get('asset') and card.get('upgrade', 0) == 0:
            styles.setdefault(card['asset'], (card['rarity'].removeprefix('ProduceCardRarity_'),
                                              card['category'].removeprefix('ProduceCardCategory_')))
    return styles


def _style(name, styles):
    base = name
    while base:
        if base in styles:
            return styles[base]
        base = base.rpartition('-')[0]
    # Supplemental art may precede the corresponding master entry.
    if match := re.search(r'skillcard_(act|men)-(\d+)_\d+', name):
        rarity = {'0': 'N', '2': 'Sr', '3': 'Ssr', '100': 'Ssr'}.get(match[2], 'R')
        return rarity, 'ActiveSkill' if match[1] == 'act' else 'MentalSkill'
    return None


def templates():
    """Return logical names and BGR icons without creating a second on-disk gallery."""
    folder = assets.card_art_dir()
    stock = None
    if folder is None:
        archive = prebuilt_card_art.render_archive()
        if archive is None:
            return None
        with np.load(archive, allow_pickle=False) as data:
            stock = data['names'].tolist(), data['imgs']
        paths = prebuilt_card_art.extra_paths()
    else:
        paths = sorted(folder.glob('*.png'))
        paths += prebuilt_card_art.extra_paths([p.stem for p in paths])
    if not paths:
        return stock
    sprites = assets.sprites_dir()
    if sprites is None:
        return None
    styles = _styles()
    additional = {}
    try:
        for name, art in prebuilt_card_art.images(sorted(paths, key=lambda path: path.name)):
            style = _style(name, styles)
            if style and style[1] in CATEGORY:
                additional[name] = render(art, *style, sprites)
    except (OSError, ValueError, cv2.error) as error:
        _log.warning('无法生成回忆卡图标，%s', error)
        return None
    if not additional:
        return stock
    names, icons = list(additional), list(additional.values())
    if stock is not None:
        return prebuilt_card_art.merge(*stock, names, icons)
    return names, np.stack(icons)
