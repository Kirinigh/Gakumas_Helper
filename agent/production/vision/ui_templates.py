"""使用产品资源目录内的模板定位控件。接口和阈值参考
matto49/hiro-gakumas-hero df0d2ae9 vision/ui_templates.py (AGPL-3.0-or-later)，
模板与判据来自 kotones-auto-assistant (GPL-3.0)。图片权利归原权利人。
"""

import json
from functools import cache
from dataclasses import field, dataclass

import cv2
import numpy as np

from agent.production.paths import resource

from .ocr import Box, Point

PACK = resource('assets/pack/ui')
SIZE = (720, 1280)
THRESHOLD_OVERRIDE = {f'Produce.TextStepIndicator{step}': 0.7 for step in ('1', '2', '3', '4Or2')}


def normalize(img):
    if img.shape[:2] == SIZE[::-1]:
        return img
    return cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)


def _gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


@cache
def _catalog():
    return json.loads((PACK / 'templates.json').read_bytes())


@cache
def _pixels(file):
    # 按彩色解码再转灰度，保留既有小模板的分数和并列顺序。
    path = PACK / file
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return _gray(image)


def box(name):
    return Box(*_catalog()['boxes'][name])


def point(name):
    return Point(*_catalog()['points'][name])


@dataclass(frozen=True)
class Match:
    rect: Box
    score: float

    @property
    def center(self):
        return self.rect.center


@dataclass(frozen=True)
class Template:
    name: str
    file: str
    slice_rect: tuple[int, int, int, int] | None = None
    threshold: float = 0.8
    fixed: bool = False
    region: tuple[int, int, int, int] | None = None
    source: str = field(default='', compare=False)

    @property
    def pixels(self):
        return _pixels(self.file)

    def _search_rect(self, region):
        if region is not None:
            return tuple(region)
        return self.region or (self.slice_rect if self.fixed else None)

    def _matches(self, img, threshold, region):
        left, top, width, height = self._search_rect(region) or (0, 0, *SIZE)
        ox, oy = max(0, left), max(0, top)
        frame = normalize(img)[oy:top + height, ox:left + width]
        patch = self.pixels
        h, w = patch.shape
        if frame.shape[0] < h or frame.shape[1] < w:
            return
        scores = cv2.matchTemplate(_gray(frame), patch, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.nonzero(scores >= (self.threshold if threshold is None else threshold))
        covered = None
        for i in np.argsort(-scores[ys, xs]):
            x, y = int(xs[i]), int(ys[i])
            if covered is not None and covered[y + h // 2, x + w // 2]:
                continue
            yield Match(Box(ox + x, oy + y, ox + x + w, oy + y + h), float(scores[y, x]))
            # 只取首个结果的查询无需分配去重位图。
            if covered is None:
                covered = np.zeros(frame.shape[:2], dtype=bool)
            covered[y:y + h, x:x + w] = True

    def find(self, img, *, threshold=None, region=None):
        return next(self._matches(img, threshold, region), None)

    def exists(self, img, *, threshold=None, region=None):
        return self.find(img, threshold=threshold, region=region) is not None

    def find_all(self, img, *, threshold=None, region=None):
        return list(self._matches(img, threshold, region))


@cache
def tpl(name):
    item = _catalog()['templates'][name]
    return Template(
        name, item['file'],
        slice_rect=tuple(item['slice_rect']) if item.get('slice_rect') else None,
        threshold=THRESHOLD_OVERRIDE.get(name, item.get('threshold', .8)),
        fixed=item.get('fixed', False),
        region=tuple(item['region']) if item.get('region') else None,
        source=item.get('source', ''),
    )


def tap(name, img, click):
    hit = tpl(name).find(img)
    if hit is None:
        return False
    click(*hit.center)
    return True


def _crop(img, m):
    x1, y1, x2, y2 = m.rect
    return normalize(img)[y1:y2, x1:x2]


def primary_button_enabled(img, m):
    crop = _crop(img, m)
    if not crop.size:
        return None
    peak = cv2.calcHist([crop], [2], None, [5], [0, 256]).argmax()
    return {3: False, 4: True}.get(peak)


def find_enabled(name, img):
    hit = tpl(name).find(img)
    if hit is not None and primary_button_enabled(img, hit):
        return hit
    return None


def checkbox_checked(img, m):
    crop = _crop(img, m)
    if not crop.size:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (10, 50, 50), (25, 255, 255))
    return bool(cv2.countNonZero(orange) / orange.size > .3 and hsv[:, :, 1].mean() > 100)
