"""Evidence for the initially equipped memory, without scrolling or changing it."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _illustration(overview, slot, image, cell, icons):
    # The picker overlays the skill at bottom left and the passives at
    # bottom right. Only the common upper illustration may vote. The selected
    # thumbnail is dimmed, so raw mean error over the entire tile is unreliable.
    x, y, w, h = cell['rect']
    _require(200 <= w <= 220 and 108 <= h <= 128 and x >= 0 and y >= 0
             and x+w <= 720 and y+h <= 1280, '回忆插图位置异常')
    src = image[y+8:y+82, x+88:x+184]
    gray = _gray(src).astype(np.float32)
    _require(gray.std() >= icons.MIN_STD, '选中回忆插图对比度不足')
    scores = []
    for left, top, _, _ in icons.STEP3_ICONS:
        # The illustration starts 16 to 35 px above the adjacent icon.
        area = overview[top-41+8:top-10+82, left-224+88:left-206+184]
        _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(area, src, cv2.TM_CCOEFF_NORMED))
        scores.append(score)
        if len(scores) == slot+1:
            target = _gray(area[dy:dy+74, dx:dx+96]).astype(np.float32)
    if scores[slot] < .70 or scores[slot] - max(scores[:slot] + scores[slot+1:]) < .12:
        return False
    # A changing sparkle can obscure a small part. Require consistent
    # brightness and per-pixel evidence on both halves at the SAME location.
    gain = float(np.median(gray / np.maximum(target, 3.)))
    matching = np.abs(gray - gain*target) < 20
    return (.60 <= gain <= 1.15 and matching.mean() >= .78
            and min(half.mean() for half in np.hsplit(matching, 2)) >= .64)


def _disabled(image):
    """The muted orange control and its gray arrow and label must all be present."""
    button = image[1131:1189, 394:611]
    b, g, r = cv2.split(button)
    if ((r >= 145) & (r <= 206) & (g >= 70) & (g <= 155) & (b <= 104)).mean() < .68:
        return False
    for x1, x2 in ((397, 432), (490, 556)):
        glyph = image[1142:1178, x1:x2]
        neutral = (glyph.min(axis=2) > 148) & (glyph.max(axis=2) < 220) & (np.ptp(glyph, axis=2) < 18)
        if not .06 <= neutral.mean() <= .4:
            return False
    cancel = _gray(image[1132:1188, 109:325])
    return (cancel > 225).mean() >= .60 and (cancel < 147).mean() >= .035


@dataclass(frozen=True, eq=False)
class _Offscreen:
    """Only compare across the two pages of the same untouched detail panel."""
    slot: int
    samples: np.ndarray

    def __eq__(self, other):
        if not isinstance(other, _Offscreen) or other.slot != self.slot or self.samples.shape != other.samples.shape:
            return False
        diff = cv2.absdiff(self.samples, other.samples)
        return bool(np.max(np.mean(diff, axis=1)) < 5.)


def _offscreen(overview, slot, image, cells, picker, icons):
    # Do not interpret a missing/partial grid or an enabled replacement
    # control as the equipped memory being below the visible area.
    _require(_disabled(image), '选中框不可见且未确认「決定」禁用')
    arrows = [np.median(_gray(image[511:551, cx-20:cx+20])) for cx in (234, 486)]
    _require(140 <= min(arrows) <= 180 and 185 <= max(arrows) <= 215, '未确认回忆详情翻页状态')
    portrait = _gray(image[34:114, 30:109])
    _require(portrait.std() >= icons.MIN_STD, '回忆详情头像不可辨认')
    _require(6 <= len(cells) <= 9 and [(c['row'], c['col']) for c in cells[:6]] ==
             [(r, c) for r in range(2) for c in range(3)], '回忆列表布局不完整')
    samples = [cv2.resize(_gray(image[33:117, 25:670]), (96, 12))]
    for index, cell in enumerate(cells):
        x, y, _, _ = cell['rect']
        _require((cell['row'], cell['col']) == divmod(index, 3)
                 and abs(x - (35 + 220*cell['col'])) <= 6
                 and abs(y - (585 + 137*cell['row'])) <= 8, '回忆列表起始位置异常')
        # If the requested illustration IS visible, only an actual
        # selection frame can prove the selected instance.
        _require(not _illustration(overview, slot, image, cell, icons), '当前回忆插图可见但缺少选中框')
        thumb = picker.cell_thumb(image, cell)
        _require(thumb.shape == (24, 48) and thumb.std() >= icons.MIN_STD, '回忆列表图像不清')
        samples.append(thumb)
    if arrows[0] > arrows[1]:
        # Page one: check the common badge-free icon interior directly.
        # The caller still checks the exact printed card name, full-size icon,
        # timing and abilities. The second page must retain this grid.
        left, top, _, _ = icons.STEP3_ICONS[slot]
        large = cv2.resize(image[222:370, 44:192], (87, 87), interpolation=cv2.INTER_AREA)[27:57, 35:60]
        small = overview[top+21:top+63, left+29:left+66]
        _, peak, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(small, large, cv2.TM_CCOEFF_NORMED))
        same = small[dy:dy+30, dx:dx+25]
        _require(peak >= .70 and cv2.matchTemplate(same, large, cv2.TM_SQDIFF_NORMED)[0, 0] < .035,
                 '回忆详情技能图标与当前套组不一致')
    return _Offscreen(slot, np.stack([sample.reshape(-1) for sample in samples]).astype(np.float32))


def selected_position(overview, slot, image, picker, icons):
    """Check the view only. The caller must validate both pages and the original overview."""
    _require(type(slot) is int and 0 <= slot < 4 and len(icons.STEP3_ICONS) == 4
             and all(isinstance(view, np.ndarray) and view.dtype == np.uint8
                     and view.shape == (1280, 720, 3) for view in (overview, image)), '回忆画面位置异常')
    cells = list(picker.grid_cells(image))
    selected = [cell for cell in cells if picker.cell_selected(image, cell)]
    b, g, r = cv2.split(image[1131:1189, 394:611])
    _require(((r > 212) & (g < 202) & (b < 115)).mean() < .40, '回忆列表的「決定」已启用')
    _require(len(selected) <= 1, '回忆列表存在多个选中框')
    if not selected:
        return _offscreen(overview, slot, image, cells, picker, icons)
    cell, = selected
    _require(_illustration(overview, slot, image, cell, icons), '初始选中插图与当前套组格子不一致')
    return cell['row'], cell['col']
